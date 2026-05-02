/*
 * Live Speech Classifier — M3 Final Demo
 *
 * Continuously samples audio from the PDM mic, computes 3 features
 * (RMS, ZCR, Spectral Centroid), runs them through the int8 quantized
 * MLP, and prints predictions live over Serial.
 *
 * Each prediction takes ~1 second (1 sec window + ~50 ms compute).
 *
 * Hardware: Arduino Nano 33 BLE Sense
 * Mic:      MP34DT05 PDM @ 16 kHz
 * Model:    7.5 KB int8 MLP (3 features → 64 → 32 → 5 classes)
 */

#include <PDM.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include <arduinoFFT.h>

#include "model.h"

// ── Toggle verbose output ──────────────────────────────────
// VERBOSE=1: prints features + prediction
// VERBOSE=0: prints prediction only (clean for demo)
#define VERBOSE 1

// ── Audio config ───────────────────────────────────────────
#define SAMPLE_RATE  16000
#define WINDOW_SIZE  16000     // 1 second
#define FFT_SIZE     1024      // power of 2, must be ≤ WINDOW_SIZE
#define PDM_GAIN     80

// ── Class labels (must match training order) ───────────────
const char* CLASS_NAMES[5] = {
  "Quiet", "Normal", "Loud", "Mumbled", "Noisy"
};

// ── Scaler stats from M2 training (hardcoded) ──────────────
const float SCALER_MEAN[3] = { 0.069159f, 0.141048f, 1837.074217f };
const float SCALER_STD[3]  = { 0.050958f, 0.082101f, 673.754571f };

// ── Audio buffer ───────────────────────────────────────────
volatile int16_t audioBuffer[WINDOW_SIZE];
volatile int     samplesCollected = 0;
volatile bool    bufferFull       = false;

// PDM internal buffer (filled by interrupt)
short pdmBuffer[512];

// ── FFT buffers ────────────────────────────────────────────
double vReal[FFT_SIZE];
double vImag[FFT_SIZE];
ArduinoFFT<double> FFT(vReal, vImag, FFT_SIZE, SAMPLE_RATE);

// ── TFLite Micro globals ───────────────────────────────────
namespace {
  const tflite::Model*       model       = nullptr;
  tflite::MicroInterpreter*  interpreter = nullptr;
  TfLiteTensor*              input       = nullptr;
  TfLiteTensor*              output      = nullptr;

  constexpr int kTensorArenaSize = 8 * 1024;
  alignas(16) uint8_t tensor_arena[kTensorArenaSize];
}

// ── PDM interrupt handler ──────────────────────────────────
void onPDMdata() {
  int bytesAvailable = PDM.available();
  PDM.read(pdmBuffer, bytesAvailable);
  int n = bytesAvailable / 2;

  if (!bufferFull) {
    for (int i = 0; i < n && samplesCollected < WINDOW_SIZE; i++) {
      audioBuffer[samplesCollected++] = pdmBuffer[i];
    }
    if (samplesCollected >= WINDOW_SIZE) {
      bufferFull = true;
    }
  }
}

// ── Feature 1: RMS energy ──────────────────────────────────
float computeRMS() {
  double sum_sq = 0.0;
  for (int i = 0; i < WINDOW_SIZE; i++) {
    double s = audioBuffer[i] / 32768.0;  // normalize to [-1, 1]
    sum_sq += s * s;
  }
  return (float)sqrt(sum_sq / WINDOW_SIZE);
}

// ── Feature 2: Zero-crossing rate ──────────────────────────
float computeZCR() {
  int crossings = 0;
  for (int i = 1; i < WINDOW_SIZE; i++) {
    bool prev = audioBuffer[i-1] >= 0;
    bool curr = audioBuffer[i]   >= 0;
    if (prev != curr) crossings++;
  }
  return (float)crossings / (float)(WINDOW_SIZE - 1);
}

// ── Feature 3: Spectral Centroid ───────────────────────────
// "Center of mass" of the magnitude spectrum.
// Computed on a single FFT_SIZE window taken from the middle of audioBuffer.
float computeSpectralCentroid() {
  int start = (WINDOW_SIZE - FFT_SIZE) / 2;  // center the FFT window

  for (int i = 0; i < FFT_SIZE; i++) {
    vReal[i] = audioBuffer[start + i] / 32768.0;
    vImag[i] = 0.0;
  }

  FFT.windowing(FFTWindow::Hamming, FFTDirection::Forward);
  FFT.compute(FFTDirection::Forward);
  FFT.complexToMagnitude();

  // Spectral centroid = Σ(f_i × |X_i|) / Σ|X_i|
  double weightedSum = 0.0;
  double totalMag    = 0.0;
  for (int k = 0; k < FFT_SIZE / 2; k++) {
    double freq = (double)k * SAMPLE_RATE / FFT_SIZE;
    double mag  = vReal[k];
    weightedSum += freq * mag;
    totalMag    += mag;
  }
  if (totalMag < 1e-10) return 0.0f;
  return (float)(weightedSum / totalMag);
}

// ── LED color helper ───────────────────────────────────────
// Nano 33 BLE Sense has RGB LED on pins 22 (R), 23 (G), 24 (B)
// LOW = on, HIGH = off (active-low)
void setLED(bool r, bool g, bool b) {
  digitalWrite(LEDR, r ? LOW : HIGH);
  digitalWrite(LEDG, g ? LOW : HIGH);
  digitalWrite(LEDB, b ? LOW : HIGH);
}

void colorForClass(int cls) {
  switch (cls) {
    case 0: setLED(false, false, true);  break; // Quiet  = blue
    case 1: setLED(false, true,  false); break; // Normal = green
    case 2: setLED(true,  false, false); break; // Loud   = red
    case 3: setLED(true,  true,  false); break; // Mumbled= yellow (R+G)
    case 4: setLED(true,  false, true);  break; // Noisy  = purple (R+B)
    default: setLED(false, false, false);
  }
}

// ── Setup ──────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  while (!Serial);

  // RGB LED setup
  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  setLED(false, false, false);

  Serial.println();
  Serial.println("=========================================");
  Serial.println("Live Speech Classifier (M3)");
  Serial.println("=========================================");

  // Load model
  model = tflite::GetModel(model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR: model schema mismatch");
    while (1);
  }

  // Allocate interpreter
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors failed");
    while (1);
  }

  input  = interpreter->input(0);
  output = interpreter->output(0);

  Serial.print("Tensor arena used: ");
  Serial.print(interpreter->arena_used_bytes());
  Serial.println(" bytes");
  Serial.print("Input quant:  scale=");
  Serial.print(input->params.scale, 6);
  Serial.print(", zero=");
  Serial.println(input->params.zero_point);
  Serial.print("Output quant: scale=");
  Serial.print(output->params.scale, 6);
  Serial.print(", zero=");
  Serial.println(output->params.zero_point);

  // Setup PDM mic
  PDM.onReceive(onPDMdata);
  PDM.setGain(PDM_GAIN);
  if (!PDM.begin(1, SAMPLE_RATE)) {
    Serial.println("ERROR: PDM init failed");
    while (1);
  }

  Serial.println();
  Serial.println("Mic: PDM 16 kHz, gain=80");
  Serial.println("Buffer: 16000 samples (1 sec)");
  Serial.println("Ready. Speak into the Arduino.");
  Serial.println();
}

// ── Run inference on the current buffer ────────────────────
void runInference() {
  // 1. Extract features
  unsigned long t0 = micros();

  float rms = computeRMS();
  float zcr = computeZCR();
  float sc  = computeSpectralCentroid();

  unsigned long feat_us = micros() - t0;

  // 2. Normalize
  float feats[3] = { rms, zcr, sc };
  float scaled[3];
  for (int i = 0; i < 3; i++) {
    scaled[i] = (feats[i] - SCALER_MEAN[i]) / SCALER_STD[i];
  }

  // 3. Quantize to int8
  float in_scale = input->params.scale;
  int   in_zero  = input->params.zero_point;
  for (int i = 0; i < 3; i++) {
    int q = (int)round(scaled[i] / in_scale + in_zero);
    if (q < -128) q = -128;
    if (q >  127) q =  127;
    input->data.int8[i] = (int8_t)q;
  }

  // 4. Invoke
  unsigned long t1 = micros();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Invoke failed");
    return;
  }
  unsigned long inv_us = micros() - t1;

  // 5. Dequantize output
  float out_scale = output->params.scale;
  int   out_zero  = output->params.zero_point;
  float probs[5];
  int   best  = 0;
  float bestP = -1.0f;
  for (int i = 0; i < 5; i++) {
    int8_t q = output->data.int8[i];
    probs[i] = (q - out_zero) * out_scale;
    if (probs[i] > bestP) { bestP = probs[i]; best = i; }
  }

  // 6. Update LED
  colorForClass(best);

  // 7. Print
#if VERBOSE
  Serial.print("RMS=");  Serial.print(rms, 4);
  Serial.print(" ZCR="); Serial.print(zcr, 4);
  Serial.print(" SC=");  Serial.print(sc, 1);
  Serial.print(" | feat=");
  Serial.print(feat_us);
  Serial.print("us inv=");
  Serial.print(inv_us);
  Serial.print("us | ");
#endif
  Serial.print("→ ");
  Serial.print(CLASS_NAMES[best]);
  Serial.print(" (");
  Serial.print(bestP, 3);
  Serial.println(")");
}

// ── Main loop ──────────────────────────────────────────────
void loop() {
  if (bufferFull) {
    runInference();

    // Reset buffer for next window
    samplesCollected = 0;
    bufferFull       = false;
  }
  // Otherwise the PDM interrupt is filling the buffer; just wait.
}