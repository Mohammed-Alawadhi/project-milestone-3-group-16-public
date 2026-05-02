/*
 * Speech Loudness/Clarity Classifier — Static Test (Step 1.4)
 * 
 * Goal: prove the M3 model runs on the Arduino with hardcoded input.
 * No microphone yet — we feed fake feature vectors.
 * 
 * Expected output: predicted class label + per-class probabilities.
 */

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model.h"  // your int8 model from Colab

// ── Class names matching M2 training labels ─────────────
const char* CLASS_NAMES[5] = {
  "Quiet", "Normal", "Loud", "Mumbled", "Noisy"
};

// ── Scaler constants from Colab (training-set StandardScaler) ──
// Order: [RMS, ZCR, Spectral_Centroid]
const float SCALER_MEAN[3] = { 0.069159f, 0.141048f, 1837.074217f };
const float SCALER_STD[3]  = { 0.050958f, 0.082101f, 673.754571f };

// ── TFLite Micro globals ─────────────────────────────────
namespace {
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;

  // Tensor arena: scratch space for TFLite Micro.
  // Our model is tiny (7.5 KB), so 8 KB arena is plenty.
  constexpr int kTensorArenaSize = 8 * 1024;
  alignas(16) uint8_t tensor_arena[kTensorArenaSize];
}

// ── Fake test inputs (raw feature values) ────────────────
// Try these to see the model classify different inputs.
// Format: { RMS, ZCR, Spectral_Centroid }
const float TEST_INPUTS[5][3] = {
  { 0.020f, 0.10f, 1500.0f },   // Quiet-ish
  { 0.060f, 0.15f, 1850.0f },   // Normal-ish
  { 0.120f, 0.18f, 2100.0f },   // Loud-ish
  { 0.030f, 0.08f, 1200.0f },   // Mumbled-ish (low ZCR, low centroid)
  { 0.150f, 0.30f, 2500.0f },   // Noisy-ish (high ZCR, high centroid)
};
const char* TEST_LABELS[5] = {
  "Quiet-ish", "Normal-ish", "Loud-ish", "Mumbled-ish", "Noisy-ish"
};

// ── Run inference once with given features ───────────────
void runInference(const float features[3], const char* label) {
  Serial.println();
  Serial.print("─── Test: ");
  Serial.print(label);
  Serial.println(" ───");
  Serial.print("Raw features: RMS=");
  Serial.print(features[0], 4);
  Serial.print(", ZCR=");
  Serial.print(features[1], 4);
  Serial.print(", SpecCent=");
  Serial.println(features[2], 1);

  // 1. Normalize: (x - mean) / std
  float scaled[3];
  for (int i = 0; i < 3; i++) {
    scaled[i] = (features[i] - SCALER_MEAN[i]) / SCALER_STD[i];
  }

  // 2. Quantize float → int8 using the model's input scale/zero_point
  float in_scale  = input->params.scale;
  int   in_zero   = input->params.zero_point;
  for (int i = 0; i < 3; i++) {
    int q = round(scaled[i] / in_scale + in_zero);
    if (q < -128) q = -128;
    if (q >  127) q =  127;
    input->data.int8[i] = (int8_t)q;
  }

  // 3. Run inference
  TfLiteStatus status = interpreter->Invoke();
  if (status != kTfLiteOk) {
    Serial.println("ERROR: Invoke failed");
    return;
  }

  // 4. Dequantize int8 output → float probabilities
  float out_scale = output->params.scale;
  int   out_zero  = output->params.zero_point;
  float probs[5];
  int   best = 0;
  float best_p = -1.0f;
  for (int i = 0; i < 5; i++) {
    int8_t q = output->data.int8[i];
    probs[i] = (q - out_zero) * out_scale;
    if (probs[i] > best_p) {
      best_p = probs[i];
      best = i;
    }
  }

  // 5. Print prediction + all probabilities
  Serial.print("→ Predicted: ");
  Serial.print(CLASS_NAMES[best]);
  Serial.print(" (confidence ");
  Serial.print(best_p, 3);
  Serial.println(")");
  Serial.print("  Probs: ");
  for (int i = 0; i < 5; i++) {
    Serial.print(CLASS_NAMES[i]);
    Serial.print("=");
    Serial.print(probs[i], 3);
    if (i < 4) Serial.print(", ");
  }
  Serial.println();
}

void setup() {
  Serial.begin(9600);
  while (!Serial);  // wait for serial connection

  Serial.println();
  Serial.println("=====================================");
  Serial.println("Speech Classifier — Static Test (M3)");
  Serial.println("=====================================");

  // Load model from C array
  model = tflite::GetModel(model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR: model schema version mismatch");
    while (1);
  }

  // All ops resolver — works for our small MLP
  static tflite::AllOpsResolver resolver;

  // Build interpreter
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  // Allocate tensors in the arena
  TfLiteStatus alloc_status = interpreter->AllocateTensors();
  if (alloc_status != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors failed");
    while (1);
  }

  input  = interpreter->input(0);
  output = interpreter->output(0);

  // Print model info for the report (R2 deployment metrics)
  Serial.print("Tensor arena used: ");
  Serial.print(interpreter->arena_used_bytes());
  Serial.println(" bytes");
  Serial.print("Input shape: [");
  for (int i = 0; i < input->dims->size; i++) {
    Serial.print(input->dims->data[i]);
    if (i < input->dims->size - 1) Serial.print(",");
  }
  Serial.println("]");
  Serial.print("Input quant: scale=");
  Serial.print(input->params.scale, 6);
  Serial.print(", zero_point=");
  Serial.println(input->params.zero_point);
  Serial.print("Output quant: scale=");
  Serial.print(output->params.scale, 6);
  Serial.print(", zero_point=");
  Serial.println(output->params.zero_point);

  Serial.println("\nReady. Running 5 test inferences...\n");

  // Run inference on each test input
  for (int t = 0; t < 5; t++) {
    runInference(TEST_INPUTS[t], TEST_LABELS[t]);
  }

  Serial.println("\n=====================================");
  Serial.println("Static test complete. Looping...");
  Serial.println("=====================================");
}

void loop() {
  // Re-run all 5 tests every 5 seconds so you can see them in Serial Monitor
  delay(5000);
  for (int t = 0; t < 5; t++) {
    runInference(TEST_INPUTS[t], TEST_LABELS[t]);
  }
  Serial.println("---");
}