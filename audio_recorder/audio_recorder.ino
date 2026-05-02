/*
 * Audio Recorder — captures 1 second of audio from PDM mic
 * and sends it over Serial as raw int16 bytes.
 *
 * Protocol:
 *   Arduino prints "READY" once at boot.
 *   When laptop sends 'R', Arduino records 16,000 samples
 *   then prints "DATA" followed by 32,000 raw bytes,
 *   followed by "DONE".
 *
 * Audio format: 16 kHz, 16-bit mono PCM.
 */

#include <PDM.h>

#define SAMPLE_RATE 16000
#define NUM_SAMPLES 16000  // 1 second of audio

// Buffer holding the captured audio
short audioBuffer[NUM_SAMPLES];
volatile int  samplesCollected = 0;
volatile bool recording        = false;

// PDM internal buffer (filled by interrupt)
short pdmBuffer[512];

// Called automatically by PDM library when new samples arrive
void onPDMdata() {
  int bytesAvailable = PDM.available();
  PDM.read(pdmBuffer, bytesAvailable);
  int n = bytesAvailable / 2;  // 2 bytes per sample (int16)

  if (recording) {
    for (int i = 0; i < n && samplesCollected < NUM_SAMPLES; i++) {
      audioBuffer[samplesCollected++] = pdmBuffer[i];
    }
    if (samplesCollected >= NUM_SAMPLES) {
      recording = false;  // buffer full, stop accumulating
    }
  }
}

void setup() {
  Serial.begin(115200);
  while (!Serial);  // wait for laptop to open serial

  // Configure PDM microphone
  PDM.onReceive(onPDMdata);
  PDM.setGain(80);  // 0-80 range; tune in sanity check

  if (!PDM.begin(1, SAMPLE_RATE)) {  // 1 channel (mono), 16 kHz
    Serial.println("PDM_FAIL");
    while (1);  // halt
  }

  Serial.println("READY");
}

void loop() {
  // Wait for command from laptop
  if (Serial.available() > 0) {
    char cmd = Serial.read();

    if (cmd == 'R') {
      // Reset state and start recording
      samplesCollected = 0;
      recording        = true;

      Serial.println("RECORDING");

      // Wait until buffer is full (interrupt fills it)
      while (recording) {
        delay(10);
      }

      // Send the recorded audio as raw bytes
      Serial.println("DATA");
      Serial.write((uint8_t*)audioBuffer, NUM_SAMPLES * 2);
      Serial.println();
      Serial.println("DONE");
    }
  }
}