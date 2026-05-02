# TinyML M3 — Real-Time Speech Loudness and Clarity Classification

A 5-class speech classifier (Quiet · Normal · Loud · Mumbled · Noisy) running live on an **Arduino Nano 33 BLE Sense** via TensorFlow Lite Micro.
Trained on Google Speech Commands v2 in M2; quantized to int8 and deployed on-device for M3.

**Team:** Mohammed Alawadhi (b00108492) · Alreem Alghfeli (g00107076)
**Course:** TinyML on Arduino BLE Sense — Dr. Mohamed Hassan
**Track:** B (open dataset)
**Milestone:** M3 — On-Device Prototype & Optimization

---

## 📊 Status

> **M3 submitted. On-device inference working.**
> Live classifier running at ~408 µs / inference, 7.5 KB int8 model, 1,012-byte tensor arena.
> Stable for 2-minute continuous run; demo video below.

| Metric | Value |
|---|---|
| Model size (int8) | 7.50 KB (7,680 B) |
| Inference latency | ~408 µs (range 389–461 µs) |
| Tensor arena (peak) | 1,012 B |
| Sketch flash | 363,992 B (37 % of 983 KB) |
| Static SRAM | 109,744 B (41 % of 256 KB) |
| Offline accuracy (int8, balanced) | 96.17 % |
| On-device accuracy (Mohammed, n=100) | 59.00 % |
| On-device accuracy (Alreem, n=50) | 60.00 % |

Domain-gap analysis and per-class breakdown are in `report.pdf` (R4–R6).

---

## 🎬 Live Demo

**YouTube (unlisted):** [https://youtu.be/suqUYrwpBFY](https://youtu.be/suqUYrwpBFY)

The video shows the live classifier running on the Arduino across all 5 classes, with predictions printed via Serial (115 200 baud) and the on-board RGB LED color-coded by class.

---

## 📁 Repository Structure

```
TinyML_M3_Arduino_Project/
├── README.md                          ← this file
├── report.pdf                         ← M3 final report (R1-R7, 5 pages)
│
├── live_classifier/                   ← MAIN DEPLOYABLE SKETCH
│   ├── live_classifier.ino            ← real-time inference loop
│   ├── model.h                        ← int8 model as C array
│   └── model_int8.tflite              ← raw quantized model
│
├── audio_recorder/                    ← M3 data-collection sketch
│   └── audio_recorder.ino             ← serial-protocol audio capture
│
├── speech_classifier_static/          ← M3 sanity sketch (static input)
│   ├── speech_classifier_static.ino
│   └── model.h
│
├── m3_audio_collection/
│   ├── record.py                      ← captures audio from Arduino over serial
│   ├── check_recordings.py            ← validates collected clips
│   └── data.zip                       ← 150 collected WAVs (100 Mohammed + 50 Alreem)
│
├── tinyml_speech_classifier.ipynb     ← combined M2 training + M3 conversion notebook
│
├── models/                            ← canonical model artifacts
│   ├── model.h                        ← int8 model as C array
│   ├── model_int8.tflite              ← deployed quantized model
│   └── model_float32.tflite           ← float32 reference
│
├── figures/                           ← report figures
│   ├── pipeline_diagram.png           ← Figure 1
│   ├── cm_mohammed_R4.png             ← Figure 2 (controlled run)
│   └── cm_alreem_R5.png               ← Figure 3 (robustness run)
│
├── results/                           ← R4 / R5 numerical outputs
│   ├── m3_evaluation_results.txt      ← accuracy, F1, confusion matrices
│   ├── deployment_metrics_R2.txt      ← R2 hardware metrics
│   └── recording_log.txt              ← gain calibration history + per-clip notes
│
└── screenshots/                       ← evidence
    ├── compile_metrics.png            ← Arduino IDE compile output
    ├── startup.png                    ← Serial Monitor at boot
    ├── silent.png                     ← inference on silence
    ├── speaking.png                   ← inference on speech
    ├── stability_test.png             ← 2-minute continuous run
    └── project_structure.png          ← project file layout
```

---

## 🛠️ Hardware Required

- **Arduino Nano 33 BLE Sense** (nRF52840 Cortex-M4F @ 64 MHz, 1 MB flash, 256 KB SRAM)
- On-board MP34DT05 PDM MEMS microphone (no extra hardware needed)
- USB-A or USB-C cable to a computer running macOS, Windows, or Linux

---

## ⚙️ Software Setup

### 1. Arduino IDE

Install **Arduino IDE 2.3.8** or newer from [arduino.cc/en/software](https://www.arduino.cc/en/software).

### 2. Board support

In Arduino IDE → **Boards Manager** → install:

- **Arduino Mbed OS Nano Boards** v4.5.0

Then select the board: **Tools → Board → Arduino Mbed OS Nano Boards → Arduino Nano 33 BLE**.

### 3. Libraries (pinned versions)

In Arduino IDE → **Library Manager** → install:

| Library | Version | Purpose |
|---|---|---|
| **Chirale_TensorFlowLite** | 2.0.0 | TFLite Micro port for Arduino |
| **arduinoFFT** (by Enrique Condes) | 2.0.4 | 1024-point FFT for spectral centroid |
| **Arduino_PDM** | built into mbed_nano core 4.5.0 | PDM microphone driver |

> ⚠️ Do **not** install `Arduino_TensorFlowLite` — it is unmaintained and conflicts with the current mbed core.
> Use **Chirale_TensorFlowLite** instead (drop-in replacement with the same API).

### 4. Python toolchain (only needed for re-running the notebook or replaying offline evaluation)

```
python==3.12.4
numpy==1.26.0
tensorflow==2.15.0
scikit-learn==1.3.2
librosa==0.10.1
matplotlib==3.8.0
seaborn==0.13.0
pyserial==3.5            # for record.py
```

---

## 🚀 How to Compile and Flash

### Quick path — using Arduino IDE

1. Connect the Nano 33 BLE Sense via USB.
2. Open `live_classifier/live_classifier.ino` in Arduino IDE.
3. **Tools → Board** → Arduino Nano 33 BLE.
4. **Tools → Port** → select the connected `/dev/cu.usbmodemXXX` (macOS / Linux) or `COMx` (Windows).
5. Click **Upload** (→ icon).
6. Open **Serial Monitor** at **115 200 baud**.

> Expect a **5-8 minute first-build compile time** as the IDE compiles the TFLite Micro source tree. Subsequent cached builds drop to ~30 seconds.

### Alternative — command-line (arduino-cli)

```bash
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble live_classifier
arduino-cli upload  --fqbn arduino:mbed_nano:nano33ble -p /dev/cu.usbmodem101 live_classifier
arduino-cli monitor -p /dev/cu.usbmodem101 -c baudrate=115200
```

---

## 👀 How to Observe Output

### Serial Monitor (115 200 baud)

Expected output on boot:

```
=========================================
Live Speech Classifier (M3)
=========================================
Tensor arena used: 1012 bytes
Input quant:  scale=0.035035, zero=-65
Output quant: scale=0.003906, zero=-128
Ready. Speak into the microphone…
```

Then once per second, while audio streams:

```
[t=2.034s] RMS=0.024 ZCR=0.31 SC=2104 → Normal (0.99)   inference=412us
[t=3.041s] RMS=0.087 ZCR=0.28 SC=1932 → Normal (0.97)   inference=409us
[t=4.048s] RMS=0.246 ZCR=0.14 SC=1503 → Loud   (1.00)   inference=405us
```

### On-board RGB LED (color code)

| Class | LED color |
|---|---|
| Quiet | 🔵 Blue |
| Normal | 🟢 Green |
| Loud | 🔴 Red |
| Mumbled | 🟡 Yellow (R + G) |
| Noisy | 🟣 Purple (R + B) |

The LED updates once per inference (~1 Hz) and stays lit until the next prediction.

---

## 🔬 Reproducing the Results

### To re-run offline evaluation on the 150 self-collected clips

```bash
# 1. Unzip the data
cd m3_audio_collection
unzip data.zip                        # produces data/ with 150 WAVs

# 2. Open tinyml_speech_classifier.ipynb in Google Colab (or Jupyter)
#    Run "Step 2.6 — Offline Evaluation of Live Clips"
#    This regenerates results/m3_evaluation_results.txt
#    plus figures/cm_mohammed_R4.png and figures/cm_alreem_R5.png
```

### To re-collect audio from the Arduino

```bash
# 1. Flash audio_recorder.ino (instead of live_classifier.ino)
#    Same compile/upload steps as above.

# 2. From the laptop:
cd m3_audio_collection
python3 record.py <class> <user> <trial>
# Example:  python3 record.py normal alreem 01
# Saves to: data/normal_alreem_01.wav
```

### To regenerate the int8 model from the M2 sklearn baseline

Open `tinyml_speech_classifier.ipynb` in Google Colab and run **Step 1.1 — Convert sklearn → Keras → TFLite int8**. This regenerates `models/model_int8.tflite` and `models/model.h`.

---

## 🧠 Architecture Summary

```
PDM mic 16 kHz → 1-sec buffer (16,000 samples)
  → Feature extraction (RMS, ZCR, Spectral Centroid via 1024-pt FFT)
  → StandardScaler normalization (M2 stats hardcoded)
  → Int8 quantization (scale=0.0350, zero=-65)
  → MLP 3 → 64 → 32 → 5  (TFLite Micro, 7.5 KB)
  → Argmax → Serial + RGB LED
```

See `figures/pipeline_diagram.png` and `report.pdf` §R1 for the full diagram with all parameters.

---

## 📊 Key Findings (M3)

The on-device evaluation revealed a sharply bimodal accuracy pattern, validating predictions made in M2 §R6:

- **Real-data classes (Quiet, Normal, Loud):** 89/90 correct on-device (98.9 %)
- **Synthetic classes (Mumbled, Noisy):** 0/60 correct on-device (0 %)

The synthetic-vs-real domain gap is the central finding of M3 and motivates the M4 plan (see `report.pdf` §R7).

---

## 📚 Citations and Licenses

- **Google Speech Commands v2** — Pete Warden (2018). *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition.* [arXiv:1804.03209](https://arxiv.org/abs/1804.03209). Licensed CC BY 4.0.
- **TensorFlow Lite Micro** — Apache License 2.0.
- **Chirale_TensorFlowLite** — Vincenzo Pacella, MIT-style license. [github.com/spaziochirale/Chirale_TensorFlowLite](https://github.com/spaziochirale/Chirale_TensorFlowLite)
- **arduinoFFT** — Enrique Condes, GPL v3. [github.com/kosme/arduinoFFT](https://github.com/kosme/arduinoFFT)
- **Arduino Nano 33 BLE Sense** — Arduino SA hardware, MIT-licensed cores.

---

## 👥 Team Contributions

| Member | Contributions |
|---|---|
| **Mohammed Alawadhi (b00108492)** | M2 baseline training; TFLite int8 conversion pipeline; Arduino sketches (`live_classifier`, `audio_recorder`, `speech_classifier_static`); on-device deployment + benchmarking; controlled-run data collection (n=100); R1, R2, R3 report sections. |
| **Alreem Alghfeli (g00107076)** | M2 dataset preparation + Mumbled/Noisy synthesis; offline evaluation pipeline; robustness data collection (n=50, new-speaker condition); confusion-matrix generation; R4, R5, R6, R7 report sections; pipeline diagram. |

Both members contributed to project planning, debugging, and the live demo recording.

---

## 📎 Project Documents

- `report.pdf` — M3 final report (5 pages, R1-R7)
- `tinyml_speech_classifier.ipynb` — combined M2 training + M3 conversion + offline eval
- `figures/pipeline_diagram.png` — pipeline flowchart used in R1
- `figures/cm_mohammed_R4.png`, `figures/cm_alreem_R5.png` — confusion matrices
- `results/recording_log.txt` — gain calibration history, session notes, per-clip statistics
- `results/m3_evaluation_results.txt` — numerical R4 / R5 results
- `results/deployment_metrics_R2.txt` — R2 measured deployment metrics

---

*Submitted May 2026. Continues to M4 (Final Demo & Report).*
