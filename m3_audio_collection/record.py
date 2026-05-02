"""
record.py — captures 1 second of audio from Arduino and saves as WAV.

Usage:
    python3 record.py <class> <user> <trial>
    python3 record.py normal alreem 01

Saves to: data/<class>_<user>_<trial>.wav
"""

import serial
import sys
import wave
import time
import os

# ── Configuration ─────────────────────────────────────────
PORT        = '/dev/cu.usbmodem101'
BAUD        = 115200
SAMPLE_RATE = 16000
NUM_SAMPLES = 16000          # 1 second
NUM_BYTES   = NUM_SAMPLES * 2  # 16-bit = 2 bytes/sample

# ── Parse arguments ───────────────────────────────────────
if len(sys.argv) < 4:
    print("Usage: python3 record.py <class> <user> <trial>")
    print("Example: python3 record.py normal alreem 01")
    sys.exit(1)

cls   = sys.argv[1]
user  = sys.argv[2]
trial = sys.argv[3].zfill(2)   # pad "1" → "01"

os.makedirs("data", exist_ok=True)
filename = f"data/{cls}_{user}_{trial}.wav"

# ── Connect to Arduino ────────────────────────────────────
print(f"Opening {PORT}...")
try:
    ser = serial.Serial(PORT, BAUD, timeout=10)
except serial.SerialException as e:
    print(f"❌ Could not open {PORT}: {e}")
    print("   Tips: close Arduino IDE Serial Monitor, check the port name.")
    sys.exit(1)

time.sleep(2)              # wait for Arduino to reset
ser.reset_input_buffer()   # clear any boot messages

# ── Wait for user to be ready ─────────────────────────────
print(f"\n→ About to record: {filename}")
input("  Press ENTER, then SAY THE WORD when you see 'GO!'... ")

# ── Send record command ───────────────────────────────────
ser.write(b'R')
print("\n  Sent 'R' to Arduino, waiting for RECORDING...")

# ── Wait for "RECORDING" line ─────────────────────────────
while True:
    line = ser.readline().decode('utf-8', errors='ignore').strip()
    if line == 'RECORDING':
        print("  *** GO! Speak now! ***")
        break
    elif line == '':
        print("  ❌ Timeout waiting for RECORDING")
        ser.close(); sys.exit(1)

# ── Wait for "DATA" line ──────────────────────────────────
while True:
    line = ser.readline().decode('utf-8', errors='ignore').strip()
    if line == 'DATA':
        break

# ── Read exactly NUM_BYTES of audio ───────────────────────
print(f"  Receiving {NUM_BYTES} bytes...")
audio_bytes = ser.read(NUM_BYTES)

if len(audio_bytes) != NUM_BYTES:
    print(f"  ⚠ Got only {len(audio_bytes)} of {NUM_BYTES} bytes")

# ── Save as WAV ───────────────────────────────────────────
with wave.open(filename, 'wb') as wf:
    wf.setnchannels(1)         # mono
    wf.setsampwidth(2)         # 16-bit (2 bytes)
    wf.setframerate(SAMPLE_RATE)
    wf.writeframes(audio_bytes)

print(f"\n✅ Saved: {filename}  ({len(audio_bytes)} bytes)")
ser.close()