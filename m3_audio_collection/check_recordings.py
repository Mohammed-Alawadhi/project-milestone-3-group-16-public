"""
check_recordings.py — analyze recorded WAVs and compare to training thresholds.
"""

import wave
import numpy as np
import os
import glob

# Training thresholds from M2 (do not change)
QUIET_MAX  = 0.0336   # RMS below this = Quiet
NORMAL_MAX = 0.0907   # RMS below this = Normal, above = Loud

def analyze_wav(filepath):
    with wave.open(filepath, 'rb') as wf:
        audio = np.frombuffer(wf.readframes(-1), dtype=np.int16)
    
    # Normalize int16 to float [-1, 1]
    audio_norm = audio.astype(np.float32) / 32768.0
    
    rms      = np.sqrt(np.mean(audio_norm ** 2))
    peak     = np.max(np.abs(audio_norm))
    n_samples = len(audio)
    
    # Determine which class M2's thresholds would put this in
    if rms < QUIET_MAX:
        predicted = "Quiet"
    elif rms < NORMAL_MAX:
        predicted = "Normal"
    else:
        predicted = "Loud"
    
    return {
        'samples':   n_samples,
        'duration':  n_samples / 16000,
        'rms':       rms,
        'peak':      peak,
        'predicted': predicted
    }

# Find all WAV files in data/
files = sorted(glob.glob("data/*.wav"))

if not files:
    print("No WAV files found in data/. Run record.py first.")
    exit()

print("=" * 80)
print(f"{'File':<35} {'Samples':>8} {'RMS':>8} {'Peak':>8} {'M2 says':>10}")
print("-" * 80)

for f in files:
    info = analyze_wav(f)
    fname = os.path.basename(f)
    
    # Extract the actual class from filename (e.g. "quiet" from "quiet_mohammed_01.wav")
    actual = fname.split('_')[0].capitalize()
    match  = "✅" if actual == info['predicted'] else "⚠️"
    
    print(f"{fname:<35} {info['samples']:>8} {info['rms']:>8.4f} "
          f"{info['peak']:>8.4f} {info['predicted']:>10} {match}")

print("=" * 80)
print(f"\nTraining thresholds: Quiet < {QUIET_MAX}, Normal < {NORMAL_MAX}, Loud ≥ {NORMAL_MAX}")
print("\nWhat to look for:")
print("  • Samples should be 16000 for all files")
print("  • Peak should NOT be 1.0 (that means clipping)")
print("  • RMS should roughly match the labeled class")
print("  • If everything predicts 'Quiet', mic gain is too low")
print("  • If everything predicts 'Loud', mic gain is too high")