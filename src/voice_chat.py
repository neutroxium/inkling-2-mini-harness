#!/usr/bin/env python3
"""
Local Push-to-Talk & Audio-File Voice Front-End for Inkling-2-Mini Harness (0.00 CU, 100% local).

Features:
- Push-to-talk mic recording (Enter to start -> Enter to stop) OR transcribe any .wav/.mp3/.m4a file (--file)
- 100% local transcription via faster-whisper (CPU int8, fast!)
- Pipes directly into MLHarness (tools + 2026 KB + Plato's Key)
- Optional zero-dependency Windows native TTS readout (--speak)

One-time setup (local CPU, ~150 MB model):
  uv pip install --python .venv\\Scripts\\python.exe faster-whisper sounddevice numpy
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ml_harness import MLHarness, print_stats


def speak_windows(text: str) -> None:
    clean = " ".join(text.replace("`", "").replace("*", "").split())[:1200]
    if not clean:
        return
    # Safe PowerShell SAPI readout (passes text via env var, zero shell interpolation!)
    env = {**os.environ, "TTS_MSG": clean}
    ps = "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Speak($env:TTS_MSG)"
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], env=env, check=False)


def record_push_to_talk(out_wav: Path, sample_rate: int = 16000) -> Path:
    import numpy as np
    import sounddevice as sd

    frames = []

    def cb(indata, frame_count, time_info, status):
        frames.append(indata.copy())

    input("\n[Press ENTER to start recording, Ctrl+C to quit] ")
    print("Recording... press ENTER to stop.")
    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="int16", callback=cb):
        input()
    audio = np.concatenate(frames, axis=0) if frames else np.zeros((1, 1), dtype=np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())
    print(f"Recorded {len(audio) / sample_rate:.1f}s -> transcribing...")
    return out_wav


def transcribe(audio_path: Path, whisper_model) -> str:
    segments, _ = whisper_model.transcribe(str(audio_path), beam_size=3, vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments).strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Local Voice / Audio Recorder front-end for Inkling-2-Mini Harness")
    p.add_argument("--url", default="http://127.0.0.1:8089")
    p.add_argument("--mode", choices=["ml", "audit", "code", "raw"], default="ml")
    p.add_argument("--effort", default="medium")
    p.add_argument("--whisper-model", default="base.en", help="tiny.en | base.en | small.en")
    p.add_argument("--file", type=Path, default=None, help="transcribe an existing audio recording instead of live mic")
    p.add_argument("--speak", action="store_true", help="speak replies aloud via Windows SAPI TTS")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--plato", action="store_true")
    args = p.parse_args()

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("Missing faster-whisper. Install locally (0 CU) with:")
        print(r"  uv pip install --python .venv\Scripts\python.exe faster-whisper sounddevice")
        sys.exit(1)

    print(f"Loading local Whisper ({args.whisper_model}, CPU int8)...")
    wmodel = WhisperModel(args.whisper_model, device="cpu", compute_type="int8")

    harness = MLHarness(
        base_url=args.url,
        model="inkling-2-mini-abliterated",
        mode=args.mode,
        effort=args.effort,
        verify=args.verify,
        plato=args.plato,
        show_think=False,
    )

    if args.file:
        text = transcribe(args.file, wmodel)
        print(f"\n[Transcript from {args.file.name}]:\n{text}\n")
        res = harness.run_turn(text)
        print_stats(res)
        if args.speak:
            speak_windows(res["content"])
        return

    print("Push-to-talk voice mode ready! (100% local mic -> Whisper -> Inkling-2-Mini Harness)")
    with tempfile.TemporaryDirectory(prefix="voice_rec_") as td:
        wav_path = Path(td) / "clip.wav"
        while True:
            try:
                record_push_to_talk(wav_path)
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                break
            text = transcribe(wav_path, wmodel)
            if not text:
                print("(silence / no speech detected)")
                continue
            print(f"\n[you (voice)]> {text}")
            res = harness.run_turn(text)
            print_stats(res)
            if args.speak:
                speak_windows(res["content"])


if __name__ == "__main__":
    main()
