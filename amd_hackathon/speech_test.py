#!/usr/bin/env python3
"""
Project-integrated speech test script.
Records audio using the project's `speech_service` helpers, transcribes with Whisper,
then sends the transcript to Ollama to get a concise assistant response (same flow as
your top-level `speech_test.py` but integrated into `amd_hackathon`).
"""
import os
import sys
from pathlib import Path

# Ensure this file can import sibling modules when executed directly
sys.path.append(str(Path(__file__).resolve().parent))

from amd_hackathon.speech import capture_and_transcribe_local
from config import OLLAMA_MODEL

try:
    import ollama
except Exception:
    ollama = None

import sounddevice as sd


def choose_input_device(preferred_index=None):
    """Set sd.default.device to a valid input device index if possible.

    If preferred_index is provided and valid it will be used; otherwise the first
    device with max_input_channels > 0 will be selected.
    """
    devices = sd.query_devices()
    valid = [i for i, d in enumerate(devices) if d.get('max_input_channels', 0) > 0]
    print("Detected input-capable devices:")
    for i in valid:
        d = devices[i]
        print(f"  {i}: {d['name']} (in_ch={d['max_input_channels']})")

    if preferred_index is not None and preferred_index in valid:
        sd.default.device = preferred_index
        print(f"Using preferred device index: {preferred_index}")
        return preferred_index

    if not valid:
        print("No input devices found. sd.query_devices returned none with input channels.")
        return None

    sd.default.device = valid[0]
    print(f"Auto-selected input device index: {valid[0]}")
    return valid[0]


def main(duration=10):
    # Ensure working directory is this module's folder so temp.wav is created here
    module_dir = Path(__file__).resolve().parent
    os.chdir(module_dir)

    # Select a usable input device before recording
    choose_input_device()

    # Record + transcribe
    print(f"Recording for up to {duration} seconds and transcribing...")
    text = capture_and_transcribe_local(duration=duration)
    print("\n🗣️ You said:\n", text)

    if ollama is None:
        print("\nSkipping Ollama step: `ollama` package not available.")
        return

    prompt = f"""
You are a helpful assistant for field technicians.
Understand the query clearly and respond concisely.

User query:
{text}
"""

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        print("\n🤖 Response:\n", response["message"]["content"])  # match original usage
    except Exception as e:
        print("\nFailed to contact Ollama:", e)


if __name__ == "__main__":
    # default duration kept short for quick tests
    main(duration=10)
