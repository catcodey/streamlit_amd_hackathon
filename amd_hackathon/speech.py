# # speech_service.py
# import whisper
# import sounddevice as sd
# import scipy.io.wavfile as wav
# import numpy as np
# import queue
# import threading
# import time
# from config import WHISPER_MODEL

# # Load model once globally (use configured model name)
# _model = whisper.load_model(WHISPER_MODEL)

# # Recording globals to support start/stop behavior from a UI
# _rec_stream = None
# _rec_queue = queue.Queue()
# _rec_lock = threading.Lock()
# _rec_sample_rate = 16000
# _rec_channels = 1


# def _callback(indata, frames, time_info, status):
#     """sounddevice callback — put raw frames into a queue."""
#     if status:
#         # don't spam; print minimal info for debugging
#         print(f"Recording status: {status}")
#     # Copy to avoid referencing the shared buffer
#     _rec_queue.put(indata.copy())


# def start_recording(sample_rate=16000, channels=1):
#     """Start recording into an internal queue. Call stop_and_transcribe_local() to finish.

#     This returns immediately and records in the background. Useful for UIs where user
#     controls stop/send separately.
#     """
#     global _rec_stream, _rec_sample_rate, _rec_channels
#     with _rec_lock:
#         if _rec_stream is not None:
#             print("Already recording")
#             return
#         _rec_sample_rate = sample_rate
#         _rec_channels = channels
#         # Clear any leftover frames
#         while not _rec_queue.empty():
#             try:
#                 _rec_queue.get_nowait()
#             except Exception:
#                 break
#         # Ensure we request float32 frames from the device to avoid dtype surprises
#         _rec_stream = sd.InputStream(samplerate=sample_rate, channels=channels, callback=_callback, dtype='float32')
#         _rec_stream.start()
#     print(f"🎙️ Started recording (sr={sample_rate}, ch={channels})", flush=True)


# def stop_and_transcribe_local(temp_path="temp.wav", timeout=1.0) -> str:
#     """Stop a recording started with start_recording(), write WAV, and transcribe with Whisper.

#     timeout: how long to wait (s) for any remaining callbacks to flush.
#     """
#     global _rec_stream, _rec_sample_rate
#     with _rec_lock:
#         if _rec_stream is None:
#             raise RuntimeError("No active recording. Call start_recording() first.")
#         _rec_stream.stop()
#         _rec_stream.close()
#         _rec_stream = None

#     # small pause to allow any last callbacks to arrive
#     time.sleep(timeout)

#     # drain queue into list
#     frames = []
#     while not _rec_queue.empty():
#         try:
#             frames.append(_rec_queue.get_nowait())
#         except Exception:
#             break

#     if not frames:
#         raise RuntimeError("No audio captured (empty buffer). Check microphone and permissions.")

#     audio = np.concatenate(frames, axis=0)

#     # sounddevice returns float32 in [-1,1]; convert to int16 for WAV players that expect PCM
#     if audio.dtype.kind == 'f':
#         audio_to_write = (audio * 32767).astype(np.int16)
#     else:
#         audio_to_write = audio

#     # If mono, ensure 1-D array
#     if audio_to_write.ndim > 1 and audio_to_write.shape[1] == 1:
#         audio_to_write = audio_to_write.reshape((-1,))

#     wav.write(temp_path, _rec_sample_rate, audio_to_write)

#     print("🔄 Transcribing...", flush=True)
#     result = _model.transcribe(temp_path)
#     text = result.get("text", "").strip()
#     print(f"\n🗣️ [RAW TRANSCRIPT]: {text}\n", flush=True)
#     return text


# def capture_and_transcribe_local(duration=10, sample_rate=16000) -> str:
#     """Records directly from microphone for a fixed duration and transcribes immediately.

#     This function is kept for quick one-shot recordings. For UI with stop/send control,
#     prefer start_recording() + stop_and_transcribe_local().
#     """
#     print(f"🎙️ Listening via microphone for {duration} seconds...", flush=True)
#     audio = sd.rec(int(sample_rate * duration), samplerate=sample_rate, channels=1, dtype='float32')
#     sd.wait()

#     temp_path = "temp.wav"

#     # Convert float32 -> int16 to avoid playback/format issues
#     audio_to_write = (audio * 32767).astype(np.int16)
#     if audio_to_write.ndim > 1 and audio_to_write.shape[1] == 1:
#         audio_to_write = audio_to_write.reshape((-1,))

#     wav.write(temp_path, sample_rate, audio_to_write)

#     print("🔄 Transcribing...", flush=True)
#     result = _model.transcribe(temp_path)
#     text = result.get("text", "").strip()

#     print(f"\n🗣️ [RAW TRANSCRIPT]: {text}\n", flush=True)
#     return text


# # ------------------ Debug helpers ------------------

# def list_input_devices():
#     """Print available input devices and the current default device."""
#     print("Available devices:")
#     devices = sd.query_devices()
#     for i, dev in enumerate(devices):
#         if dev['max_input_channels'] > 0:
#             print(f"  {i}: {dev['name']} (in_ch={dev['max_input_channels']})")
#     try:
#         default_dev = sd.default.device
#         print(f"Default device (sd.default.device): {default_dev}")
#     except Exception:
#         pass


# def record_and_debug(duration=3, sample_rate=16000, temp_path="temp_debug.wav"):
#     """Record for duration, save WAV, and print debug stats (dtype, shape, duration, peak, RMS).

#     Use this to confirm whether the microphone actually captures audio and to inspect levels
#     before running Whisper.
#     """
#     print(f"Recording {duration}s for debug...", flush=True)
#     audio = sd.rec(int(sample_rate * duration), samplerate=sample_rate, channels=1, dtype='float32')
#     sd.wait()

#     # Basic stats
#     print(f"raw shape: {audio.shape}, dtype: {audio.dtype}")
#     flat = audio.reshape(-1)
#     peak = float(np.max(np.abs(flat))) if flat.size else 0.0
#     rms = float(np.sqrt(np.mean(flat**2))) if flat.size else 0.0
#     duration_recorded = flat.size / sample_rate
#     print(f"duration_recorded={duration_recorded:.3f}s, peak={peak:.6f}, rms={rms:.6f}")

#     # Write a playable WAV so you can confirm with afplay or any audio player
#     audio_to_write = (audio * 32767).astype(np.int16)
#     wav.write(temp_path, sample_rate, audio_to_write)
#     print(f"WAV written to: {temp_path} -- play with: afplay {temp_path}")

#     return {
#         'shape': audio.shape,
#         'dtype': str(audio.dtype),
#         'duration': duration_recorded,
#         'peak': peak,
#         'rms': rms,
#         'path': temp_path,
#     }

# speech.py
"""
Speech-to-text endpoint using OpenAI Whisper.
Receives a WAV file, saves it with a timestamp, transcribes it, and returns the text.
"""

import os
import uuid
from datetime import datetime
from pathlib import Path

import whisper

# Load model once at import time (use "base" for speed; swap to "small"/"medium" for accuracy)
_model = None

RECORDINGS_DIR = "recordings"
Path(RECORDINGS_DIR).mkdir(parents=True, exist_ok=True)


def _get_model():
    global _model
    if _model is None:
        print("Loading Whisper model...")
        _model = whisper.load_model("base")
        print("✓ Whisper model loaded")
    return _model


def transcribe_audio(wav_bytes: bytes, original_filename: str = "recording.wav") -> dict:
    """
    Save WAV bytes to disk and transcribe with Whisper.
    Returns dict with transcript text and saved file path.
    """
    # Save with timestamp + uuid for uniqueness
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    safe_name = f"recording_{timestamp}_{uid}.wav"
    save_path = os.path.join(RECORDINGS_DIR, safe_name)

    with open(save_path, "wb") as f:
        f.write(wav_bytes)

    print(f"✓ Saved recording: {save_path}")

    # Transcribe
    model = _get_model()
    result = model.transcribe(save_path, fp16=False)
    text = result["text"].strip()

    print(f"✓ Transcribed: {text[:100]}{'...' if len(text) > 100 else ''}")

    return {
        "transcript": text,
        "saved_path": save_path,
        "filename": safe_name,
    }