"""Local offline text-to-speech engine powered by Piper TTS and Windows audio."""

from __future__ import annotations

import io
import tempfile
import threading
import wave
import winsound
from pathlib import Path

from piper import PiperVoice
from piper.config import SynthesisConfig


class LocalPiperTTS:
    """Synthesizes speech locally with Piper and plays audio asynchronously."""

    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Piper voice model not found at: {model_path}"
            )
        self._voice = PiperVoice.load(str(model_path))
        self._lock = threading.Lock()
        self._temp_dir = Path(tempfile.gettempdir())
        self._slot = 0
        self._temp_files = [
            self._temp_dir / "underline_speaker_0.wav",
            self._temp_dir / "underline_speaker_1.wav",
        ]

    def synthesize_wav_bytes(self, text: str, speed: float = 1.0) -> bytes:
        """Generate WAV audio bytes for `text` entirely offline."""
        clamped_speed = max(0.5, min(2.0, float(speed)))
        # Piper's length_scale is inverse to speech speed (<1.0 is faster, >1.0 is slower).
        syn_cfg = SynthesisConfig(length_scale=1.0 / clamped_speed)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            self._voice.synthesize_wav(text, wav_file, syn_config=syn_cfg)
        return buf.getvalue()

    def speak(self, text: str, speed: float = 1.0, async_play: bool = True) -> None:
        """Synthesize and immediately speak `text`, interrupting any active playback."""
        cleaned = text.strip()
        if not cleaned:
            return

        wav_bytes = self.synthesize_wav_bytes(cleaned, speed=speed)
        with self._lock:
            winsound.PlaySound(None, winsound.SND_PURGE)
            if not async_play:
                winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
                return

            # Python's winsound forbids SND_MEMORY | SND_ASYNC; rotate two temp WAV files.
            self._slot = 1 - self._slot
            wav_path = self._temp_files[self._slot]
            wav_path.write_bytes(wav_bytes)
            winsound.PlaySound(
                str(wav_path), winsound.SND_FILENAME | winsound.SND_ASYNC
            )

    def stop(self) -> None:
        """Stop any currently playing speech and clean up temporary audio files."""
        with self._lock:
            winsound.PlaySound(None, winsound.SND_PURGE)
            for wav_path in self._temp_files:
                try:
                    wav_path.unlink(missing_ok=True)
                except OSError:
                    pass
