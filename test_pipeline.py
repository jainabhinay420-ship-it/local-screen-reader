"""Offline verification tests for UnderlineOCR, LocalPiperTTS, and app imports."""

from __future__ import annotations

import io
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ocr_engine import StrokeBounds, UnderlineOCR
from tts_engine import LocalPiperTTS


def _load_font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def test_single_word_and_phrase_underline() -> None:
    ocr = UnderlineOCR()
    font = _load_font(26)

    img = Image.new("RGB", (700, 220), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Render two lines so we verify only the underlined line and word are chosen.
    draw.text((40, 40), "Ignore this top line completely", fill=(15, 23, 42), font=font)
    sentence = "The elephant walks slowly"
    draw.text((40, 120), sentence, fill=(15, 23, 42), font=font)

    # Measure exact bounding box of "elephant" on the second line.
    prefix_w = draw.textlength("The ", font=font)
    word_w = draw.textlength("elephant", font=font)
    word_x1 = 40 + prefix_w + 4
    word_x2 = 40 + prefix_w + word_w - 4
    line_y = 152

    extracted_word = ocr.extract_text(
        img,
        StrokeBounds(x_min=word_x1, x_max=word_x2, y_min=line_y, y_max=line_y + 2),
    )
    print(f"Single word extracted: {extracted_word!r}")
    assert extracted_word.lower() == "elephant", f"Expected 'elephant', got {extracted_word!r}"

    # Now underline across "walks slowly".
    walks_w = draw.textlength("The elephant ", font=font)
    phrase_w = draw.textlength("walks slowly", font=font)
    extracted_phrase = ocr.extract_text(
        img,
        StrokeBounds(
            x_min=40 + walks_w + 2,
            x_max=40 + walks_w + phrase_w - 2,
            y_min=line_y,
            y_max=line_y + 2,
        ),
    )
    print(f"Phrase extracted: {extracted_phrase!r}")
    assert "walks" in extracted_phrase.lower() and "slowly" in extracted_phrase.lower(), (
        f"Expected 'walks slowly', got {extracted_phrase!r}"
    )


def test_dark_mode_underline() -> None:
    ocr = UnderlineOCR()
    font = _load_font(26)

    img = Image.new("RGB", (500, 160), (17, 24, 39))
    draw = ImageDraw.Draw(img)
    draw.text((40, 60), "Offline audio works", fill=(248, 250, 252), font=font)

    prefix_w = draw.textlength("Offline ", font=font)
    word_w = draw.textlength("audio", font=font)
    extracted = ocr.extract_text(
        img,
        StrokeBounds(
            x_min=40 + prefix_w + 4,
            x_max=40 + prefix_w + word_w - 4,
            y_min=92,
            y_max=94,
        ),
    )
    print(f"Dark-mode word extracted: {extracted!r}")
    assert extracted.lower() == "audio", f"Expected 'audio', got {extracted!r}"


def test_piper_tts() -> None:
    model_path = Path(__file__).resolve().parent / "models" / "en_US-lessac-medium.onnx"
    tts = LocalPiperTTS(model_path)
    wav_bytes = tts.synthesize_wav_bytes("elephant", speed=1.0)
    assert len(wav_bytes) > 1000, "Generated WAV too small"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    print(f"Piper WAV OK: {frames} frames @ {rate} Hz ({len(wav_bytes)} bytes)")
    assert frames > 0 and rate > 0

    # Verify async playback and rapid interruption do not raise RuntimeError.
    tts.speak("elephant", speed=1.0, async_play=True)
    tts.speak("audio", speed=1.1, async_play=True)
    tts.stop()
    print("Piper async playback + stop OK")


def test_app_import() -> None:
    import app  # noqa: F401
    print("app.py import OK")


if __name__ == "__main__":
    test_app_import()
    test_single_word_and_phrase_underline()
    test_dark_mode_underline()
    test_piper_tts()
    print("ALL TESTS PASSED")
