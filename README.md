# Underline Speaker (100% Offline)

Draw an underline under any word or phrase anywhere on your Windows screen (browsers, PDFs, images, videos) and hear it spoken aloud immediately using local **RapidOCR** and **Piper TTS** — with zero internet connection required.

## How to Start

Double-click **[Start Underline Speaker.bat](Start%20Underline%20Speaker.bat)** (or run `.\.venv\Scripts\pythonw.exe app.py`).

## How to Use

1. Press **`Alt + U`** (or **`Ctrl + Shift + U`**, or click **Underline Word**).
2. Drag your mouse to draw an underline beneath any word or phrase on your screen.
3. Release the mouse button — the underlined word is read locally and spoken aloud immediately.
4. Press **`Esc`** or **Right-Click** to cancel at any time.

### Options
- **Continuous mode:** Keep the underline overlay open so you can underline multiple words in a row (`Esc` or Right-Click when finished).
- **Voice speed:** Adjust speaking speed from `0.75x` to `1.50x`.
- **Replay / Stop:** Replay the last recognized word or stop playback immediately.

## Files
- `app.py` — Floating controller, global hotkeys, DPI-aware screen capture & underline overlay.
- `ocr_engine.py` — Local RapidOCR word/line bounding-box extractor.
- `tts_engine.py` — Local Piper neural TTS synthesizer & in-memory Windows audio player.
- `models/` — Local Piper voice model (`en_US-lessac-medium.onnx`).
