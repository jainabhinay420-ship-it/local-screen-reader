"""Underline Speaker — Draw an underline under any word on screen to hear it offline."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from ctypes import wintypes
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk
from pathlib import Path

import mss
from PIL import Image, ImageTk

from ocr_engine import StrokeBounds, UnderlineOCR
from tts_engine import LocalPiperTTS


def _enable_dpi_awareness() -> None:
    """Ensure Tkinter and mss share identical physical pixel coordinates."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


_enable_dpi_awareness()

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
DEFAULT_MODEL = MODELS_DIR / "en_US-lessac-medium.onnx"

# Win32 Hotkey constants
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
VK_U = 0x55

HOTKEY_ALT_U = 1
HOTKEY_CTRL_SHIFT_U = 2


class HotkeyListener(threading.Thread):
    """Background Win32 message loop that listens for global hotkeys."""

    def __init__(self, event_queue: queue.Queue[tuple[str, object]]) -> None:
        super().__init__(daemon=True)
        self._queue = event_queue
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self.registered_labels: list[str] = []

    def run(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = kernel32.GetCurrentThreadId()

        if user32.RegisterHotKey(None, HOTKEY_ALT_U, MOD_ALT | MOD_NOREPEAT, VK_U):
            self.registered_labels.append("Alt+U")
        if user32.RegisterHotKey(
            None, HOTKEY_CTRL_SHIFT_U, MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, VK_U
        ):
            self.registered_labels.append("Ctrl+Shift+U")

        self._ready.set()

        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY:
                self._queue.put(("hotkey", int(msg.wParam)))

        user32.UnregisterHotKey(None, HOTKEY_ALT_U)
        user32.UnregisterHotKey(None, HOTKEY_CTRL_SHIFT_U)

    def wait_ready(self, timeout: float = 2.0) -> None:
        self._ready.wait(timeout=timeout)

    def stop(self) -> None:
        if self._thread_id is not None:
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)


class UnderlineOverlay:
    """Full-screen frozen screenshot overlay where the user draws an underline."""

    def __init__(
        self,
        parent: tk.Tk,
        screenshot: Image.Image,
        vx: int,
        vy: int,
        continuous: bool,
        on_stroke: Callable[[Image.Image, StrokeBounds], None],
        on_close: Callable[[], None],
    ) -> None:
        self._parent = parent
        self._screenshot = screenshot
        self._continuous = continuous
        self._on_stroke = on_stroke
        self._on_close = on_close

        self._points: list[tuple[int, int]] = []
        self._line_ids: list[int] = []
        self._banner_ids: list[int] = []
        self._closed = False

        self._win = tk.Toplevel(parent)
        self._win.overrideredirect(True)
        self._win.attributes("-topmost", True)
        self._win.geometry(f"{screenshot.width}x{screenshot.height}{vx:+d}{vy:+d}")
        self._win.configure(cursor="crosshair", bg="black")

        self._canvas = tk.Canvas(
            self._win,
            width=screenshot.width,
            height=screenshot.height,
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(fill="both", expand=True)

        self._photo = ImageTk.PhotoImage(screenshot)
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo)

        # Subtle glowing screen border so the user clearly sees underline mode is active.
        self._canvas.create_rectangle(
            2,
            2,
            screenshot.width - 2,
            screenshot.height - 2,
            outline="#00d4ff",
            width=3,
        )
        self._draw_banner(screenshot.width)

        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)
        self._canvas.bind("<ButtonPress-3>", lambda _e: self.close())
        self._win.bind("<Escape>", lambda _e: self.close())
        self._win.protocol("WM_DELETE_WINDOW", self.close)

        self._win.update_idletasks()
        self._win.focus_force()
        self._win.grab_set()

    def _draw_banner(self, screen_w: int) -> None:
        mode_text = (
            "Continuous Mode: Draw underlines under words • Esc or Right-Click to exit"
            if self._continuous
            else "Draw an underline under any word • Esc or Right-Click to cancel"
        )
        cx = screen_w // 2
        pill = self._canvas.create_rectangle(
            cx - 290, 12, cx + 290, 44, fill="#0f172a", outline="#00d4ff", width=2
        )
        label = self._canvas.create_text(
            cx,
            28,
            text=mode_text,
            fill="#f8fafc",
            font=("Segoe UI", 10, "bold"),
        )
        self._banner_ids.extend([pill, label])

    def _clear_stroke_lines(self) -> None:
        for item_id in self._line_ids:
            self._canvas.delete(item_id)
        self._line_ids.clear()

    def _on_press(self, event: tk.Event) -> None:
        self._clear_stroke_lines()
        self._points = [(event.x, event.y)]

    def _on_drag(self, event: tk.Event) -> None:
        if not self._points:
            return
        px, py = self._points[-1]
        seg = self._canvas.create_line(
            px,
            py,
            event.x,
            event.y,
            fill="#00e5ff",
            width=4,
            capstyle=tk.ROUND,
            smooth=True,
        )
        self._line_ids.append(seg)
        self._points.append((event.x, event.y))

    def _on_release(self, event: tk.Event) -> None:
        if not self._points:
            return
        self._points.append((event.x, event.y))

        xs = [p[0] for p in self._points]
        ys = [p[1] for p in self._points]
        stroke = StrokeBounds(
            x_min=float(min(xs)),
            x_max=float(max(xs)),
            y_min=float(min(ys)),
            y_max=float(max(ys)),
        )
        self._points.clear()

        if stroke.width < 8.0 and stroke.height < 8.0:
            self._clear_stroke_lines()
            return

        if self._continuous:
            self._win.after(300, self._clear_stroke_lines)
            self._on_stroke(self._screenshot, stroke)
        else:
            self.close()
            self._on_stroke(self._screenshot, stroke)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._win.grab_release()
        except Exception:
            pass
        try:
            self._win.destroy()
        except Exception:
            pass
        self._on_close()


class UnderlineSpeakerApp:
    """Main floating controller for offline Underline-to-Speak."""

    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Underline Speaker (Offline)")
        self.root.attributes("-topmost", True)
        self.root.resizable(False, False)
        self.root.configure(bg="#111827")

        self._ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._ocr: UnderlineOCR | None = None
        self._tts: LocalPiperTTS | None = None
        self._engines_ready = False
        self._overlay: UnderlineOverlay | None = None
        self._last_spoken = ""

        self._continuous_var = tk.BooleanVar(value=False)
        self._speed_var = tk.DoubleVar(value=1.0)
        self._status_var = tk.StringVar(value="Loading local OCR & Piper voice...")
        self._last_text_var = tk.StringVar(value="No word read yet")

        self._build_ui()

        self._hotkeys = HotkeyListener(self._ui_queue)
        self._hotkeys.start()
        self._hotkeys.wait_ready()

        threading.Thread(target=self._init_engines, daemon=True).start()
        self.root.protocol("WM_DELETE_WINDOW", self._on_exit)
        self.root.after(40, self._poll_queue)

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        frame = tk.Frame(self.root, bg="#111827", padx=14, pady=12)
        frame.pack(fill="both", expand=True)

        header = tk.Frame(frame, bg="#111827")
        header.pack(fill="x")
        tk.Label(
            header,
            text="Underline Speaker",
            font=("Segoe UI", 12, "bold"),
            fg="#f9fafb",
            bg="#111827",
        ).pack(side="left")
        tk.Label(
            header,
            text="100% Offline",
            font=("Segoe UI", 8, "bold"),
            fg="#34d399",
            bg="#064e3b",
            padx=6,
            pady=2,
        ).pack(side="right")

        tk.Label(
            frame,
            textvariable=self._status_var,
            font=("Segoe UI", 9),
            fg="#93c5fd",
            bg="#111827",
            anchor="w",
        ).pack(fill="x", pady=(6, 10))

        btn_row = tk.Frame(frame, bg="#111827")
        btn_row.pack(fill="x")

        self._capture_btn = tk.Button(
            btn_row,
            text="Underline Word (Alt+U)",
            command=self.trigger_overlay,
            font=("Segoe UI", 10, "bold"),
            bg="#0284c7",
            fg="white",
            activebackground="#0369a1",
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=7,
            cursor="hand2",
            state="disabled",
        )
        self._capture_btn.pack(side="left", fill="x", expand=True)

        self._stop_btn = tk.Button(
            btn_row,
            text="Stop",
            command=self._stop_audio,
            font=("Segoe UI", 9, "bold"),
            bg="#374151",
            fg="#f9fafb",
            activebackground="#4b5563",
            activeforeground="white",
            relief="flat",
            padx=10,
            pady=7,
            cursor="hand2",
        )
        self._stop_btn.pack(side="left", padx=(8, 0))

        opts = tk.Frame(frame, bg="#111827")
        opts.pack(fill="x", pady=(10, 6))

        tk.Checkbutton(
            opts,
            text="Continuous mode (keep underlining)",
            variable=self._continuous_var,
            font=("Segoe UI", 9),
            fg="#e5e7eb",
            bg="#111827",
            selectcolor="#1f2937",
            activebackground="#111827",
            activeforeground="#e5e7eb",
        ).pack(anchor="w")

        speed_row = tk.Frame(frame, bg="#111827")
        speed_row.pack(fill="x", pady=(4, 8))
        tk.Label(
            speed_row,
            text="Voice speed:",
            font=("Segoe UI", 9),
            fg="#d1d5db",
            bg="#111827",
        ).pack(side="left")

        self._speed_label = tk.Label(
            speed_row,
            text="1.00x",
            font=("Segoe UI", 9, "bold"),
            fg="#f9fafb",
            bg="#111827",
            width=5,
        )
        self._speed_label.pack(side="right")

        tk.Scale(
            speed_row,
            from_=0.75,
            to=1.50,
            resolution=0.05,
            orient="horizontal",
            variable=self._speed_var,
            showvalue=False,
            bg="#111827",
            fg="#f9fafb",
            troughcolor="#1f2937",
            highlightthickness=0,
            command=lambda v: self._speed_label.configure(text=f"{float(v):.2f}x"),
        ).pack(side="left", fill="x", expand=True, padx=8)

        last_box = tk.Frame(frame, bg="#1f2937", padx=10, pady=8)
        last_box.pack(fill="x")

        tk.Label(
            last_box,
            textvariable=self._last_text_var,
            font=("Segoe UI", 9),
            fg="#f3f4f6",
            bg="#1f2937",
            wraplength=240,
            justify="left",
            anchor="w",
        ).pack(side="left", fill="x", expand=True)

        self._replay_btn = tk.Button(
            last_box,
            text="Replay",
            command=self._replay_last,
            font=("Segoe UI", 8, "bold"),
            bg="#374151",
            fg="#f9fafb",
            activebackground="#4b5563",
            activeforeground="white",
            relief="flat",
            padx=8,
            pady=4,
            cursor="hand2",
            state="disabled",
        )
        self._replay_btn.pack(side="right", padx=(8, 0))

    def _find_voice_model(self) -> Path:
        if DEFAULT_MODEL.exists():
            return DEFAULT_MODEL
        models = sorted(MODELS_DIR.glob("*.onnx"))
        if not models:
            raise FileNotFoundError(f"No .onnx voice model found in {MODELS_DIR}")
        return models[0]

    def _init_engines(self) -> None:
        try:
            model_path = self._find_voice_model()
            ocr = UnderlineOCR()
            tts = LocalPiperTTS(model_path)
            self._ui_queue.put(("ready", (ocr, tts, model_path.stem)))
        except Exception as exc:
            self._ui_queue.put(("error", f"Startup failed: {exc}"))

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "ready":
                    ocr, tts, model_name = payload  # type: ignore[misc]
                    self._ocr = ocr
                    self._tts = tts
                    self._engines_ready = True
                    keys = " or ".join(self._hotkeys.registered_labels) or "button below"
                    self._status_var.set(f"Ready ({model_name}) • Press {keys}")
                    self._capture_btn.configure(state="normal")
                elif kind == "hotkey":
                    self.trigger_overlay()
                elif kind == "status":
                    self._status_var.set(str(payload))
                elif kind == "spoken":
                    text = str(payload)
                    self._last_spoken = text
                    self._last_text_var.set(f'"{text}"')
                    self._replay_btn.configure(state="normal")
                    self._status_var.set("Ready • Press Alt+U to underline another word")
                elif kind == "error":
                    self._status_var.set(str(payload))
        except queue.Empty:
            pass
        self.root.after(40, self._poll_queue)

    def trigger_overlay(self) -> None:
        if not self._engines_ready or self._overlay is not None:
            return

        # Hide our control panel briefly so it never covers words behind it.
        self.root.withdraw()
        self.root.update_idletasks()
        time.sleep(0.06)

        with mss.MSS() as sct:
            mon = sct.monitors[0]
            raw = sct.grab(mon)
            screenshot = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

        self._overlay = UnderlineOverlay(
            parent=self.root,
            screenshot=screenshot,
            vx=int(mon["left"]),
            vy=int(mon["top"]),
            continuous=self._continuous_var.get(),
            on_stroke=self._handle_stroke,
            on_close=self._on_overlay_closed,
        )

    def _on_overlay_closed(self) -> None:
        self._overlay = None
        self.root.deiconify()
        self.root.attributes("-topmost", True)

    def _handle_stroke(self, screenshot: Image.Image, stroke: StrokeBounds) -> None:
        speed = float(self._speed_var.get())
        threading.Thread(
            target=self._process_ocr_and_speak,
            args=(screenshot, stroke, speed),
            daemon=True,
        ).start()

    def _process_ocr_and_speak(
        self,
        screenshot: Image.Image,
        stroke: StrokeBounds,
        speed: float,
    ) -> None:
        if self._ocr is None or self._tts is None:
            return
        self._ui_queue.put(("status", "Reading underlined text..."))
        try:
            text = self._ocr.extract_text(screenshot, stroke)
            if not text:
                self._ui_queue.put(("status", "No word detected above underline — try again"))
                return
            self._ui_queue.put(("spoken", text))
            self._tts.speak(text, speed=speed, async_play=True)
        except Exception as exc:
            self._ui_queue.put(("error", f"Error: {exc}"))

    def _replay_last(self) -> None:
        if not self._last_spoken or self._tts is None:
            return
        speed = float(self._speed_var.get())
        threading.Thread(
            target=self._tts.speak,
            args=(self._last_spoken, speed, True),
            daemon=True,
        ).start()

    def _stop_audio(self) -> None:
        if self._tts is not None:
            self._tts.stop()

    def _on_exit(self) -> None:
        if self._overlay is not None:
            self._overlay.close()
        self._stop_audio()
        self._hotkeys.stop()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    UnderlineSpeakerApp().run()
