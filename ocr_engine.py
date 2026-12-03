"""Local offline OCR and underline-to-word extraction using RapidOCR."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR


@dataclass(frozen=True)
class StrokeBounds:
    """Bounding box of a user-drawn underline or selection stroke in crop/screen coords."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def height(self) -> float:
        return max(0.0, self.y_max - self.y_min)

    @property
    def y_mid(self) -> float:
        return (self.y_min + self.y_max) / 2.0


@dataclass(frozen=True)
class OcrCandidate:
    """A detected text box mapped back into screen/image coordinates."""

    text: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def y_center(self) -> float:
        return (self.y1 + self.y2) / 2.0


def _overlap_1d(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def _char_weight(ch: str) -> float:
    if ch == " ":
        return 0.55
    if ch in "iIljtfr.,;:'\"!|()[]":
        return 0.52
    if ch in "wmWM@#%&":
        return 1.42
    if ch.isupper():
        return 1.15
    return 1.0


def _find_pixel_word_spans(
    gray_crop: np.ndarray,
    crop_offset: tuple[int, int],
    cand: OcrCandidate,
    num_words: int,
) -> list[tuple[float, float]] | None:
    """Segment a multi-word OCR line box using actual inter-word blank column gaps."""
    if num_words <= 1:
        return [(cand.x1, cand.x2)]

    ox, oy = crop_offset
    h, w = gray_crop.shape[:2]
    x1 = max(0, int(np.floor(cand.x1 - ox)))
    x2 = min(w, int(np.ceil(cand.x2 - ox)))
    y1 = max(0, int(np.floor(cand.y1 - oy)))
    y2 = min(h, int(np.ceil(cand.y2 - oy)))
    if x2 - x1 < num_words * 4 or y2 - y1 < 4:
        return None

    patch = gray_crop[y1:y2, x1:x2].astype(np.float32)
    # Background is the dominant intensity in the line box (works for light & dark mode).
    bg = float(np.median(patch))
    col_diff = np.max(np.abs(patch - bg), axis=0)
    peak = float(np.max(col_diff))
    if peak < 20.0:
        return None

    is_blank = col_diff < max(12.0, peak * 0.18)

    # Trim leading/trailing blank columns so word boxes hug the actual ink.
    ink_cols = np.where(~is_blank)[0]
    if len(ink_cols) == 0:
        return None
    ink_start = int(ink_cols[0])
    ink_end = int(ink_cols[-1]) + 1

    # Collect internal blank runs inside [ink_start, ink_end).
    gaps: list[tuple[int, int, int]] = []  # (gap_len, gap_start, gap_end)
    idx = ink_start
    while idx < ink_end:
        if is_blank[idx]:
            g_start = idx
            while idx < ink_end and is_blank[idx]:
                idx += 1
            g_len = idx - g_start
            if g_len >= 2:
                gaps.append((g_len, g_start, idx))
        else:
            idx += 1

    needed = num_words - 1
    if len(gaps) < needed:
        return None

    # Inter-word spaces are the widest blank gaps; pick top `needed` and sort left-to-right.
    top_gaps = sorted(gaps, key=lambda g: g[0], reverse=True)[:needed]
    top_gaps.sort(key=lambda g: g[1])

    spans: list[tuple[float, float]] = []
    cur_start = float(ox + x1 + ink_start)
    for _, g_start, g_end in top_gaps:
        word_end = float(ox + x1 + g_start)
        if word_end <= cur_start:
            return None
        spans.append((cur_start, word_end))
        cur_start = float(ox + x1 + g_end)

    last_end = float(ox + x1 + ink_end)
    if last_end <= cur_start:
        return None
    spans.append((cur_start, last_end))
    return spans


def _trim_single_word_span(
    gray_crop: np.ndarray | None,
    crop_offset: tuple[int, int],
    cand: OcrCandidate,
) -> tuple[float, float]:
    """Tighten a single-word OCR box to its actual ink columns if possible."""
    if gray_crop is None:
        return (cand.x1, cand.x2)
    ox, oy = crop_offset
    h, w = gray_crop.shape[:2]
    x1 = max(0, int(np.floor(cand.x1 - ox)))
    x2 = min(w, int(np.ceil(cand.x2 - ox)))
    y1 = max(0, int(np.floor(cand.y1 - oy)))
    y2 = min(h, int(np.ceil(cand.y2 - oy)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return (cand.x1, cand.x2)

    patch = gray_crop[y1:y2, x1:x2].astype(np.float32)
    bg = float(np.median(patch))
    col_diff = np.max(np.abs(patch - bg), axis=0)
    peak = float(np.max(col_diff))
    if peak < 20.0:
        return (cand.x1, cand.x2)

    ink_cols = np.where(col_diff >= max(12.0, peak * 0.18))[0]
    if len(ink_cols) == 0:
        return (cand.x1, cand.x2)
    return (float(ox + x1 + int(ink_cols[0])), float(ox + x1 + int(ink_cols[-1]) + 1))


def _extract_word_boxes(
    cand: OcrCandidate,
    gray_crop: np.ndarray | None = None,
    crop_offset: tuple[int, int] = (0, 0),
) -> list[tuple[str, float, float]]:
    """Return (word, x1, x2) intervals for every word inside `cand`."""
    text = cand.text.strip()
    if not text:
        return []

    tokens = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not tokens:
        return []

    if len(tokens) == 1:
        wx1, wx2 = _trim_single_word_span(gray_crop, crop_offset, cand)
        return [(tokens[0][0], wx1, wx2)]

    pixel_spans = (
        _find_pixel_word_spans(gray_crop, crop_offset, cand, len(tokens))
        if gray_crop is not None
        else None
    )

    if pixel_spans is None:
        cum_weights = [0.0]
        for ch in text:
            cum_weights.append(cum_weights[-1] + _char_weight(ch))
        total_weight = max(1e-6, cum_weights[-1])
        pixel_spans = [
            (
                cand.x1 + (cum_weights[s] / total_weight) * cand.width,
                cand.x1 + (cum_weights[e] / total_weight) * cand.width,
            )
            for _, s, e in tokens
        ]

    return [
        (word, wx1, wx2) for (word, _, _), (wx1, wx2) in zip(tokens, pixel_spans)
    ]


def _pick_words_in_span(
    word_boxes: Sequence[tuple[str, float, float]],
    x_min: float,
    x_max: float,
    x_tolerance: float = 3.0,
) -> str:
    """Pick all words overlapping [x_min, x_max], or nearest single word if none overlap."""
    if not word_boxes:
        return ""

    sel_left = x_min - x_tolerance
    sel_right = x_max + x_tolerance
    picked = [
        word
        for word, wx1, wx2 in word_boxes
        if _overlap_1d(wx1, wx2, sel_left, sel_right) >= max(4.0, (wx2 - wx1) * 0.28)
    ]
    if picked:
        return " ".join(picked)

    stroke_mid = (x_min + x_max) / 2.0
    return min(word_boxes, key=lambda wb: abs((wb[1] + wb[2]) / 2.0 - stroke_mid))[0]


class UnderlineOCR:
    """Offline OCR engine tuned for extracting underlined words from screen crops."""

    def __init__(self) -> None:
        self._ocr = RapidOCR()

    def _run_ocr_on_crop(
        self,
        crop: Image.Image,
        crop_left: int,
        crop_top: int,
        scale: float,
    ) -> list[OcrCandidate]:
        pad = 24
        upscaled = crop.resize(
            (max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )
        padded = ImageOps.expand(upscaled, border=pad, fill=(255, 255, 255))
        results, _ = self._ocr(np.array(padded))
        if not results:
            return []

        candidates: list[OcrCandidate] = []
        for item in results:
            box, text, score = item[0], str(item[1]), float(item[2])
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            x1 = (min(xs) - pad) / scale + crop_left
            y1 = (min(ys) - pad) / scale + crop_top
            x2 = (max(xs) - pad) / scale + crop_left
            y2 = (max(ys) - pad) / scale + crop_top
            candidates.append(
                OcrCandidate(text=text, x1=x1, y1=y1, x2=x2, y2=y2, score=score)
            )
        return candidates

    def extract_text(
        self,
        screen_image: Image.Image,
        stroke: StrokeBounds,
        screen_origin_x: int = 0,
        screen_origin_y: int = 0,
    ) -> str:
        """
        Extract the underlined word(s) from `screen_image`.

        `stroke` coordinates are in virtual screen coordinates; `screen_origin_x/y`
        is the top-left of `screen_image` in virtual screen coordinates.
        """
        rel_x_min = stroke.x_min - screen_origin_x
        rel_x_max = stroke.x_max - screen_origin_x
        rel_y_min = stroke.y_min - screen_origin_y
        rel_y_max = stroke.y_max - screen_origin_y
        rel_stroke = StrokeBounds(rel_x_min, rel_x_max, rel_y_min, rel_y_max)

        # Generous context window helps OCR recognize small UI fonts accurately.
        pad_x = 140
        pad_top = 120
        pad_bottom = 45

        left = max(0, int(rel_x_min - pad_x))
        top = max(0, int(rel_y_min - pad_top))
        right = min(screen_image.width, int(rel_x_max + pad_x))
        bottom = min(screen_image.height, int(rel_y_max + pad_bottom))

        if right <= left or bottom <= top:
            return ""

        crop = screen_image.crop((left, top, right, bottom)).convert("RGB")
        scale = 3.0 if crop.height < 220 else 2.0

        candidates = self._run_ocr_on_crop(crop, left, top, scale)
        if not candidates:
            # Dark-background fallback: invert colors and retry.
            inverted = ImageOps.invert(crop)
            candidates = self._run_ocr_on_crop(inverted, left, top, scale)

        if not candidates:
            return ""

        gray_crop = np.array(crop.convert("L"))
        return self._select_matching_text(candidates, rel_stroke, gray_crop, (left, top))

    def _select_matching_text(
        self,
        candidates: Sequence[OcrCandidate],
        stroke: StrokeBounds,
        gray_crop: np.ndarray | None = None,
        crop_offset: tuple[int, int] = (0, 0),
    ) -> str:
        # Filter to boxes that horizontally overlap the underline (with tolerance).
        horiz_tol = 12.0
        horiz_matches = [
            c
            for c in candidates
            if _overlap_1d(c.x1, c.x2, stroke.x_min - horiz_tol, stroke.x_max + horiz_tol)
            > 0
        ]
        if not horiz_matches:
            return ""

        is_box_gesture = stroke.height > 26.0
        if is_box_gesture:
            # User drew a tall box/circle around text: take all vertically overlapping lines.
            boxed = [
                c
                for c in horiz_matches
                if _overlap_1d(c.y1, c.y2, stroke.y_min - 8.0, stroke.y_max + 8.0) > 0
            ]
            if not boxed:
                boxed = horiz_matches
            boxed.sort(key=lambda c: (c.y_center, c.x1))
            word_boxes: list[tuple[str, float, float]] = []
            for c in boxed:
                word_boxes.extend(_extract_word_boxes(c, gray_crop, crop_offset))
            return _pick_words_in_span(
                word_boxes, stroke.x_min, stroke.x_max, x_tolerance=6.0
            ).strip()

        # Standard horizontal underline: text sits directly ABOVE (or slightly crossed by) y_mid.
        y_line = stroke.y_mid
        above_or_crossed = [
            c
            for c in horiz_matches
            if c.y_center <= y_line + 14.0 and c.y2 >= y_line - 95.0
        ]
        if not above_or_crossed:
            # Fallback to the closest box vertically to the stroke.
            best = min(horiz_matches, key=lambda c: abs(c.y2 - y_line))
            return _pick_words_in_span(
                _extract_word_boxes(best, gray_crop, crop_offset),
                stroke.x_min,
                stroke.x_max,
            )

        # Pick the line whose bottom edge (y2) is closest to the underline.
        anchor = min(above_or_crossed, key=lambda c: abs(y_line - c.y2))

        # Include any adjacent fragments on the same visual line (e.g., split word boxes).
        same_line = [
            c
            for c in above_or_crossed
            if abs(c.y_center - anchor.y_center) <= max(10.0, anchor.height * 0.65)
        ]
        same_line.sort(key=lambda c: c.x1)

        line_words: list[tuple[str, float, float]] = []
        for c in same_line:
            line_words.extend(_extract_word_boxes(c, gray_crop, crop_offset))
        joined = _pick_words_in_span(
            line_words, stroke.x_min, stroke.x_max, x_tolerance=3.0
        ).strip()
        # Clean stray leading/trailing non-alphanumeric punctuation on single tokens.
        if " " not in joined:
            joined = re.sub(r"^[^\w]+|[^\w]+$", "", joined)
        return joined
