"""Generate a portfolio-ready side-by-side occlusion & safety demo (GIF or MP4).

Compares:
- Left: Naive per-frame detector (drops ID across tissue occlusion -> ID switch)
- Right: SurgTrack (YOLOv8-seg + ByteTrack + Transformer Re-ID + OR Safety Layer)

Supports:
- ``--backend pure``: Zero-dependency pure-Python GIF89a encoder (default, works anywhere)
- ``--backend opencv``: High-resolution MP4 via OpenCV
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgtrack.config import SurgTrackConfig  # noqa: E402
from surgtrack.pipeline import SurgTrackPipeline  # noqa: E402
from surgtrack.types import SafetySeverity, ToolDetection, TrackStatus  # noqa: E402

# Compact 5x7 uppercase/digit bitmap font for crisp zero-dependency HUD rendering
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00100", "00100"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "#": ("01010", "11111", "01010", "01010", "11111", "01010", "00000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "[": ("01110", "01000", "01000", "01000", "01000", "01000", "01110"),
    "]": ("01110", "00010", "00010", "00010", "00010", "00010", "01110"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}

# Fixed 16-color surgical UI palette (RGB)
_PALETTE: list[tuple[int, int, int]] = [
    (22, 24, 30),  # 0: Dark slate frame background
    (92, 38, 42),  # 1: Endoscopic tissue base
    (124, 52, 56),  # 2: Tissue highlight / vessels
    (155, 72, 68),  # 3: Tissue occlusion lobe
    (175, 185, 195),  # 4: Metallic instrument shaft
    (225, 232, 240),  # 5: Instrument tip specular
    (52, 211, 153),  # 6: Emerald (ID 1 / OK)
    (56, 189, 248),  # 7: Cyan (ID 2)
    (251, 191, 36),  # 8: Amber (ID 3 / Warning)
    (244, 114, 182),  # 9: Magenta (ID Switch / ID 4)
    (239, 68, 68),  # 10: Red (CRITICAL ALARM)
    (255, 255, 255),  # 11: Pure white text
    (148, 163, 184),  # 12: Muted gray (occluded Kalman box)
    (30, 41, 59),  # 13: HUD panel dark navy
    (15, 23, 42),  # 14: Header bar dark
    (34, 197, 94),  # 15: Green status badge
]

_TOOL_COLOR_IDXS = (6, 7, 8, 9)


def _make_embedding(seed_idx: int) -> list[float]:
    vec = [0.0] * 128
    base = (seed_idx * 17) % 128
    vec[base] = 1.0
    vec[(base + 3) % 128] = 0.45
    vec[(base + 7) % 128] = 0.25
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def _simulate_scenario(num_frames: int = 120) -> list[dict]:
    """Build deterministic surgical occlusion + missing-instrument scenario."""
    frames: list[dict] = []
    # Panel coordinate space: 360x270 per half
    occ_zone = (138, 76, 222, 196)  # Tissue flap occluding center region

    for f in range(num_frames):
        # Tool 1: Large Needle Driver sweeps left -> behind tissue -> emerges right
        t1_cx = 55.0 + (245.0 * f / max(1, num_frames - 1))
        t1_cy = 136.0 + 14.0 * math.sin(f * 0.12)
        t1_box = (t1_cx - 28, t1_cy - 16, t1_cx + 28, t1_cy + 16)
        t1_occluded = occ_zone[0] + 8 <= t1_cx <= occ_zone[2] - 8

        # Tool 2: Bipolar Forceps working steadily in lower-left/mid quadrant
        t2_cx = 108.0 + 24.0 * math.sin(f * 0.08)
        t2_cy = 218.0 + 10.0 * math.cos(f * 0.08)
        t2_box = (t2_cx - 26, t2_cy - 15, t2_cx + 26, t2_cy + 15)

        # Tool 3: Clip Applier active early, then vanishes mid-frame at f >= 68 (no edge exit!)
        t3_cx = 262.0 + 12.0 * math.cos(f * 0.10)
        t3_cy = 88.0 + 10.0 * math.sin(f * 0.10)
        t3_box = (t3_cx - 24, t3_cy - 14, t3_cx + 24, t3_cy + 14)
        t3_present = f < 68

        dets: list[ToolDetection] = []
        vis_truth: list[tuple[int, str, tuple[float, float, float, float]]] = []

        if not t1_occluded:
            dets.append(
                ToolDetection(
                    bbox=t1_box,
                    confidence=0.91,
                    class_id=2,
                    class_name="needle_driver",
                    embedding=_make_embedding(1),
                )
            )
            vis_truth.append((1, "needle_driver", t1_box))

        dets.append(
            ToolDetection(
                bbox=t2_box,
                confidence=0.89,
                class_id=0,
                class_name="bipolar_forceps",
                embedding=_make_embedding(2),
            )
        )
        vis_truth.append((2, "bipolar_forceps", t2_box))

        if t3_present:
            dets.append(
                ToolDetection(
                    bbox=t3_box,
                    confidence=0.87,
                    class_id=5,
                    class_name="clip_applier",
                    embedding=_make_embedding(3),
                )
            )
            vis_truth.append((3, "clip_applier", t3_box))

        frames.append(
            {
                "frame": f,
                "occ_zone": occ_zone,
                "detections": dets,
                "vis_truth": vis_truth,
            }
        )
    return frames


class _RasterCanvas:
    """Fast indexed-palette pixel buffer for zero-dependency GIF rendering."""

    def __init__(self, width: int, height: int, bg_idx: int = 0) -> None:
        self.width = width
        self.height = height
        self.buf = bytearray([bg_idx] * (width * height))

    def fill_rect(self, x1: int, y1: int, x2: int, y2: int, color_idx: int) -> None:
        x1 = max(0, min(self.width, x1))
        x2 = max(0, min(self.width, x2))
        y1 = max(0, min(self.height, y1))
        y2 = max(0, min(self.height, y2))
        if x2 <= x1 or y2 <= y1:
            return
        row_bytes = bytes([color_idx]) * (x2 - x1)
        for y in range(y1, y2):
            off = y * self.width + x1
            self.buf[off : off + (x2 - x1)] = row_bytes

    def draw_rect(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color_idx: int,
        thickness: int = 2,
        dashed: bool = False,
    ) -> None:
        for t in range(thickness):
            for x in range(max(0, x1 + t), min(self.width, x2 - t)):
                if dashed and (x // 5) % 2 == 1:
                    continue
                if 0 <= y1 + t < self.height:
                    self.buf[(y1 + t) * self.width + x] = color_idx
                if 0 <= y2 - 1 - t < self.height:
                    self.buf[(y2 - 1 - t) * self.width + x] = color_idx
            for y in range(max(0, y1 + t), min(self.height, y2 - t)):
                if dashed and (y // 5) % 2 == 1:
                    continue
                if 0 <= x1 + t < self.width:
                    self.buf[y * self.width + (x1 + t)] = color_idx
                if 0 <= x2 - 1 - t < self.width:
                    self.buf[y * self.width + (x2 - 1 - t)] = color_idx

    def draw_line(
        self, x0: int, y0: int, x1: int, y1: int, color_idx: int, thickness: int = 2
    ) -> None:
        steps = max(1, abs(x1 - x0), abs(y1 - y0))
        for s in range(steps + 1):
            px = int(round(x0 + (x1 - x0) * s / steps))
            py = int(round(y0 + (y1 - y0) * s / steps))
            self.fill_rect(
                px - thickness // 2,
                py - thickness // 2,
                px + (thickness + 1) // 2,
                py + (thickness + 1) // 2,
                color_idx,
            )

    def draw_text(self, x: int, y: int, text: str, color_idx: int = 11, scale: int = 1) -> None:
        cx = x
        for ch in text.upper():
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        self.fill_rect(
                            cx + gx * scale,
                            y + gy * scale,
                            cx + (gx + 1) * scale,
                            y + (gy + 1) * scale,
                            color_idx,
                        )
            cx += 6 * scale


def _draw_instrument_body(
    canvas: _RasterCanvas,
    ox: int,
    oy: int,
    bbox: tuple[float, float, float, float],
    panel_w: int,
) -> None:
    """Draw metallic surgical instrument shaft + articulated jaw inside bbox."""
    x1, y1, x2, y2 = bbox
    cx = int(ox + (x1 + x2) * 0.5)
    cy = int(oy + (y1 + y2) * 0.5)
    # Shaft entering from nearest edge
    port_x = ox + 4 if (x1 + x2) * 0.5 < panel_w * 0.5 else ox + panel_w - 4
    port_y = oy + 255
    canvas.draw_line(port_x, port_y, cx, cy, color_idx=4, thickness=4)
    canvas.fill_rect(cx - 10, cy - 4, cx + 10, cy + 4, 5)


def _lzw_compress_gif(indices: bytes, min_code_size: int = 4) -> bytes:
    """Standard GIF LZW encoder with dynamic code widths up to 12 bits."""
    clear_code = 1 << min_code_size
    eoi_code = clear_code + 1
    next_code = eoi_code + 1
    code_size = min_code_size + 1
    max_table = 4096

    dictionary: dict[bytes, int] = {bytes([i]): i for i in range(clear_code)}
    out = bytearray()
    bit_buf = 0
    bit_count = 0

    def emit(code: int, width: int) -> None:
        nonlocal bit_buf, bit_count
        bit_buf |= code << bit_count
        bit_count += width
        while bit_count >= 8:
            out.append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_count -= 8

    emit(clear_code, code_size)
    if not indices:
        emit(eoi_code, code_size)
        if bit_count > 0:
            out.append(bit_buf & 0xFF)
        return bytes(out)

    w = bytes([indices[0]])
    for b in indices[1:]:
        wb = w + bytes([b])
        if wb in dictionary:
            w = wb
        else:
            emit(dictionary[w], code_size)
            if next_code < max_table:
                dictionary[wb] = next_code
                next_code += 1
                if next_code > (1 << code_size) and code_size < 12:
                    code_size += 1
            else:
                emit(clear_code, code_size)
                dictionary = {bytes([i]): i for i in range(clear_code)}
                next_code = eoi_code + 1
                code_size = min_code_size + 1
            w = bytes([b])

    emit(dictionary[w], code_size)
    emit(eoi_code, code_size)
    if bit_count > 0:
        out.append(bit_buf & 0xFF)
    return bytes(out)


def write_gif89a(frames: list[_RasterCanvas], output_path: Path, delay_cs: int = 7) -> None:
    """Write a looping GIF89a animation from indexed ``_RasterCanvas`` frames."""
    w = frames[0].width
    h = frames[0].height
    out = bytearray()
    # Header + Logical Screen Descriptor (16 colors -> packed=0xF3 -> 2^(3+1)=16)
    out.extend(b"GIF89a")
    out.extend(struct.pack("<HHBBB", w, h, 0xF3, 0, 0))
    # Global Color Table (16 * 3 bytes)
    for r, g, b in _PALETTE:
        out.extend(bytes((r, g, b)))
    # Netscape 2.0 infinite loop extension
    out.extend(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")

    for frame in frames:
        # Graphic Control Extension (8 bytes: 0x21, 0xF9, size=4, flags=0x04, delay, trans_idx=0, term=0)
        out.extend(struct.pack("<BBBBHBB", 0x21, 0xF9, 4, 0x04, delay_cs, 0, 0))

        # Image Descriptor
        out.extend(struct.pack("<BHHHHB", 0x2C, 0, 0, w, h, 0))
        min_code_size = 4
        out.append(min_code_size)
        compressed = _lzw_compress_gif(bytes(frame.buf), min_code_size=min_code_size)
        for pos in range(0, len(compressed), 255):
            chunk = compressed[pos : pos + 255]
            out.append(len(chunk))
            out.extend(chunk)
        out.append(0)  # Block terminator

    out.append(0x3B)  # GIF Trailer
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(out))


def generate_pure_gif(output_path: Path, num_frames: int = 120) -> Path:
    """Render side-by-side comparison GIF using pure Python + real SurgTrackPipeline."""
    panel_w, panel_h = 360, 270
    header_h = 26
    total_w, total_h = panel_w * 2 + 4, panel_h + header_h

    cfg = SurgTrackConfig()
    cfg.detector.backend = "synthetic"
    cfg.frame_width = panel_w
    cfg.frame_height = panel_h
    cfg.tracker.min_hits = 1
    cfg.tracker.max_occlusion_frames = 90
    cfg.safety.occlusion_warning_frames = 12
    cfg.safety.missing_alarm_frames = 22
    cfg.safety.min_track_age_for_inventory = 3

    pipeline = SurgTrackPipeline(cfg=cfg)
    scenario = _simulate_scenario(num_frames=num_frames)

    # Naive per-frame detector state: loses ID immediately when detection vanishes
    naive_next_id = 1
    naive_active: dict[int, int] = {}  # gt_id -> assigned naive_id

    gif_frames: list[_RasterCanvas] = []
    for item in scenario:
        f = item["frame"]
        occ_x1, occ_y1, occ_x2, occ_y2 = item["occ_zone"]
        dets: list[ToolDetection] = item["detections"]
        vis_truth: list[tuple[int, str, tuple[float, float, float, float]]] = item["vis_truth"]

        res = pipeline.process_detections(dets, frame_size=(panel_w, panel_h))

        # Update naive baseline
        present_gt = {gt_id for gt_id, _, _ in vis_truth}
        for lost_gt in [k for k in naive_active if k not in present_gt]:
            del naive_active[lost_gt]
        for gt_id in sorted(present_gt):
            if gt_id not in naive_active:
                naive_active[gt_id] = naive_next_id
                naive_next_id += 1

        canvas = _RasterCanvas(total_w, total_h, bg_idx=0)

        # Top header bar
        canvas.fill_rect(0, 0, total_w, header_h, 14)
        canvas.draw_text(10, 9, "BASELINE: PER-FRAME DETECTOR (NO RE-ID)", 9, 1)
        canvas.draw_text(panel_w + 14, 9, "SURGTRACK: BYTETRACK + TRANSFORMER RE-ID", 6, 1)

        for panel_idx, ox in enumerate((0, panel_w + 4)):
            oy = header_h
            # Endoscopic tissue background
            canvas.fill_rect(ox + 6, oy + 6, ox + panel_w - 6, oy + panel_h - 6, 1)
            canvas.fill_rect(ox + 28, oy + 32, ox + panel_w - 30, oy + panel_h - 32, 2)

            # Draw visible instrument shafts/tips FIRST (behind occluding tissue flap)
            for _, _, bbox in vis_truth:
                _draw_instrument_body(canvas, ox, oy, bbox, panel_w)

            # Draw tissue occlusion lobe in the middle
            canvas.fill_rect(ox + occ_x1, oy + occ_y1, ox + occ_x2, oy + occ_y2, 3)
            canvas.draw_rect(ox + occ_x1, oy + occ_y1, ox + occ_x2, oy + occ_y2, 2, 1)
            canvas.draw_text(ox + occ_x1 + 12, oy + occ_y1 + 8, "TISSUE", 11, 1)
            canvas.draw_text(ox + occ_x1 + 6, oy + occ_y1 + 18, "OCCLUSION", 11, 1)

            if panel_idx == 0:
                # Naive baseline annotations
                for gt_id, _cname, bbox in vis_truth:
                    nid = naive_active[gt_id]
                    bx1, by1, bx2, by2 = [int(v) for v in bbox]
                    cidx = 9 if nid != gt_id else _TOOL_COLOR_IDXS[(nid - 1) % 4]
                    canvas.draw_rect(ox + bx1, oy + by1, ox + bx2, oy + by2, cidx, 2)
                    label = f"ID {nid}" + (" SWITCH!" if nid != gt_id else "")
                    canvas.fill_rect(
                        ox + bx1, oy + max(6, by1 - 11), ox + bx1 + len(label) * 6 + 4, oy + by1, 13
                    )
                    canvas.draw_text(ox + bx1 + 2, oy + max(8, by1 - 9), label, cidx, 1)

                # Baseline has no safety counter
                canvas.fill_rect(ox + 185, oy + 10, ox + 350, oy + 38, 13)
                canvas.draw_text(ox + 192, oy + 16, "NO OCCLUSION MEMORY", 12, 1)
                canvas.draw_text(ox + 192, oy + 26, "NO SAFETY COUNT", 12, 1)
            else:
                # SurgTrack annotations + Kalman occluded predictions + Safety HUD
                for tr in res.tracks:
                    bx1, by1, bx2, by2 = [int(v) for v in tr.bbox]
                    is_occ = tr.status == TrackStatus.OCCLUDED
                    cidx = 12 if is_occ else _TOOL_COLOR_IDXS[(tr.track_id - 1) % 4]
                    canvas.draw_rect(ox + bx1, oy + by1, ox + bx2, oy + by2, cidx, 2, dashed=is_occ)

                    # Draw trajectory tail
                    if len(tr.history) >= 2:
                        for i in range(max(1, len(tr.history) - 12), len(tr.history)):
                            p0 = tr.history[i - 1]
                            p1 = tr.history[i]
                            canvas.draw_line(
                                ox + int(p0[0]),
                                oy + int(p0[1]),
                                ox + int(p1[0]),
                                oy + int(p1[1]),
                                cidx,
                                1,
                            )

                    if is_occ:
                        tag = f"ID {tr.track_id} OCCL"
                    elif tr.reid_recovered:
                        tag = f"ID {tr.track_id} RE-ID"
                    else:
                        tag = f"ID {tr.track_id}"
                    canvas.fill_rect(
                        ox + bx1, oy + max(6, by1 - 11), ox + bx1 + len(tag) * 6 + 4, oy + by1, 13
                    )
                    canvas.draw_text(
                        ox + bx1 + 2, oy + max(8, by1 - 9), tag, 11 if not is_occ else 12, 1
                    )

                # OR Safety Counter HUD
                safety = res.safety
                banner_col = 15
                banner_txt = "OR SAFETY: VERIFIED"
                if safety.highest_severity == SafetySeverity.CRITICAL:
                    banner_col = 10
                    banner_txt = "ALARM: TOOL MISSING!"
                elif safety.highest_severity == SafetySeverity.WARNING:
                    banner_col = 8
                    banner_txt = "WARN: TOOL OCCLUDED"
                elif safety.highest_severity == SafetySeverity.RECOVERED:
                    banner_col = 7
                    banner_txt = "RE-ID: ID RECOVERED"

                canvas.fill_rect(ox + 188, oy + 10, ox + 350, oy + 52, 13)
                canvas.fill_rect(ox + 188, oy + 10, ox + 350, oy + 23, banner_col)
                canvas.draw_text(ox + 193, oy + 13, banner_txt, 11, 1)
                counts_txt = (
                    f"EXP:{safety.expected_in_field} VIS:{safety.active_visible} "
                    f"MISS:{safety.unaccounted_missing}"
                )
                canvas.draw_text(ox + 193, oy + 29, counts_txt, 11, 1)
                canvas.draw_text(ox + 193, oy + 40, f"FRAME {f:03d} | 30FPS TGT", 12, 1)

        # Center divider
        canvas.fill_rect(panel_w, 0, panel_w + 4, total_h, 11)
        gif_frames.append(canvas)

    write_gif89a(gif_frames, output_path, delay_cs=7)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SurgTrack portfolio demo")
    parser.add_argument("--backend", choices=["pure", "opencv"], default="pure")
    parser.add_argument("--output", default="assets/occlusion_demo.gif")
    parser.add_argument("--frames", type=int, default=120)
    args = parser.parse_args()

    out = Path(args.output)
    if args.backend == "pure":
        generate_pure_gif(out, num_frames=args.frames)
        print(f"Generated animated demo GIF: {out} ({out.stat().st_size} bytes)")
    else:
        import cv2  # type: ignore
        import numpy as np  # noqa: F401

        from surgtrack.viz.overlay import render_frame_overlay

        panel_w, panel_h = 640, 480
        cfg = SurgTrackConfig()
        cfg.detector.backend = "synthetic"
        cfg.frame_width = panel_w
        cfg.frame_height = panel_h
        pipeline = SurgTrackPipeline(cfg=cfg)
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (panel_w, panel_h)
        )
        for item in _simulate_scenario(num_frames=args.frames):
            frame = np.full((panel_h, panel_w, 3), (38, 42, 92), dtype=np.uint8)
            scaled_dets = [
                ToolDetection(
                    bbox=tuple(v * 1.75 for v in d.bbox),  # type: ignore
                    confidence=d.confidence,
                    class_id=d.class_id,
                    class_name=d.class_name,
                    embedding=d.embedding,
                )
                for d in item["detections"]
            ]
            res = pipeline.process_detections(scaled_dets, frame_size=(panel_w, panel_h))
            writer.write(render_frame_overlay(frame, res))
        writer.release()
        print(f"Generated MP4 demo: {out}")


if __name__ == "__main__":
    main()
