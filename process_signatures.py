import html
import importlib
import math
import os
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ==============================================================================
# CONFIGURATION CONSTANTS
# ==============================================================================
INK_THRESHOLD = 222       # Paper-to-ink cutoff (0-255 normalized; higher captures lighter ink/stamps)
ALPHA_SOFTNESS = 34       # Soft ramp width for anti-aliased stroke edges
FORCE_BLACK_INK = False   # True = solid dark black ink; False = preserve natural pen/stamp color
PADDING_RATIO = 0.12      # Transparent padding ratio relative to signature's larger dimension
MIN_PADDING_PX = 40       # Minimum transparent padding (pixels) on all four sides

# Per-file overrides for custom adjustments (key = exact input filename)
# Supported keys:
#   "rotate": 0 | 90 | 180 | 270   (counter-clockwise degrees applied after EXIF transpose, overrides auto-90)
#   "extra_rotate": 90 | 180 | 270 (additional CCW rotation applied after auto-orientation)
#   "deskew": bool                 (enable/disable automatic slight-tilt correction)
#   "threshold": int               (override INK_THRESHOLD)
#   "softness": int                (override ALPHA_SOFTNESS)
#   "force_black": bool            (override FORCE_BLACK_INK)
#   "crop_box": (x1, y1, x2, y2)   (normalized 0.0-1.0 ROI on EXIF-transposed input before processing)
PER_FILE_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "WhatsApp Image 2026-12-06 at 20.14.55.jpeg": {
        "threshold": 243,
        "softness": 24,
        "crop_box": (0.06, 0.05, 0.94, 0.93),
        "deskew": False,
    },
    "WhatsApp Image 2026-12-06 at 20.15.34.jpeg": {
        "threshold": 242,
        "softness": 24,
        "crop_box": (0.07, 0.08, 0.89, 0.89),
        "deskew": False,
    },
    "WhatsApp Image 2026-12-06 at 20.15.35.jpeg": {
        "threshold": 244,
        "softness": 22,
    },
    "WhatsApp Image 2026-12-06 at 20.15.35 (1).jpeg": {
        "threshold": 244,
        "softness": 22,
    },
    "WhatsApp Image 2026-12-06 at 20.52.26.jpeg": {
        "threshold": 236,
        "softness": 28,
        "crop_box": (0.550, 0.12, 0.99, 0.49),
    },
    "WhatsApp Image 2026-12-06 at 20.53.43.jpeg": {
        "threshold": 228,
        "softness": 30,
        "crop_box": (0.52, 0.10, 0.92, 0.48),
    },
    "WhatsApp Image 2026-12-06 at 20.55.00.jpeg": {
        "threshold": 228,
        "softness": 30,
        "crop_box": (0.51, 0.08, 0.94, 0.45),
    },
    "WhatsApp Image 2026-12-06 at 20.56.54.jpeg": {
        "threshold": 228,
        "softness": 30,
        "crop_box": (0.10, 0.035, 0.72, 0.220),
        "rotate": 0,
    },
    "WhatsApp Image 2026-12-06 at 20.59.21.jpeg": {
        "threshold": 195,
        "softness": 24,
        "pre_blur": 5,
        "crop_box": (0.312, 0.425, 0.625, 0.630),
    },
}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
OUTPUT_DIR_NAME = "output_ttd"
INPUT_SUBFOLDER_NAME = "input_ttd"
PREVIEW_HTML_NAME = "preview.html"


# ==============================================================================
# DEPENDENCY CHECK & AUTO-INSTALL
# ==============================================================================
def find_input_files(workspace_root: Path) -> Tuple[Path, List[Path]]:
    """Locate input directory (input_ttd if it exists, else root) and collect image files."""
    input_dir = workspace_root / INPUT_SUBFOLDER_NAME
    if not input_dir.is_dir():
        input_dir = workspace_root

    files: List[Path] = []
    for entry in sorted(input_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir():
            continue
        if entry.parent.name == OUTPUT_DIR_NAME:
            continue
        if entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(entry)
    return input_dir, files


def ensure_dependencies(has_heic: bool) -> None:
    """Verify required packages are installed, installing any missing ones via pip."""
    required = [
        ("cv2", "opencv-python"),
        ("numpy", "numpy"),
        ("PIL", "pillow"),
    ]
    if has_heic:
        required.append(("pillow_heif", "pillow-heif"))

    missing_packages: List[str] = []
    for import_name, pip_name in required:
        try:
            importlib.import_module(import_name)
        except ImportError:
            missing_packages.append(pip_name)

    if missing_packages:
        print(f"Installing missing dependencies: {', '.join(missing_packages)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing_packages])


# ==============================================================================
# IMAGE PROCESSING PIPELINE
# ==============================================================================
def estimate_background_illumination(bgr: "np.ndarray") -> "np.ndarray":
    """
    Estimate uneven paper lighting and shadows per BGR channel using morphological
    closing (removes dark pen strokes while preserving shadow edges) + smooth blur.
    """
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    min_dim = min(h, w)
    # Kernel wide enough to bridge thick/blurry stroke intersections & block stamp letters
    k_close = max(45, int(min_dim * 0.055) | 1)
    k_close = min(k_close, 75)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))

    k_blur = max(15, int(min_dim * 0.025) | 1)
    k_blur = min(k_blur, 41)

    bg_channels = []
    for ch in cv2.split(bgr):
        closed = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, kernel)
        smoothed = cv2.medianBlur(closed, k_blur)
        bg_channels.append(smoothed)

    bg = cv2.merge(bg_channels).astype(np.float32)
    return np.maximum(bg, 1.0)


def extract_signature_rgba(
    bgr: "np.ndarray",
    threshold: int,
    softness: int,
    force_black: bool,
) -> "np.ndarray":
    """
    Normalize lighting against estimated background and extract foreground strokes
    onto a transparent RGBA canvas with anti-aliased alpha and color decontamination.
    """
    import cv2
    import numpy as np

    bg = estimate_background_illumination(bgr)
    norm_bgr = np.clip((bgr.astype(np.float32) / bg) * 255.0, 0.0, 255.0)

    # Combine perceptual luminance and min-channel so colored (purple/blue) stamp ink keeps strong contrast
    norm_u8 = norm_bgr.astype(np.uint8)
    gray_lum = cv2.cvtColor(norm_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    min_ch = np.min(norm_bgr, axis=2)
    ink_signal = 0.55 * gray_lum + 0.45 * min_ch

    # Soft linear alpha ramp for crisp, anti-aliased pen edges
    soft = max(float(softness), 1.0)
    alpha_f = np.clip((float(threshold) - ink_signal) / soft, 0.0, 1.0)
    # Subtle contrast boost on core strokes while keeping edges smooth
    alpha_u8 = np.clip(alpha_f * 255.0, 0.0, 255.0).astype(np.uint8)

    if force_black:
        out_rgb = np.full((bgr.shape[0], bgr.shape[1], 3), 12, dtype=np.uint8)
    else:
        # Un-blend normalized color against white paper (255) to eliminate white edge halos
        alpha_safe = np.maximum(alpha_f[:, :, None], 0.18)
        decontam_bgr = (norm_bgr - (1.0 - alpha_f[:, :, None]) * 255.0) / alpha_safe
        decontam_bgr = np.clip(decontam_bgr, 0.0, 255.0).astype(np.uint8)
        out_rgb = cv2.cvtColor(decontam_bgr, cv2.COLOR_BGR2RGB)

    rgba = np.dstack([out_rgb, alpha_u8])
    return rgba


def filter_borders_and_noise(rgba: "np.ndarray", remove_border_artifacts: bool = True) -> "np.ndarray":
    """
    Remove outer border/table-edge artifacts and tiny isolated paper dust specks
    while preserving genuine signature strokes and nearby punctuation/dots.
    """
    import cv2
    import numpy as np

    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    binary = (alpha > 18).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return rgba

    img_area = h * w
    min_speck_area = max(30, int(img_area * 0.0001))
    edge_tol = max(3, int(min(h, w) * 0.01))
    narrow_band_x = int(w * 0.07)
    narrow_band_y = int(h * 0.07)
    wide_band_x = int(w * 0.24)
    wide_band_y = int(h * 0.24)

    # Identify significant core components first
    keep_mask = np.zeros(num_labels, dtype=bool)
    core_boxes: List[Tuple[int, int, int, int]] = []

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        touches_left = x <= edge_tol
        touches_right = (x + bw) >= (w - edge_tol)
        touches_top = y <= edge_tol
        touches_bottom = (y + bh) >= (h - edge_tol)

        if remove_border_artifacts and (touches_left or touches_right or touches_top or touches_bottom):
            # Reject thin border lines hugging the specific edge they touch
            is_edge_strip = (
                (touches_left and (x + bw) <= narrow_band_x)
                or (touches_right and x >= (w - narrow_band_x))
                or (touches_top and (y + bh) <= narrow_band_y)
                or (touches_bottom and y >= (h - narrow_band_y))
            )
            # Reject table mats / bezels spanning along an edge inside the outer perimeter band
            is_edge_mat = (
                (touches_top and (y + bh) <= wide_band_y and bw > w * 0.45)
                or (touches_bottom and y >= (h - wide_band_y) and bw > w * 0.45)
                or (touches_left and (x + bw) <= wide_band_x and bh > h * 0.45)
                or (touches_right and x >= (w - wide_band_x) and bh > h * 0.45)
            )
            fill_ratio = area / max(bw * bh, 1)
            is_solid_edge_block = fill_ratio > 0.45 and area > img_area * 0.03
            if is_edge_strip or is_edge_mat or is_solid_edge_block:
                continue

        if area >= min_speck_area:
            keep_mask[lbl] = True
            core_boxes.append((x, y, x + bw, y + bh))

    # Keep small components (like detached dots/accents) only if close to a core stroke
    proximity = max(18, int(min(h, w) * 0.035))
    for lbl in range(1, num_labels):
        if keep_mask[lbl]:
            continue
        x, y, bw, bh, area = stats[lbl]
        if area < 4:
            continue
        touches_border = (
            x <= edge_tol
            or y <= edge_tol
            or (x + bw) >= (w - edge_tol)
            or (y + bh) >= (h - edge_tol)
        )
        if remove_border_artifacts and touches_border:
            continue
        cx1, cy1, cx2, cy2 = x, y, x + bw, y + bh
        for bx1, by1, bx2, by2 in core_boxes:
            if (
                cx2 >= bx1 - proximity
                and cx1 <= bx2 + proximity
                and cy2 >= by1 - proximity
                and cy1 <= by2 + proximity
            ):
                keep_mask[lbl] = True
                break

    # Fallback: if everything was filtered out, keep the largest component
    if not np.any(keep_mask[1:]) and num_labels > 1:
        largest_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        keep_mask[largest_lbl] = True

    cleaned = rgba.copy()
    valid_pixels = keep_mask[labels]
    cleaned[~valid_pixels, 3] = 0
    return cleaned


def rotate_rgba_exact(rgba: "np.ndarray", ccw_degrees: int) -> "np.ndarray":
    """Rotate RGBA array by exact multiples of 90 degrees counter-clockwise."""
    import cv2

    deg = ccw_degrees % 360
    if deg == 90:
        return cv2.rotate(rgba, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if deg == 180:
        return cv2.rotate(rgba, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(rgba, cv2.ROTATE_90_CLOCKWISE)
    return rgba


def rotate_rgba_arbitrary(rgba: "np.ndarray", angle_deg: float) -> "np.ndarray":
    """
    Rotate RGBA array by an arbitrary angle (counter-clockwise positive) while
    expanding the canvas so zero strokes are clipped and keeping transparent padding clean.
    """
    import cv2
    import numpy as np

    if abs(angle_deg) < 0.4:
        return rgba

    h, w = rgba.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a = abs(mat[0, 0])
    sin_a = abs(mat[0, 1])

    new_w = int(math.ceil(h * sin_a + w * cos_a))
    new_h = int(math.ceil(h * cos_a + w * sin_a))
    mat[0, 2] += (new_w / 2.0) - cx
    mat[1, 2] += (new_h / 2.0) - cy

    # Premultiply RGB by alpha before interpolation to avoid dark fringes, then un-premultiply
    alpha_f = rgba[:, :, 3:4].astype(np.float32) / 255.0
    premult = np.dstack([rgba[:, :, :3].astype(np.float32) * alpha_f, rgba[:, :, 3:4].astype(np.float32)])

    rotated = cv2.warpAffine(
        premult,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    out_a = np.clip(rotated[:, :, 3], 0.0, 255.0)
    safe_a = np.maximum(out_a[:, :, None] / 255.0, 1e-4)
    out_rgb = np.where(
        out_a[:, :, None] > 1.0,
        np.clip(rotated[:, :, :3] / safe_a, 0.0, 255.0),
        0.0,
    )
    return np.dstack([out_rgb.astype(np.uint8), out_a.astype(np.uint8)])


def compute_skew_angle(alpha: "np.ndarray") -> float:
    """
    Estimate slight tilt/skew (within +/-20 degrees) using minimum-area bounding box
    of foreground strokes. Returns CCW angle needed to level the signature.
    """
    import cv2
    import numpy as np

    ys, xs = np.where(alpha > 25)
    if len(xs) < 40:
        return 0.0

    # Subsample for speed on large images
    if len(xs) > 25000:
        step = len(xs) // 25000
        xs = xs[::step]
        ys = ys[::step]

    pts = np.column_stack([xs, ys]).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    (_, _), (rw, rh), angle = rect

    # Normalize OpenCV minAreaRect angle to align the longer axis horizontally
    if rw < rh:
        angle = angle - 90.0
    while angle <= -90.0:
        angle += 180.0
    while angle > 90.0:
        angle -= 180.0

    # Only correct genuine slight camera tilts (within +/-5.5 degrees)
    if 1.2 <= abs(angle) <= 5.5:
        return angle
    return 0.0


def find_foreground_bbox(rgba: "np.ndarray") -> Optional[Tuple[int, int, int, int]]:
    """
    Find tight bounding box around the main signature strokes, ignoring stray outer specks.
    """
    import cv2
    import numpy as np

    alpha = rgba[:, :, 3]
    binary = (alpha > 15).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        ys, xs = np.where(alpha > 10)
        if len(xs) == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    # Ignore tiny isolated specks (< 0.05% of largest component) outside the main cluster
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    min_keep_area = max(12, int(max_area * 0.0005))

    x1_list, y1_list, x2_list, y2_list = [], [], [], []
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        if area >= min_keep_area:
            x1_list.append(x)
            y1_list.append(y)
            x2_list.append(x + bw)
            y2_list.append(y + bh)

    if not x1_list:
        ys, xs = np.where(alpha > 10)
        if len(xs) == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    return min(x1_list), min(y1_list), max(x2_list), max(y2_list)


def smart_crop_and_pad(
    rgba: "np.ndarray",
    padding_ratio: float,
    min_padding_px: int,
) -> "np.ndarray":
    """Crop tightly to signature bbox and place on a generous transparent canvas."""
    import numpy as np

    bbox = find_foreground_bbox(rgba)
    if bbox is None:
        return rgba

    x1, y1, x2, y2 = bbox
    cropped = rgba[y1:y2, x1:x2]
    ch, cw = cropped.shape[:2]

    pad = max(min_padding_px, int(round(max(cw, ch) * padding_ratio)))
    canvas = np.zeros((ch + 2 * pad, cw + 2 * pad, 4), dtype=np.uint8)
    canvas[pad : pad + ch, pad : pad + cw] = cropped
    return canvas


def process_single_image(
    input_path: Path,
    output_path: Path,
    overrides: Dict[str, Any],
) -> Dict[str, Any]:
    """Run full signature extraction, orientation correction, crop, and export for one file."""
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(input_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode not in ("RGB", "RGBA"):
            pil_img = pil_img.convert("RGB")
        orig_w, orig_h = pil_img.size
        rgb = np.array(pil_img.convert("RGB"))

    actions: List[str] = []

    # Optional normalized ROI crop before extraction (helpful for screenshots/crowded pages)
    crop_box = overrides.get("crop_box")
    if crop_box is not None:
        rx1, ry1, rx2, ry2 = crop_box
        h, w = rgb.shape[:2]
        cx1 = max(0, min(w - 1, int(round(rx1 * w))))
        cy1 = max(0, min(h - 1, int(round(ry1 * h))))
        cx2 = max(cx1 + 1, min(w, int(round(rx2 * w))))
        cy2 = max(cy1 + 1, min(h, int(round(ry2 * h))))
        rgb = rgb[cy1:cy2, cx1:cx2]
        actions.append(f"ROI crop {crop_box}")

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    pre_blur = int(overrides.get("pre_blur", 0))
    if pre_blur >= 3:
        k = pre_blur | 1
        bgr = cv2.GaussianBlur(bgr, (k, k), 0)
        actions.append(f"pre-blur {k}x{k}")

    threshold = int(overrides.get("threshold", INK_THRESHOLD))
    softness = int(overrides.get("softness", ALPHA_SOFTNESS))
    force_black = bool(overrides.get("force_black", FORCE_BLACK_INK))

    rgba = extract_signature_rgba(bgr, threshold=threshold, softness=softness, force_black=force_black)
    rgba = filter_borders_and_noise(rgba, remove_border_artifacts=(crop_box is None))

    # Orientation check
    if "rotate" in overrides:
        rot_deg = int(overrides["rotate"]) % 360
        if rot_deg != 0:
            rgba = rotate_rgba_exact(rgba, rot_deg)
            actions.append(f"override rotate {rot_deg}° CCW")
    else:
        bbox = find_foreground_bbox(rgba)
        if bbox is not None:
            bx1, by1, bx2, by2 = bbox
            bw, bh = bx2 - bx1, by2 - by1
            if bh > bw * 1.15:
                rgba = rotate_rgba_exact(rgba, 90)
                actions.append("auto-rotate 90° CCW (vertical -> landscape)")

    if "extra_rotate" in overrides:
        extra_deg = int(overrides["extra_rotate"]) % 360
        if extra_deg != 0:
            rgba = rotate_rgba_exact(rgba, extra_deg)
            actions.append(f"extra rotate {extra_deg}° CCW")

    # Slight skew/tilt correction (within +/-20 degrees)
    if overrides.get("deskew", True):
        skew = compute_skew_angle(rgba[:, :, 3])
        if abs(skew) >= 1.2:
            rgba = rotate_rgba_arbitrary(rgba, skew)
            actions.append(f"deskew {skew:+.1f}°")

    final_rgba = smart_crop_and_pad(rgba, PADDING_RATIO, MIN_PADDING_PX)
    out_h, out_w = final_rgba.shape[:2]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(final_rgba, mode="RGBA").save(output_path, format="PNG", optimize=True)

    return {
        "filename": input_path.name,
        "output_name": output_path.name,
        "input_rel": input_path.relative_to(output_path.parent.parent).as_posix(),
        "output_rel": output_path.relative_to(output_path.parent.parent).as_posix(),
        "orig_size": (orig_w, orig_h),
        "final_size": (out_w, out_h),
        "actions": actions,
    }


# ==============================================================================
# HTML PREVIEW GENERATOR
# ==============================================================================
def generate_preview_html(workspace_root: Path, results: List[Dict[str, Any]]) -> Path:
    """Create preview.html showing Original vs. Final Transparent PNG side-by-side."""
    rows_html: List[str] = []
    for idx, item in enumerate(results, start=1):
        in_url = urllib.parse.quote(item["input_rel"])
        out_url = urllib.parse.quote(item["output_rel"])
        fname = html.escape(item["filename"])
        out_name = html.escape(item["output_name"])
        ow, oh = item["orig_size"]
        fw, fh = item["final_size"]
        notes = html.escape(", ".join(item["actions"]) if item["actions"] else "none")

        rows_html.append(
            f"""
        <div class="card">
            <div class="card-header">
                <span class="badge">#{idx}</span>
                <strong>{fname}</strong>
                <span class="meta">Actions: {notes}</span>
            </div>
            <div class="comparison">
                <div class="pane">
                    <div class="pane-title">Original ({ow} &times; {oh} px)</div>
                    <div class="img-box orig-box">
                        <img src="{in_url}" alt="Original {fname}" loading="lazy">
                    </div>
                </div>
                <div class="pane">
                    <div class="pane-title">Final Transparent PNG &mdash; {out_name} ({fw} &times; {fh} px)</div>
                    <div class="img-box checker-box">
                        <img src="{out_url}" alt="Processed {out_name}" loading="lazy">
                    </div>
                </div>
            </div>
        </div>"""
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Signature Batch Processing Preview ({len(results)} files)</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            margin: 0;
            padding: 24px;
            background: #f3f4f6;
            color: #111827;
        }}
        h1 {{
            margin: 0 0 8px 0;
            font-size: 22px;
        }}
        .summary {{
            margin: 0 0 24px 0;
            color: #4b5563;
            font-size: 14px;
        }}
        .grid {{
            display: flex;
            flex-direction: column;
            gap: 20px;
            max-width: 1320px;
            margin: 0 auto;
        }}
        .card {{
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 10px;
            padding: 16px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
        }}
        .card-header {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 10px;
            margin-bottom: 12px;
            padding-bottom: 10px;
            border-bottom: 1px solid #f0f2f5;
        }}
        .badge {{
            background: #1f2937;
            color: #ffffff;
            font-size: 12px;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 999px;
        }}
        .meta {{
            margin-left: auto;
            font-size: 12px;
            color: #6b7280;
        }}
        .comparison {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
        }}
        @media (max-width: 800px) {{
            .comparison {{ grid-template-columns: 1fr; }}
        }}
        .pane-title {{
            font-size: 13px;
            font-weight: 600;
            color: #374151;
            margin-bottom: 8px;
        }}
        .img-box {{
            border: 1px solid #d1d5db;
            border-radius: 8px;
            padding: 12px;
            min-height: 220px;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
        }}
        .orig-box {{
            background: #e5e7eb;
        }}
        .checker-box {{
            background-color: #ffffff;
            background-image:
                linear-gradient(45deg, #d1d5db 25%, transparent 25%),
                linear-gradient(-45deg, #d1d5db 25%, transparent 25%),
                linear-gradient(45deg, transparent 75%, #d1d5db 75%),
                linear-gradient(-45deg, transparent 75%, #d1d5db 75%);
            background-size: 20px 20px;
            background-position: 0 0, 0 10px, 10px -10px, -10px 0;
        }}
        .img-box img {{
            max-width: 100%;
            max-height: 360px;
            object-fit: contain;
            display: block;
        }}
    </style>
</head>
<body>
    <div class="grid">
        <div>
            <h1>Signature Processing Preview</h1>
            <p class="summary">Processed {len(results)} image(s) into <code>{OUTPUT_DIR_NAME}/</code>. Transparent areas are shown over a gray/white checkerboard.</p>
        </div>
        {"".join(rows_html)}
    </div>
</body>
</html>
"""
    preview_path = workspace_root / PREVIEW_HTML_NAME
    preview_path.write_text(doc, encoding="utf-8")
    return preview_path


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
def main() -> None:
    workspace_root = Path(__file__).resolve().parent
    input_dir, input_files = find_input_files(workspace_root)

    if not input_files:
        print(f"No supported image files found in: {input_dir}")
        return

    has_heic = any(p.suffix.lower() == ".heic" for p in input_files)
    ensure_dependencies(has_heic=has_heic)

    if has_heic:
        import pillow_heif

        pillow_heif.register_heif_opener()

    output_dir = workspace_root / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(input_files)} image(s) in: {input_dir}")
    results: List[Dict[str, Any]] = []

    for input_path in input_files:
        output_path = output_dir / f"{input_path.stem}.png"
        overrides = PER_FILE_OVERRIDES.get(input_path.name, {})
        res = process_single_image(input_path, output_path, overrides)
        results.append(res)
        act_str = ", ".join(res["actions"]) if res["actions"] else "none"
        print(
            f"  [OK] {res['filename']} -> {res['output_name']} "
            f"({res['orig_size'][0]}x{res['orig_size'][1]} -> {res['final_size'][0]}x{res['final_size'][1]}) "
            f"| {act_str}"
        )

    preview_path = generate_preview_html(workspace_root, results)
    print(f"\nDone! Generated preview: {preview_path}")


if __name__ == "__main__":
    main()
