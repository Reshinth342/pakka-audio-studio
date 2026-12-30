"""Autonomous Gemini watermark detector for photos and videos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class DetectionResult:
    """Result of watermark detection on an image or video."""

    found: bool
    confidence: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    mask: np.ndarray  # uint8 HxW (0 or 255)
    alpha_estimate: Optional[np.ndarray]  # float32 HxW in [0, 1] or None
    corner: str
    method: str
    is_semi_transparent: bool = False


def generate_sparkle_template(size: int) -> np.ndarray:
    """Generate a canonical 4-pointed Gemini sparkle template (float32 in [0, 1])."""
    size = max(15, int(size) | 1)
    half = (size - 1) / 2.0
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = np.abs(x - half) / (half * 0.88)
    ny = np.abs(y - half) / (half * 0.88)

    # Astroid / 4-pointed star curve: |x|^p + |y|^p <= 1 with p ~ 0.58
    dist = np.power(np.clip(nx, 0.0, 2.0), 0.58) + np.power(np.clip(ny, 0.0, 2.0), 0.58)
    tmpl = np.clip((1.0 - dist) * 4.5 + 0.5, 0.0, 1.0)
    tmpl = cv2.GaussianBlur(tmpl, (3, 3), 0.6)
    return tmpl.astype(np.float32)


def _corner_roi_coords(
    width: int, height: int, corner: str, frac_w: float = 0.22, frac_h: float = 0.18
) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) for a named corner."""
    rw = max(64, int(width * frac_w))
    rh = max(64, int(height * frac_h))
    rw = min(rw, width)
    rh = min(rh, height)

    if corner == "bottom-right":
        return width - rw, height - rh, width, height
    if corner == "bottom-left":
        return 0, height - rh, rw, height
    if corner == "top-right":
        return width - rw, 0, width, rh
    if corner == "top-left":
        return 0, 0, rw, rh
    raise ValueError(f"Unknown corner: {corner}")


def _grad_mag(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _match_sparkle_in_roi(
    roi_gray: np.ndarray, min_dim: int
) -> tuple[float, tuple[int, int, int, int], np.ndarray]:
    """Multi-scale template matching for the Gemini 4-pointed sparkle."""
    rh, rw = roi_gray.shape[:2]
    roi_f = roi_gray.astype(np.float32) / 255.0
    roi_grad = _grad_mag(roi_f)

    # Candidate sparkle sizes relative to image min dimension
    scales = sorted(
        {
            max(15, int(min_dim * f) | 1)
            for f in (0.022, 0.030, 0.038, 0.048, 0.060, 0.075, 0.095)
        }
    )

    best_score = -1.0
    best_box = (0, 0, 0, 0)
    best_tmpl = np.zeros((15, 15), dtype=np.float32)

    for sz in scales:
        if sz >= rw - 2 or sz >= rh - 2:
            continue
        tmpl = generate_sparkle_template(sz)
        tmpl_grad = _grad_mag(tmpl)

        res_val = cv2.matchTemplate(roi_f, tmpl, cv2.TM_CCOEFF_NORMED)
        res_grd = cv2.matchTemplate(roi_grad, tmpl_grad, cv2.TM_CCOEFF_NORMED)

        # Also check inverted brightness (dark watermark on bright background)
        res_inv = cv2.matchTemplate(1.0 - roi_f, tmpl, cv2.TM_CCOEFF_NORMED)
        res_intensity = np.maximum(res_val, res_inv)

        combined = 0.55 * res_intensity + 0.45 * res_grd
        _, max_val, _, max_loc = cv2.minMaxLoc(combined)
        # Prefer realistic watermark sizes (>= 4.5% of min_dim) over tiny 15-25px background specks
        scale_bonus = 0.08 if sz >= max(35, int(min_dim * 0.045)) else 0.0
        adj_val = float(max_val) + scale_bonus
        if adj_val > best_score:
            best_score = adj_val
            best_box = (int(max_loc[0]), int(max_loc[1]), sz, sz)
            best_tmpl = tmpl

    return best_score, best_box, best_tmpl


def _refine_mask_from_residual(
    roi_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    tmpl: np.ndarray,
    sensitivity: float = 0.5,
) -> tuple[np.ndarray, Optional[np.ndarray], bool]:
    """Build a tight, accurate binary mask + alpha estimate around the matched sparkle box."""
    rh, rw = roi_bgr.shape[:2]
    bx, by, bw, bh = box
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Smooth background estimate
    ksize = max(15, (max(bw, bh) // 2) * 2 + 1)
    bg_blur = cv2.medianBlur(gray.astype(np.uint8), min(ksize, 51)).astype(np.float32)
    diff = gray - bg_blur
    abs_diff = np.abs(diff)

    # Tight window around the matched sparkle (avoid grabbing nearby pens/edges)
    pad = max(2, int(max(bw, bh) * 0.08))
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(rw, bx + bw + pad)
    y1 = min(rh, by + bh + pad)

    sub_diff = abs_diff[y0:y1, x0:x1]
    if sub_diff.size == 0:
        mask = np.zeros((rh, rw), dtype=np.uint8)
        return mask, None, False

    # Build the canonical sparkle template prior in ROI coordinates
    prior = np.zeros((rh, rw), dtype=np.uint8)
    if bw > 0 and bh > 0:
        resized_tmpl = cv2.resize(tmpl, (bw, bh), interpolation=cv2.INTER_LINEAR)
        prior[by : by + bh, bx : bx + bw] = (resized_tmpl > 0.16).astype(np.uint8) * 255

    # Only keep residual pixels that lie inside a slightly dilated sparkle prior
    dilate_prior_sz = max(5, (max(bw, bh) // 10) | 1)
    prior_zone = cv2.dilate(
        prior, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_prior_sz, dilate_prior_sz))
    )

    noise_floor = float(np.percentile(sub_diff, 45))
    thresh = max(8.0, noise_floor + (1.0 - sensitivity) * 18.0 + 8.0)

    local_mask = (sub_diff > thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    local_mask = cv2.morphologyEx(local_mask, cv2.MORPH_CLOSE, kernel)

    mask = np.zeros((rh, rw), dtype=np.uint8)
    mask[y0:y1, x0:x1] = local_mask
    # Constrain residual mask to the sparkle prior zone so adjacent objects aren't included
    mask = cv2.bitwise_and(mask, prior_zone)
    mask = cv2.bitwise_or(mask, prior)

    # Gentle dilation proportional to sparkle size to cover anti-aliased edge halos
    halo_sz = max(3, (max(bw, bh) // 16) | 1)
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_sz, halo_sz))
    mask = cv2.dilate(mask, dilate_k, iterations=1)

    # Estimate alpha for semi-transparent white overlays (skip when background is already near-white)
    alpha_map: Optional[np.ndarray] = None
    is_semi = False
    pos_diff = np.clip(diff, 0.0, 255.0)
    if np.any(mask > 0):
        mean_bg = float(np.mean(bg_blur[mask > 0]))
        denom = np.maximum(255.0 - bg_blur, 25.0)
        est = np.clip(pos_diff / denom, 0.0, 0.92)
        mean_alpha = float(np.mean(est[mask > 0]))
        if mean_bg < 205.0 and 0.10 <= mean_alpha <= 0.72:
            is_semi = True
            alpha_map = np.where(mask > 0, est, 0.0).astype(np.float32)

    return mask, alpha_map, is_semi


def create_manual_mask(
    width: int, height: int, bbox: tuple[int, int, int, int], pad: int = 4
) -> DetectionResult:
    """Create a DetectionResult from an explicit user-provided bounding box (x, y, w, h)."""
    x, y, w, h = bbox
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(width, x + w + pad)
    y1 = min(height, y + h + pad)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    return DetectionResult(
        found=True,
        confidence=1.0,
        bbox=(x0, y0, x1 - x0, y1 - y0),
        mask=mask,
        alpha_estimate=None,
        corner="manual",
        method="manual-roi",
        is_semi_transparent=False,
    )


def detect_on_image(
    image_bgr: np.ndarray,
    corner: str = "auto",
    sensitivity: float = 0.55,
) -> DetectionResult:
    """Detect Gemini watermark on a single BGR image."""
    h, w = image_bgr.shape[:2]
    min_dim = min(h, w)
    corners = (
        ["bottom-right", "bottom-left", "top-right", "top-left"]
        if corner == "auto"
        else [corner]
    )

    best_result: Optional[DetectionResult] = None
    best_score = -1.0

    for c in corners:
        x0, y0, x1, y1 = _corner_roi_coords(w, h, c)
        roi_bgr = image_bgr[y0:y1, x0:x1]
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        score, box, tmpl = _match_sparkle_in_roi(roi_gray, min_dim)
        # Strong prior: Gemini places watermarks in bottom-right
        weighted_score = score + (0.06 if c == "bottom-right" else 0.0)

        if weighted_score > best_score:
            best_score = weighted_score
            roi_mask, roi_alpha, is_semi = _refine_mask_from_residual(
                roi_bgr, box, tmpl, sensitivity=sensitivity
            )

            full_mask = np.zeros((h, w), dtype=np.uint8)
            full_mask[y0:y1, x0:x1] = roi_mask

            full_alpha = None
            if roi_alpha is not None:
                full_alpha = np.zeros((h, w), dtype=np.float32)
                full_alpha[y0:y1, x0:x1] = roi_alpha

            ys, xs = np.where(full_mask > 0)
            if len(xs) > 0 and len(ys) > 0:
                bx0, bx1 = int(xs.min()), int(xs.max()) + 1
                by0, by1 = int(ys.min()), int(ys.max()) + 1
                bbox = (bx0, by0, bx1 - bx0, by1 - by0)
            else:
                bbox = (x0 + box[0], y0 + box[1], box[2], box[3])

            # Confidence mapping
            conf = float(np.clip((score - 0.18) / 0.52, 0.0, 1.0))
            found = conf >= (0.35 - 0.15 * sensitivity)

            best_result = DetectionResult(
                found=found,
                confidence=round(conf, 3),
                bbox=bbox,
                mask=full_mask,
                alpha_estimate=full_alpha,
                corner=c,
                method="sparkle-template+residual",
                is_semi_transparent=is_semi,
            )

            # Early exit if bottom-right has high confidence
            if c == "bottom-right" and conf >= 0.72:
                break

    assert best_result is not None
    return best_result


def detect_on_video(
    video_path: str | Path,
    sample_frames: int = 16,
    corner: str = "auto",
    sensitivity: float = 0.55,
) -> DetectionResult:
    """Detect static Gemini/Veo watermark on a video using temporal persistence."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    indices = np.linspace(0, max(0, total_frames - 1), min(sample_frames, total_frames), dtype=int)
    frames: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError(f"No readable frames in video: {video_path}")

    # Temporal median frame suppresses moving background while keeping static watermark
    stack = np.stack(frames, axis=0)
    median_frame = np.median(stack, axis=0).astype(np.uint8)

    # First run image detection on the temporal median frame
    res = detect_on_image(median_frame, corner=corner, sensitivity=sensitivity)

    # Enhance with temporal gradient persistence in the detected corner
    c = res.corner if res.corner in {"bottom-right", "bottom-left", "top-right", "top-left"} else "bottom-right"
    x0, y0, x1, y1 = _corner_roi_coords(w, h, c)
    roi_grads = []
    for f in frames:
        g = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        roi_grads.append(_grad_mag(g))
    mean_grad = np.mean(np.stack(roi_grads, axis=0), axis=0)

    # Where static gradient persists across all sampled frames
    grad_thresh = max(0.06, float(np.percentile(mean_grad, 88)) * 0.85)
    static_edges = (mean_grad > grad_thresh).astype(np.uint8) * 255
    static_edges = cv2.dilate(static_edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Only refine with static edges if sparkle detection didn't find anything (e.g., "Veo" text badge)
    if res.found:
        res.method = "temporal-median+sparkle-template"
    else:
        # Check if there is a strong static edge cluster in the corner (e.g. "Veo" text badge)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(static_edges)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            valid = np.where((areas >= 25) & (areas <= (x1 - x0) * (y1 - y0) * 0.35))[0] + 1
            if len(valid) > 0:
                best_lbl = valid[int(np.argmax(areas[valid - 1]))]
                cx, cy, cw, ch, _ = stats[best_lbl]
                res.mask[y0:y1, x0:x1] = np.where(labels == best_lbl, 255, 0).astype(np.uint8)
                res.bbox = (x0 + int(cx), y0 + int(cy), int(cw), int(ch))
                res.found = True
                res.confidence = max(res.confidence, 0.65)
                res.method = "temporal-gradient-cluster"

    return res
