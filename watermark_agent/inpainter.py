"""Multi-strategy watermark removal engine for photos and videos."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .detector import DetectionResult


def _inpaint_crop(crop_bgr: np.ndarray, crop_mask: np.ndarray, radius: int = 4) -> np.ndarray:
    """Hybrid Telea + Navier-Stokes inpainting with subtle texture matching."""
    if not np.any(crop_mask > 0):
        return crop_bgr.copy()

    telea = cv2.inpaint(crop_bgr, crop_mask, radius, cv2.INPAINT_TELEA)
    ns = cv2.inpaint(crop_bgr, crop_mask, radius, cv2.INPAINT_NS)
    blended = cv2.addWeighted(telea, 0.55, ns, 0.45, 0.0)

    # Match subtle local film grain / noise from the unmasked border so the patch isn't flat
    border_mask = (
        cv2.dilate(crop_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        - crop_mask
    ) > 0
    if np.sum(border_mask) > 25:
        border_pixels = crop_bgr[border_mask].astype(np.float32)
        blurred_border = cv2.GaussianBlur(crop_bgr, (5, 5), 1.0)[border_mask].astype(np.float32)
        noise_std = float(np.std(border_pixels - blurred_border))
        if 0.8 < noise_std < 18.0:
            rng = np.random.default_rng(42)
            noise = rng.normal(0.0, noise_std * 0.45, size=blended.shape).astype(np.float32)
            mask_f = (crop_mask > 0)[..., None].astype(np.float32)
            blended = np.clip(blended.astype(np.float32) + noise * mask_f, 0, 255).astype(np.uint8)

    # Soften the mask boundary slightly for seamless blending
    soft = cv2.GaussianBlur((crop_mask > 0).astype(np.float32), (3, 3), 0.7)[..., None]
    out = np.clip(blended.astype(np.float32) * soft + crop_bgr.astype(np.float32) * (1.0 - soft), 0, 255)
    return out.astype(np.uint8)


def _alpha_unblend_crop(
    crop_bgr: np.ndarray, crop_mask: np.ndarray, crop_alpha: np.ndarray
) -> np.ndarray:
    """Recover background under a semi-transparent white watermark, refining high-alpha cores."""
    out = crop_bgr.astype(np.float32).copy()
    alpha = np.clip(crop_alpha, 0.0, 0.88)[..., None]
    active = (crop_mask > 0)[..., None]

    # Reverse alpha compositing for white overlay: I_obs = alpha * 255 + (1 - alpha) * I_bg
    recovered = (out - alpha * 255.0) / np.maximum(1.0 - alpha, 0.12)
    recovered = np.clip(recovered, 0.0, 255.0)
    out = np.where(active, recovered, out).astype(np.uint8)

    # For very opaque core pixels (alpha > 0.62), run light inpainting to remove residual artifacts
    core_mask = ((crop_alpha > 0.62) & (crop_mask > 0)).astype(np.uint8) * 255
    if np.any(core_mask > 0):
        out = _inpaint_crop(out, core_mask, radius=3)

    # Soft feather along mask boundary
    feather = cv2.GaussianBlur((crop_mask > 0).astype(np.float32), (5, 5), 1.0)[..., None]
    final = np.clip(out.astype(np.float32) * feather + crop_bgr.astype(np.float32) * (1.0 - feather), 0, 255)
    return final.astype(np.uint8)


def remove_from_image(
    image_bgr: np.ndarray,
    detection: DetectionResult,
    strategy: str = "auto",
    inpaint_radius: int = 4,
) -> tuple[np.ndarray, str]:
    """Remove detected watermark from a BGR image. Returns (cleaned_bgr, used_strategy)."""
    h, w = image_bgr.shape[:2]
    if not np.any(detection.mask > 0):
        return image_bgr.copy(), "noop"

    bx, by, bw, bh = detection.bbox
    pad = max(24, int(max(bw, bh) * 0.8))
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(w, bx + bw + pad)
    y1 = min(h, by + bh + pad)

    crop_bgr = image_bgr[y0:y1, x0:x1]
    crop_mask = detection.mask[y0:y1, x0:x1]

    use_alpha = (
        strategy == "alpha_unblend"
        or (strategy == "auto" and detection.is_semi_transparent and detection.alpha_estimate is not None)
    )

    eff_radius = max(inpaint_radius, min(14, max(bw, bh) // 5))
    if use_alpha and detection.alpha_estimate is not None:
        crop_alpha = detection.alpha_estimate[y0:y1, x0:x1]
        cleaned_crop = _alpha_unblend_crop(crop_bgr, crop_mask, crop_alpha)
        used = "alpha_unblend+core_inpaint"
    else:
        cleaned_crop = _inpaint_crop(crop_bgr, crop_mask, radius=eff_radius)
        used = "hybrid_telea_ns_inpaint"

    result = image_bgr.copy()
    result[y0:y1, x0:x1] = cleaned_crop
    return result, used


def compute_removal_quality(
    before_bgr: np.ndarray, after_bgr: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    """Measure edge-energy reduction inside the watermark mask as a verification signal."""
    if not np.any(mask > 0):
        return {"edge_reduction_pct": 0.0, "boundary_smoothness": 1.0}

    def _edge_energy(img: np.ndarray) -> float:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        return float(np.mean(mag[mask > 0]))

    before_e = _edge_energy(before_bgr)
    after_e = _edge_energy(after_bgr)
    reduction = ((before_e - after_e) / max(before_e, 1e-5)) * 100.0
    return {
        "before_edge_energy": round(before_e, 2),
        "after_edge_energy": round(after_e, 2),
        "edge_reduction_pct": round(reduction, 1),
    }


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def remove_from_video(
    video_path: str | Path,
    output_path: str | Path,
    detection: DetectionResult,
    strategy: str = "roi_inpaint",
    inpaint_radius: int = 4,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Remove watermark from video while preserving original audio via FFmpeg."""
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if strategy == "ffmpeg_removelogo" and _has_ffmpeg():
        with tempfile.TemporaryDirectory() as tmpdir:
            mask_path = Path(tmpdir) / "mask.png"
            cv2.imwrite(str(mask_path), detection.mask)
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vf",
                f"removelogo={mask_path}",
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                str(output_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and output_path.exists():
                return "ffmpeg_removelogo"
            # Fallback to roi_inpaint if removelogo fails on a codec/format

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    bx, by, bw, bh = detection.bbox
    pad = max(24, int(max(bw, bh) * 0.8))
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(w, bx + bw + pad)
    y1 = min(h, by + bh + pad)
    crop_mask = detection.mask[y0:y1, x0:x1]
    eff_radius = max(inpaint_radius, min(14, max(bw, bh) // 5))

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_video_path = Path(tmpdir) / "silent_cleaned.mp4" if _has_ffmpeg() else output_path
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_video_path), fourcc, fps, (w, h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not initialize VideoWriter for {raw_video_path}")

        prev_crop: Optional[np.ndarray] = None
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                crop = frame[y0:y1, x0:x1]
                cleaned_crop = _inpaint_crop(crop, crop_mask, radius=eff_radius)

                # Light temporal EMA inside the mask only to eliminate frame-to-frame shimmer
                if prev_crop is not None:
                    mask_bool = crop_mask > 0
                    blended = cv2.addWeighted(cleaned_crop, 0.72, prev_crop, 0.28, 0.0)
                    cleaned_crop = np.where(mask_bool[..., None], blended, cleaned_crop)
                prev_crop = cleaned_crop.copy()

                frame[y0:y1, x0:x1] = cleaned_crop
                writer.write(frame)
                frame_idx += 1
                if progress_cb and frame_idx % 10 == 0:
                    progress_cb(frame_idx, total_frames)
        finally:
            cap.release()
            writer.release()

        if _has_ffmpeg() and raw_video_path != output_path:
            # Re-encode with H.264 + copy original audio stream from source video
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_video_path),
                "-i",
                str(video_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a?",
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-shortest",
                str(output_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                # Fallback: copy raw_video_path if H.264/audio mux fails
                shutil.copy2(raw_video_path, output_path)
                return "roi_temporal_inpaint(mp4v)"
            return "roi_temporal_inpaint+ffmpeg_mux"

    return "roi_temporal_inpaint"
