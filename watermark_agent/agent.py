"""Autonomous Watermark Removal Agent for Gemini photos and videos."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .caption_seo import CaptionSeoGenerator, CaptionSeoResult
from .detector import (
    DetectionResult,
    create_manual_mask,
    detect_on_image,
    detect_on_video,
)
from .inpainter import compute_removal_quality, remove_from_image, remove_from_video

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


class MediaType(str, Enum):
    IMAGE = "image"
    VIDEO = "video"


@dataclass
class AgentReport:
    """Structured execution report from the WatermarkRemovalAgent."""

    input_path: str
    output_path: Optional[str]
    media_type: MediaType
    watermark_found: bool
    confidence: float
    bbox: tuple[int, int, int, int]
    corner: str
    detection_method: str
    removal_strategy: str
    quality_metrics: dict[str, float] = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)
    mask_preview_path: Optional[str] = None
    caption_seo: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "input_path": self.input_path,
            "output_path": self.output_path,
            "media_type": self.media_type.value,
            "watermark_found": self.watermark_found,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
            "corner": self.corner,
            "detection_method": self.detection_method,
            "removal_strategy": self.removal_strategy,
            "quality_metrics": self.quality_metrics,
            "steps": self.steps,
            "mask_preview_path": self.mask_preview_path,
            "caption_seo": self.caption_seo,
        }


def classify_media(path: str | Path) -> MediaType:
    """Classify a file path as IMAGE or VIDEO based on extension."""
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return MediaType.IMAGE
    if ext in VIDEO_EXTENSIONS:
        return MediaType.VIDEO
    raise ValueError(f"Unsupported media extension '{ext}' for {path}")


class WatermarkRemovalAgent:
    """Autonomous agent that inspects media, detects Gemini watermarks, removes them, and verifies output."""

    def __init__(
        self,
        corner: str = "auto",
        sensitivity: float = 0.55,
        inpaint_radius: int = 4,
        video_strategy: str = "roi_inpaint",
        image_strategy: str = "auto",
        save_mask_preview: bool = False,
    ) -> None:
        self.corner = corner
        self.sensitivity = sensitivity
        self.inpaint_radius = inpaint_radius
        self.video_strategy = video_strategy
        self.image_strategy = image_strategy
        self.save_mask_preview = save_mask_preview

    def _save_mask_overlay(
        self, frame_bgr: np.ndarray, detection: DetectionResult, preview_path: Path
    ) -> str:
        overlay = frame_bgr.copy()
        red = np.zeros_like(overlay)
        red[:, :, 2] = 255
        mask_bool = detection.mask > 0
        overlay[mask_bool] = cv2.addWeighted(overlay, 0.45, red, 0.55, 0)[mask_bool]
        x, y, w, h = detection.bbox
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 180), 2)
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_path), overlay)
        return str(preview_path)

    def process(
        self,
        input_path: str | Path,
        output_path: Optional[str | Path] = None,
        manual_roi: Optional[tuple[int, int, int, int]] = None,
        force_remove: bool = False,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        generate_captions: bool = False,
        topic_hint: str = "",
        gemini_api_key: Optional[str] = None,
        song_language: str = "all",
    ) -> AgentReport:
        """Run the full autonomous detect -> plan -> remove -> verify loop on a photo or video."""
        in_path = Path(input_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input file not found: {in_path}")

        media_type = classify_media(in_path)
        if output_path is None:
            out_path = in_path.with_name(f"{in_path.stem}_clean{in_path.suffix}")
        else:
            out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        steps: list[str] = [f"1. Inspect: Classified '{in_path.name}' as {media_type.value}."]

        if media_type == MediaType.IMAGE:
            report = self._process_image(in_path, out_path, manual_roi, force_remove, steps)
        else:
            report = self._process_video(in_path, out_path, manual_roi, force_remove, steps, progress_cb)

        if generate_captions:
            seo_gen = CaptionSeoGenerator()
            seo_res = seo_gen.generate(
                report.output_path or in_path,
                topic_hint=topic_hint,
                api_key=gemini_api_key,
                song_language=song_language,
            )
            report.caption_seo = seo_res.to_dict()
            report.steps.append(
                f"6. Caption & SEO: Generated {getattr(seo_res, 'format_detected', seo_res.language)} metadata via '{seo_res.engine}'."
            )

        return report

    def _process_image(
        self,
        in_path: Path,
        out_path: Path,
        manual_roi: Optional[tuple[int, int, int, int]],
        force_remove: bool,
        steps: list[str],
    ) -> AgentReport:
        img = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to decode image: {in_path}")
        h, w = img.shape[:2]
        steps.append(f"2. Analyze: Loaded image ({w}x{h}).")

        if manual_roi is not None:
            detection = create_manual_mask(w, h, manual_roi)
            steps.append(f"3. Detect: Applied manual ROI {detection.bbox}.")
        else:
            detection = detect_on_image(img, corner=self.corner, sensitivity=self.sensitivity)
            steps.append(
                f"3. Detect: found={detection.found}, confidence={detection.confidence}, "
                f"corner={detection.corner}, bbox={detection.bbox}, "
                f"semi_transparent={detection.is_semi_transparent}."
            )

        preview_path = None
        if self.save_mask_preview and (detection.found or force_remove):
            preview_path = self._save_mask_overlay(
                img, detection, out_path.with_name(f"{out_path.stem}_mask_preview.png")
            )

        if not detection.found and not force_remove:
            cv2.imwrite(str(out_path), img)
            steps.append("4. Action: No watermark detected with sufficient confidence; copied original.")
            return AgentReport(
                input_path=str(in_path),
                output_path=str(out_path),
                media_type=MediaType.IMAGE,
                watermark_found=False,
                confidence=detection.confidence,
                bbox=detection.bbox,
                corner=detection.corner,
                detection_method=detection.method,
                removal_strategy="skipped",
                quality_metrics={},
                steps=steps,
                mask_preview_path=preview_path,
            )

        cleaned, used_strategy = remove_from_image(
            img, detection, strategy=self.image_strategy, inpaint_radius=self.inpaint_radius
        )
        steps.append(f"4. Remove: Executed strategy '{used_strategy}'.")

        cv2.imwrite(str(out_path), cleaned)
        metrics = compute_removal_quality(img, cleaned, detection.mask)
        steps.append(
            f"5. Verify: Edge energy reduced by {metrics.get('edge_reduction_pct', 0.0)}% "
            f"({metrics.get('before_edge_energy')} -> {metrics.get('after_edge_energy')})."
        )

        return AgentReport(
            input_path=str(in_path),
            output_path=str(out_path),
            media_type=MediaType.IMAGE,
            watermark_found=detection.found,
            confidence=detection.confidence,
            bbox=detection.bbox,
            corner=detection.corner,
            detection_method=detection.method,
            removal_strategy=used_strategy,
            quality_metrics=metrics,
            steps=steps,
            mask_preview_path=preview_path,
        )

    def _process_video(
        self,
        in_path: Path,
        out_path: Path,
        manual_roi: Optional[tuple[int, int, int, int]],
        force_remove: bool,
        steps: list[str],
        progress_cb: Optional[Callable[[int, int], None]],
    ) -> AgentReport:
        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {in_path}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        ok, first_frame = cap.read()
        cap.release()
        steps.append(f"2. Analyze: Loaded video ({w}x{h}, {fps:.1f} fps, {frames} frames).")

        if manual_roi is not None:
            detection = create_manual_mask(w, h, manual_roi)
            steps.append(f"3. Detect: Applied manual ROI {detection.bbox}.")
        else:
            detection = detect_on_video(in_path, corner=self.corner, sensitivity=self.sensitivity)
            steps.append(
                f"3. Detect: found={detection.found}, confidence={detection.confidence}, "
                f"corner={detection.corner}, bbox={detection.bbox}, method={detection.method}."
            )

        preview_path = None
        if self.save_mask_preview and ok and first_frame is not None and (detection.found or force_remove):
            preview_path = self._save_mask_overlay(
                first_frame, detection, out_path.with_name(f"{out_path.stem}_mask_preview.png")
            )

        if not detection.found and not force_remove:
            import shutil

            shutil.copy2(in_path, out_path)
            steps.append("4. Action: No static watermark detected; copied original video.")
            return AgentReport(
                input_path=str(in_path),
                output_path=str(out_path),
                media_type=MediaType.VIDEO,
                watermark_found=False,
                confidence=detection.confidence,
                bbox=detection.bbox,
                corner=detection.corner,
                detection_method=detection.method,
                removal_strategy="skipped",
                quality_metrics={},
                steps=steps,
                mask_preview_path=preview_path,
            )

        used_strategy = remove_from_video(
            in_path,
            out_path,
            detection,
            strategy=self.video_strategy,
            inpaint_radius=self.inpaint_radius,
            progress_cb=progress_cb,
        )
        steps.append(f"4. Remove: Executed video strategy '{used_strategy}'.")

        metrics: dict[str, float] = {}
        if ok and first_frame is not None:
            cap2 = cv2.VideoCapture(str(out_path))
            ok2, cleaned_first = cap2.read()
            cap2.release()
            if ok2 and cleaned_first is not None:
                metrics = compute_removal_quality(first_frame, cleaned_first, detection.mask)
                steps.append(
                    f"5. Verify: First-frame mask edge energy reduced by "
                    f"{metrics.get('edge_reduction_pct', 0.0)}%."
                )

        return AgentReport(
            input_path=str(in_path),
            output_path=str(out_path),
            media_type=MediaType.VIDEO,
            watermark_found=detection.found,
            confidence=detection.confidence,
            bbox=detection.bbox,
            corner=detection.corner,
            detection_method=detection.method,
            removal_strategy=used_strategy,
            quality_metrics=metrics,
            steps=steps,
            mask_preview_path=preview_path,
        )

    def process_batch(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        recursive: bool = False,
        force_remove: bool = False,
    ) -> list[AgentReport]:
        """Process all supported photos and videos in a directory."""
        in_dir = Path(input_dir)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        pattern = "**/*" if recursive else "*"
        supported = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
        files = sorted(p for p in in_dir.glob(pattern) if p.is_file() and p.suffix.lower() in supported)

        reports: list[AgentReport] = []
        for f in files:
            rel = f.relative_to(in_dir)
            dest = out_dir / rel
            reports.append(self.process(f, dest, force_remove=force_remove))
        return reports
