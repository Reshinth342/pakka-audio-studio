"""CLI interface for the Gemini Watermark Removal Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .agent import WatermarkRemovalAgent


def _parse_roi(roi_str: Optional[str]) -> Optional[tuple[int, int, int, int]]:
    if not roi_str:
        return None
    parts = [int(p.strip()) for p in roi_str.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be 'x,y,w,h'")
    return parts[0], parts[1], parts[2], parts[3]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="watermark-agent",
        description="Autonomous Agent to detect and remove Gemini watermarks from photos and videos.",
    )
    parser.add_argument("input", help="Input image, video, or directory path")
    parser.add_argument("-o", "--output", help="Output file or directory path")
    parser.add_argument(
        "--corner",
        default="auto",
        choices=["auto", "bottom-right", "bottom-left", "top-right", "top-left"],
        help="Corner to prioritize for watermark detection (default: auto)",
    )
    parser.add_argument(
        "--sensitivity",
        type=float,
        default=0.55,
        help="Detection sensitivity in [0.1, 0.95] (default: 0.55)",
    )
    parser.add_argument(
        "--roi",
        type=_parse_roi,
        default=None,
        help="Optional manual bounding box 'x,y,w,h' to override auto-detection",
    )
    parser.add_argument(
        "--video-strategy",
        default="roi_inpaint",
        choices=["roi_inpaint", "ffmpeg_removelogo"],
        help="Video removal backend (default: roi_inpaint)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force removal even if detection confidence is below threshold",
    )
    parser.add_argument(
        "--preview-mask",
        action="store_true",
        help="Save a mask overlay preview PNG next to the output",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Process directories recursively",
    )
    parser.add_argument(
        "--seo",
        action="store_true",
        help="Generate platform-native captions, hooks, SEO title/description, and hashtags",
    )
    parser.add_argument(
        "--topic",
        default="",
        help="Optional topic/niche hint for Caption & SEO generation",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report",
    )

    args = parser.parse_args(argv)
    in_path = Path(args.input)

    agent = WatermarkRemovalAgent(
        corner=args.corner,
        sensitivity=args.sensitivity,
        video_strategy=args.video_strategy,
        save_mask_preview=args.preview_mask,
    )

    if in_path.is_dir():
        out_dir = Path(args.output) if args.output else in_path.with_name(f"{in_path.name}_clean")
        reports = agent.process_batch(
            in_path, out_dir, recursive=args.recursive, force_remove=args.force
        )
        if args.json:
            print(json.dumps([r.to_dict() for r in reports], indent=2))
        else:
            print(f"Processed {len(reports)} file(s) -> {out_dir}")
            for r in reports:
                print(
                    f"  - {Path(r.input_path).name}: found={r.watermark_found} "
                    f"(conf={r.confidence}, strategy={r.removal_strategy})"
                )
        return 0

    report = agent.process(
        in_path,
        output_path=args.output,
        manual_roi=args.roi,
        force_remove=args.force,
        generate_captions=args.seo,
        topic_hint=args.topic,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        for step in report.steps:
            print(step)
        print(f"Saved cleaned output -> {report.output_path}")
        if report.caption_seo:
            seo = report.caption_seo
            print("\n--- Caption & SEO ---")
            print(f"Format:   {seo.get('format_detected', seo.get('language', 'video'))}")
            print(f"Hook:     {seo['hook']}")
            print(f"SEO Title:{seo['seo_title']}")
            print(f"Keywords: {', '.join(seo['seo_keywords'])}")
            print(f"Hashtags: {' '.join(seo['hashtags'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
