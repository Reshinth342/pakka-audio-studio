"""Job orchestration pipeline: ingest -> analyze -> render -> re-render."""

from __future__ import annotations

import json
import logging
import shutil
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from app.analyzer import AudioPlan, SegmentPlan, analyze_and_plan
from app.assets_gen import ensure_builtin_assets, list_available_assets
from app.config import OUTPUTS_DIR, TRANSFERS_DIR, UPLOADS_DIR
from app.dsp_engine import compute_audio_quality_metrics, convert_to_wav, render_pakka_mix

logger = logging.getLogger(__name__)


@dataclass
class JobRecord:
    job_id: str
    original_filename: str
    status: str = "queued"
    progress: int = 5
    stage_message: str = "Queued for processing"
    language_skill: str = "auto"
    preferred_style: str = "auto"
    enable_ai_fx: bool = False
    created_at: float = field(default_factory=time.time)
    duration_seconds: float = 0.0
    error: str = ""
    plan: dict[str, Any] | None = None
    original_metrics: dict[str, Any] | None = None
    audio_metrics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


JOBS: dict[str, JobRecord] = {}


def _job_dir(job_id: str) -> Path:
    d = OUTPUTS_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_job_meta(job: JobRecord) -> None:
    meta_path = _job_dir(job.job_id) / "job.json"
    meta_path.write_text(json.dumps(job.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_existing_jobs() -> None:
    """Reload previous jobs from outputs/ on server restart."""
    valid_fields = set(JobRecord.__dataclass_fields__.keys())
    for meta in OUTPUTS_DIR.glob("*/job.json"):
        try:
            raw = json.loads(meta.read_text(encoding="utf-8"))
            data = {k: v for k, v in raw.items() if k in valid_fields}
            job = JobRecord(**data)
            JOBS[job.job_id] = job
        except Exception:
            continue


def create_job(
    upload_bytes: bytes,
    filename: str,
    language_skill: str = "auto",
    preferred_style: str = "auto",
    enable_ai_fx: bool = False,
) -> JobRecord:
    job_id = uuid.uuid4().hex[:10]
    ext = Path(filename).suffix.lower() or ".webm"
    raw_upload = UPLOADS_DIR / f"{job_id}{ext}"
    raw_upload.write_bytes(upload_bytes)

    job = JobRecord(
        job_id=job_id,
        original_filename=filename,
        language_skill=language_skill,
        preferred_style=preferred_style,
        enable_ai_fx=enable_ai_fx,
    )
    JOBS[job_id] = job
    _save_job_meta(job)
    return job


def process_job(job_id: str) -> None:
    """Run full pipeline for a newly uploaded job."""
    job = JOBS[job_id]
    jdir = _job_dir(job_id)

    try:
        ensure_builtin_assets()
        assets = list_available_assets()

        # Locate uploaded raw file
        raw_files = list(UPLOADS_DIR.glob(f"{job_id}.*"))
        if not raw_files:
            raise FileNotFoundError(f"Upload file not found for job {job_id}")
        raw_upload = raw_files[0]

        job.status = "decoding"
        job.progress = 15
        job.stage_message = "Decoding mobile audio to 44.1kHz studio WAV..."
        _save_job_meta(job)

        raw_wav = jdir / "raw.wav"
        convert_to_wav(raw_upload, raw_wav)
        job.original_metrics = compute_audio_quality_metrics(raw_wav)

        job.status = "analyzing"
        job.progress = 30
        job.stage_message = "Listening & detecting language, script, and emotion..."
        _save_job_meta(job)

        def _on_stage(pct: int, msg: str) -> None:
            job.progress = pct
            job.stage_message = msg
            _save_job_meta(job)

        plan = analyze_and_plan(
            wav_path=raw_wav,
            available_bgm=assets["bgm"],
            available_sfx=assets["sfx"],
            language_skill=job.language_skill,
            preferred_style=job.preferred_style,
            on_stage=_on_stage,
            enable_ai_fx=job.enable_ai_fx,
        )
        plan.mix_settings["add_bgm"] = job.enable_ai_fx
        plan.mix_settings["add_ai_effects"] = job.enable_ai_fx
        if job.enable_ai_fx and plan.mix_settings.get("bgm_percent", 0) == 0:
            plan.mix_settings["bgm_percent"] = 50
        job.plan = plan.to_dict()

        job.status = "rendering"
        job.progress = 80
        job.stage_message = "Enhancing voice, adding per-segment FX, SFX & ducked BGM..."
        _save_job_meta(job)

        out_wav = jdir / "pakka.wav"
        out_mp3 = jdir / "pakka.mp3"
        stats = render_pakka_mix(raw_wav=raw_wav, plan=plan, out_wav=out_wav, out_mp3=out_mp3)

        job.duration_seconds = stats["duration_seconds"]
        job.audio_metrics = compute_audio_quality_metrics(out_mp3 if out_mp3.exists() else out_wav)
        job.status = "done"
        job.progress = 100
        job.stage_message = "Pakka audio ready!"
        _save_job_meta(job)

    except Exception as exc:
        logger.exception("Job %s failed", job_id)
        job.status = "error"
        job.error = str(exc)
        job.stage_message = f"Error: {exc}"
        _save_job_meta(job)


def rerender_job(job_id: str, updated_plan_dict: dict[str, Any]) -> JobRecord:
    """Re-render an existing job with user-tweaked BGM, style, or per-segment effects/SFX."""
    job = JOBS[job_id]
    jdir = _job_dir(job_id)
    raw_wav = jdir / "raw.wav"
    if not raw_wav.exists():
        raise FileNotFoundError("Original decoded raw.wav not found for re-render.")

    segments = [SegmentPlan(**s) for s in updated_plan_dict.get("segments", [])]
    default_mix = {
        "voice_enhance": True,
        "noise_reduction": "strong",
        "voice_clarity": "crisp",
        "voice_grace": "dry",
        "smooth_time_s": 0.30,
        "add_bgm": False,
        "bgm_percent": 0,
        "bgm_ducking": "strong",
        "add_ai_effects": False,
    }
    mix_settings = {**default_mix, **(updated_plan_dict.get("mix_settings") or {})}
    plan = AudioPlan(
        detected_language=updated_plan_dict.get("detected_language", "en"),
        script_style=updated_plan_dict.get("script_style", "storytelling"),
        bgm_track=updated_plan_dict.get("bgm_track", "warm_story"),
        bgm_volume_db=float(updated_plan_dict.get("bgm_volume_db", -18.0)),
        summary=updated_plan_dict.get("summary", ""),
        planner_backend=updated_plan_dict.get("planner_backend", "manual-edit"),
        segments=segments,
        mix_settings=mix_settings,
    )

    job.status = "rendering"
    job.stage_message = "Re-rendering with your custom effect cues..."
    job.plan = plan.to_dict()
    _save_job_meta(job)

    out_wav = jdir / "pakka.wav"
    out_mp3 = jdir / "pakka.mp3"
    stats = render_pakka_mix(raw_wav=raw_wav, plan=plan, out_wav=out_wav, out_mp3=out_mp3)

    job.duration_seconds = stats["duration_seconds"]
    job.audio_metrics = compute_audio_quality_metrics(out_mp3 if out_mp3.exists() else out_wav)
    job.status = "done"
    job.stage_message = "Re-rendered pakka audio ready!"
    _save_job_meta(job)
    return job


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def delete_job(job_id: str) -> bool:
    """Delete a job from memory, outputs/, and uploads/."""
    existed = job_id in JOBS or (OUTPUTS_DIR / job_id).exists()
    JOBS.pop(job_id, None)
    jdir = OUTPUTS_DIR / job_id
    if jdir.exists():
        shutil.rmtree(jdir, ignore_errors=True)
    for up in UPLOADS_DIR.glob(f"{job_id}.*"):
        up.unlink(missing_ok=True)
    return existed


def get_storage_summary() -> dict[str, Any]:
    """Return disk usage breakdown in MB across uploads, outputs, transfers, and voice profiles."""
    buckets = {
        "uploads_mb": round(_dir_size_bytes(UPLOADS_DIR) / (1024 * 1024), 2),
        "outputs_mb": round(_dir_size_bytes(OUTPUTS_DIR) / (1024 * 1024), 2),
        "transfers_mb": round(_dir_size_bytes(TRANSFERS_DIR) / (1024 * 1024), 2),
        "voice_profiles_mb": round(_dir_size_bytes(OUTPUTS_DIR / "_voice_profiles") / (1024 * 1024), 2),
    }
    buckets["total_mb"] = round(buckets["uploads_mb"] + buckets["outputs_mb"] + buckets["transfers_mb"], 2)
    return buckets


def cleanup_storage(max_age_hours: float = 24.0, include_transfers: bool = True, dry_run: bool = False) -> dict[str, Any]:
    """Remove expired transfer folders and orphaned batch zips older than max_age_hours."""
    cutoff = time.time() - max(0.0, float(max_age_hours)) * 3600.0
    removed: list[str] = []
    freed_bytes = 0

    if include_transfers and TRANSFERS_DIR.exists():
        for entry in TRANSFERS_DIR.iterdir():
            if entry.stat().st_mtime <= cutoff:
                sz = _dir_size_bytes(entry)
                freed_bytes += sz
                removed.append(str(entry.name))
                if not dry_run:
                    if entry.is_dir():
                        shutil.rmtree(entry, ignore_errors=True)
                    else:
                        entry.unlink(missing_ok=True)

    if OUTPUTS_DIR.exists():
        for zf in OUTPUTS_DIR.glob("batch_*.zip"):
            if zf.stat().st_mtime <= cutoff:
                sz = zf.stat().st_size
                freed_bytes += sz
                removed.append(zf.name)
                if not dry_run:
                    zf.unlink(missing_ok=True)

    return {
        "dry_run": dry_run,
        "removed_count": len(removed),
        "freed_mb": round(freed_bytes / (1024 * 1024), 3),
        "removed": removed,
    }
