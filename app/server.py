"""FastAPI server for Pakka Audio Studio: QR code pairing, mobile upload/record, and timeline studio."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import re
import secrets
import shutil
import socket
import threading
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import qrcode
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.assets_gen import ensure_builtin_assets, list_available_assets
from app.dsp_engine import generate_ass_subtitles, mux_video_and_audio
from app.config import (
    HOST,
    GEMINI_API_KEY,
    GEMINI_SEO_MODEL,
    LANGUAGE_SKILLS,
    OUTPUTS_DIR,
    PORT,
    SCRIPT_PRESETS,
    STATIC_DIR,
    TRANSFERS_DIR,
    UPLOADS_DIR,
    VOICE_EFFECTS,
    WATERMARK_DIR,
)
from app.pipeline import (
    JOBS,
    cleanup_storage,
    create_job,
    delete_job,
    get_storage_summary,
    load_existing_jobs,
    process_job,
    rerender_job,
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_safe_id(val: str, label: str = "id") -> str:
    if not val or not _SAFE_ID_RE.match(val):
        raise HTTPException(status_code=400, detail=f"Invalid {label}")
    return val


def get_lan_ip() -> str:
    """Detect the PC's active LAN IPv4 address for mobile QR pairing."""
    if HOST == "127.0.0.1":
        return HOST
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        sock.close()


def get_mobile_url() -> str:
    return f"http://{get_lan_ip()}:{PORT}/?view=mobile"


def _verify_gemini_seo_model() -> None:
    """Verify configured GEMINI_SEO_MODEL exists via client.models.list() at startup."""
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
        return
    try:
        from google import genai

        client = genai.Client(api_key=GEMINI_API_KEY)
        names = {getattr(m, "name", "") for m in client.models.list()}
        target = GEMINI_SEO_MODEL if GEMINI_SEO_MODEL.startswith("models/") else f"models/{GEMINI_SEO_MODEL}"
        if target not in names and GEMINI_SEO_MODEL not in names:
            print(f"[WARN] GEMINI_SEO_MODEL '{GEMINI_SEO_MODEL}' not found in list_models().")
        else:
            print(f"[OK] Verified GEMINI_SEO_MODEL: {GEMINI_SEO_MODEL}")
    except Exception as exc:
        print(f"[WARN] Could not verify GEMINI_SEO_MODEL at startup: {exc}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        from watermark_agent.caption_seo import register_cuda_dll_dirs
        register_cuda_dll_dirs()
    except Exception:
        pass
    ensure_builtin_assets()
    load_existing_jobs()
    threading.Thread(target=_verify_gemini_seo_model, daemon=True).start()
    # Resume any jobs that were interrupted by a server restart
    for job in list(JOBS.values()):
        if job.status in ("queued", "decoding", "analyzing", "rendering"):
            threading.Thread(target=process_job, args=(job.job_id,), daemon=True).start()
    yield


app = FastAPI(title="Pakka Audio Studio", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

MOBILE_INBOX_JOB_ID: str | None = None
LATEST_TRANSFER: dict[str, Any] | None = None
WM_JOBS: dict[str, dict[str, Any]] = {}
BATCH_JOBS: dict[str, dict[str, Any]] = {}
VOICE_PROFILES_DIR = OUTPUTS_DIR / "_voice_profiles"
VOICE_CLONES_DIR = OUTPUTS_DIR / "_voice_clones"
STYLE_BANK_JOBS: dict[str, dict[str, Any]] = {}
_PIN_FAILURES: dict[str, list[float]] = {}


def ensure_signing_key(env_path: Path | None = None) -> str:
    """Return persistent random PAKKA_SIGNING_KEY (from env/.env), generating and persisting it if missing."""
    key = os.getenv("PAKKA_SIGNING_KEY", "").strip()
    if key:
        return key
    key = secrets.token_hex(32)
    os.environ["PAKKA_SIGNING_KEY"] = key
    target_env = env_path or (Path(__file__).resolve().parent.parent / ".env")
    try:
        existing = target_env.read_text(encoding="utf-8") if target_env.exists() else ""
        if "PAKKA_SIGNING_KEY=" not in existing:
            prefix = "\n" if existing and not existing.endswith("\n") else ""
            target_env.write_text(f"{existing}{prefix}PAKKA_SIGNING_KEY={key}\n", encoding="utf-8")
    except Exception:
        pass
    return key


def _signing_key_bytes() -> bytes:
    """Independent HMAC signing key bytes (never derived from PAKKA_PIN)."""
    return hashlib.sha256(ensure_signing_key().encode("utf-8")).digest()


def sign_api_url(path: str, ttl_s: int = 300) -> str:
    """Append a short-lived HMAC token (?exp=...&sig=...) when PAKKA_PIN is configured."""
    pin = os.getenv("PAKKA_PIN", "").strip()
    if not pin or not path:
        return path
    exp = int(time.time()) + ttl_s
    sig = hmac.new(_signing_key_bytes(), f"{path}:{exp}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    sep = "&" if "?" in path else "?"
    return f"{path}{sep}exp={exp}&sig={sig}"


def verify_signed_url(request: Request) -> bool:
    """Verify short-lived HMAC download token (?exp=...&sig=...) tied to request.url.path."""
    pin = os.getenv("PAKKA_PIN", "").strip()
    if not pin:
        return True
    exp_raw = request.query_params.get("exp", "").strip()
    sig_raw = request.query_params.get("sig", "").strip()
    if not exp_raw or not sig_raw:
        return False
    try:
        exp = int(exp_raw)
    except ValueError:
        return False
    if exp < int(time.time()):
        return False
    expected_sig = hmac.new(_signing_key_bytes(), f"{request.url.path}:{exp}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return hmac.compare_digest(sig_raw, expected_sig)


def _is_signed_media_path(path: str) -> bool:
    return (
        path == "/api/qr"
        or path.endswith(("/download", "/download/mp3", "/download/wav", "/download/raw", "/subtitles.ass", "/download-zip", "/qr", "/file/input", "/file/mask", "/file/clean"))
        or ("/api/batch/" in path and "/file/" in path)
        or path.startswith("/api/voice-clone/outputs/")
    )


@app.middleware("http")
async def _global_pin_middleware(request: Request, call_next):
    """Protect ALL /api/* routes when PAKKA_PIN (6+ chars) is set; allow signed media URLs & /health."""
    path = request.url.path
    if path == "/health" or not path.startswith("/api/"):
        return await call_next(request)

    expected = os.getenv("PAKKA_PIN", "").strip()
    if not expected:
        return await call_next(request)
    if len(expected) < 6:
        return JSONResponse({"detail": "Server PAKKA_PIN must be at least 6 characters."}, status_code=500)

    if request.method == "GET" and _is_signed_media_path(path) and verify_signed_url(request):
        return await call_next(request)

    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    recent = [ts for ts in _PIN_FAILURES.get(client_ip, []) if now - ts < 60.0]
    _PIN_FAILURES[client_ip] = recent
    if len(recent) >= 5:
        return JSONResponse({"detail": "Too many failed PIN attempts. Try again in 60s."}, status_code=429)

    provided = (request.headers.get("X-Pakka-Pin") or "").strip()
    if not hmac.compare_digest(provided, expected):
        recent.append(now)
        _PIN_FAILURES[client_ip] = recent
        return JSONResponse({"detail": "Invalid or missing X-Pakka-Pin header."}, status_code=401)

    _PIN_FAILURES.pop(client_ip, None)
    return await call_next(request)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "jobs_count": len(JOBS),
    }


@app.get("/api/jobs/{job_id}/metrics")
async def api_job_metrics(job_id: str) -> dict[str, Any]:
    _validate_safe_id(job_id, "job_id")
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job.job_id,
        "status": job.status,
        "original_metrics": job.original_metrics or {},
        "audio_metrics": job.audio_metrics or {},
    }


@app.delete("/api/jobs/{job_id}")
async def api_delete_job(job_id: str) -> dict[str, Any]:
    _validate_safe_id(job_id, "job_id")
    if not delete_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return {"deleted": True, "job_id": job_id}


@app.get("/api/storage/summary")
async def api_storage_summary() -> dict[str, Any]:
    return get_storage_summary()


@app.post("/api/maintenance/cleanup")
async def api_maintenance_cleanup(
    max_age_hours: float = 24.0,
    include_transfers: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    if max_age_hours < 0:
        raise HTTPException(status_code=400, detail="max_age_hours must be >= 0")
    return cleanup_storage(
        max_age_hours=max_age_hours,
        include_transfers=include_transfers,
        dry_run=dry_run,
    )


@app.get("/api/sign-url")
async def api_sign_url(path: str) -> dict[str, str]:
    """Refresh a short-lived signed download URL for the given /api/... path."""
    if not path.startswith("/api/") or not _is_signed_media_path(path):
        raise HTTPException(status_code=400, detail="Unsupported path for signing.")
    return {"url": sign_api_url(path)}


@app.get("/api/voice-clone/profiles")
async def api_voice_clone_list_profiles() -> dict[str, Any]:
    from app.voice_clone import list_voice_profiles

    return {"profiles": list_voice_profiles(VOICE_PROFILES_DIR)}


@app.post("/api/voice-clone/profiles")
async def api_voice_clone_create_profile(
    name: str = Form("My Voice"),
    file: UploadFile | None = File(None),
    audio_job_id: str = Form(""),
) -> dict[str, Any]:
    import tempfile
    from app.voice_clone import create_voice_profile

    if file is not None:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded voice sample is empty.")
        suffix = Path(file.filename or "sample.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            return create_voice_profile(tmp_path, name=name, profiles_dir=VOICE_PROFILES_DIR)
        finally:
            tmp_path.unlink(missing_ok=True)
    elif audio_job_id.strip():
        src = OUTPUTS_DIR / audio_job_id.strip() / "pakka.wav"
        if not src.exists():
            raise HTTPException(status_code=404, detail="Audio job pakka.wav not found.")
        return create_voice_profile(src, name=name, profiles_dir=VOICE_PROFILES_DIR)
    raise HTTPException(status_code=400, detail="Provide a voice sample file or audio_job_id.")


def _load_voice_profile(profile_id: str) -> dict[str, Any]:
    from app.voice_clone import load_voice_profile_or_bank

    try:
        return load_voice_profile_or_bank(profile_id, VOICE_PROFILES_DIR)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Voice profile not found.")


@app.post("/api/voice-clone/style-bank")
async def api_voice_clone_style_bank(
    profile_name: str = Form("My Style Bank"),
    job_ids: str = Form(""),
    enforce_speaker_match: bool = Form(True),
    files: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    import shutil
    import tempfile
    from app.voice_clone import ingest_voice_bank

    sources: list[str | Path] = [j.strip() for j in job_ids.split(",") if j.strip()]
    tmp_dir_obj = tempfile.TemporaryDirectory()
    for f in files:
        data = await f.read()
        if not data:
            continue
        p = Path(tmp_dir_obj.name) / (f.filename or f"sample_{uuid.uuid4().hex[:6]}.wav")
        p.write_bytes(data)
        sources.append(p)
    if not sources:
        tmp_dir_obj.cleanup()
        raise HTTPException(status_code=400, detail="Select at least one old recording or upload a file.")

    bank_job_id = f"sb_{uuid.uuid4().hex[:8]}"
    STYLE_BANK_JOBS[bank_job_id] = {
        "bank_job_id": bank_job_id,
        "status": "processing",
        "logs": [f"Starting Style Bank '{profile_name}' with {len(sources)} source(s)..."],
        "bank": None,
        "error": "",
    }

    def _worker() -> None:
        try:
            bank = ingest_voice_bank(
                profile_name=profile_name,
                job_ids_or_paths=sources,
                profiles_dir=VOICE_PROFILES_DIR,
                outputs_dir=OUTPUTS_DIR,
                progress_cb=lambda msg: STYLE_BANK_JOBS[bank_job_id]["logs"].append(msg),
                enforce_speaker_match=enforce_speaker_match,
            )
            STYLE_BANK_JOBS[bank_job_id]["logs"].append(
                f"[DONE] Style Bank '{bank['name']}' ready: {len(bank['clips'])} clip(s), median {bank['median_f0_hz']} Hz."
            )
            STYLE_BANK_JOBS[bank_job_id]["bank"] = bank
            STYLE_BANK_JOBS[bank_job_id]["status"] = "done"
        except Exception as exc:
            STYLE_BANK_JOBS[bank_job_id]["logs"].append(f"[ERROR] {exc}")
            STYLE_BANK_JOBS[bank_job_id]["error"] = str(exc)
            STYLE_BANK_JOBS[bank_job_id]["status"] = "error"
        finally:
            tmp_dir_obj.cleanup()

    threading.Thread(target=_worker, daemon=True).start()
    return STYLE_BANK_JOBS[bank_job_id]


@app.get("/api/voice-clone/style-bank/jobs/{bank_job_id}")
async def api_voice_clone_style_bank_status(bank_job_id: str) -> dict[str, Any]:
    job = STYLE_BANK_JOBS.get(bank_job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Style Bank job not found")
    return job


@app.get("/api/voice-clone/style-bank/status")
async def api_voice_clone_style_bank_latest_status(bank_job_id: str = "") -> dict[str, Any]:
    if bank_job_id.strip():
        job = STYLE_BANK_JOBS.get(bank_job_id.strip())
    elif STYLE_BANK_JOBS:
        job = list(STYLE_BANK_JOBS.values())[-1]
    else:
        return {"status": "idle", "logs": []}
    if not job:
        raise HTTPException(status_code=404, detail="Style Bank job not found")
    return job


@app.get("/api/voice-clone/openvoice-status")
async def api_voice_clone_openvoice_status() -> dict[str, Any]:
    from app.voice_clone import get_openvoice_status

    return get_openvoice_status()


@app.post("/api/voice-clone/verify-speaker")
async def api_voice_clone_verify_speaker(
    profile_id: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Verify locally whether an uploaded audio sample matches the selected voice profile."""
    import subprocess
    import tempfile
    from app.voice_clone import verify_speaker_match

    prof = _load_voice_profile(profile_id)
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio file")
    with tempfile.TemporaryDirectory() as td:
        raw_p = Path(td) / (file.filename or "verify.wav")
        raw_p.write_bytes(data)
        wav_p = Path(td) / "verify_16k.wav"
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_p), "-vn", "-ac", "1", "-ar", "16000", str(wav_p)],
            capture_output=True,
            text=True,
        )
        target = wav_p if (proc.returncode == 0 and wav_p.exists()) else raw_p
        return verify_speaker_match(target, prof)


@app.post("/api/voice-clone/preview")
def api_voice_clone_preview(
    profile_id: str = Form(...),
    language: str = Form("ta"),
    emotion: str = Form("calm_reflective"),
    backend: str = Form("auto"),
) -> dict[str, Any]:
    """Synthesize a quick 5s preview test using OpenVoice v2 if ready, else Draft Mode edge-tts."""
    from app.voice_clone import get_openvoice_status, synthesize_monologue_beats

    prof = _load_voice_profile(profile_id)
    ov = get_openvoice_status()
    chosen_backend = "openvoice_v2" if (backend == "openvoice_v2" or (backend == "auto" and ov["true_clone_ready"])) else "draft_edge_tts"
    sample_line = (
        "இது என் குரல் மாதிரி டெஸ்ட், எப்படி இருக்குன்னு கேளுங்க."
        if language == "ta"
        else "This is a five-second preview of my voice clone delivery."
    )
    clone_id = f"vcprev_{uuid.uuid4().hex[:8]}"
    out_dir = VOICE_CLONES_DIR / clone_id
    try:
        res = synthesize_monologue_beats(
            beats=[{"text": sample_line, "emotion": emotion, "rate": "+0%", "pause_after_ms": 200}],
            profile=prof,
            language=language,
            out_dir=out_dir,
            backend=chosen_backend,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "clone_id": clone_id,
        "backend_used": res["backend"],
        "voice_used": res["voice_used"],
        "download_mp3_url": sign_api_url(f"/api/voice-clone/outputs/{clone_id}/download/mp3"),
    }


@app.post("/api/voice-clone/plan-beats")
async def api_voice_clone_plan_beats(
    profile_id: str = Form(...),
    script: str = Form(...),
    language: str = Form("ta"),
) -> dict[str, Any]:
    from app.voice_clone import plan_monologue_delivery

    _load_voice_profile(profile_id)
    return plan_monologue_delivery(script, profile_name=profile_id, language=language, profiles_dir=VOICE_PROFILES_DIR)


@app.post("/api/voice-clone/render-monologue")
def api_voice_clone_render_monologue(
    profile_id: str = Form(...),
    beats_json: str = Form(...),
    language: str = Form("ta"),
    backend: str = Form("draft_edge_tts"),
    add_ambient: bool = Form(False),
    send_to_mobile: bool = Form(False),
) -> dict[str, Any]:
    global LATEST_TRANSFER
    import shutil
    from app.pipeline import JobRecord
    from app.voice_clone import synthesize_monologue_beats

    prof = _load_voice_profile(profile_id)
    try:
        beats = json.loads(beats_json)
        if not isinstance(beats, list) or not beats:
            raise ValueError("beats_json must be a non-empty JSON list.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid beats_json: {exc}") from exc

    clone_id = f"vc_{uuid.uuid4().hex[:8]}"
    out_dir = VOICE_CLONES_DIR / clone_id
    try:
        res = synthesize_monologue_beats(
            beats=beats,
            profile=prof,
            language=language,
            out_dir=out_dir,
            backend=backend,
            add_ambient=add_ambient,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Register as an Audio Studio job so "Send to Video Muxer" works directly
    mux_job_id = clone_id
    jdir = OUTPUTS_DIR / mux_job_id
    jdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(res["master_wav"], jdir / "pakka.wav")
    shutil.copy2(res["master_mp3"], jdir / "pakka.mp3")
    JOBS[mux_job_id] = JobRecord(
        job_id=mux_job_id,
        original_filename=f"monologue_{prof.get('name', 'voice')}.mp3",
        status="done",
        progress=100,
        stage_message="Monologue mastered (-14 LUFS)",
        language_skill=language,
        preferred_style="storytelling",
        plan={
            "detected_language": language,
            "segments": [{"index": i, "start": 0.0, "end": 3.0, "text": b.get("text", ""), "language": language} for i, b in enumerate(beats)],
        },
    )

    mp3_url = sign_api_url(f"/api/voice-clone/outputs/{clone_id}/download/mp3")
    wav_url = sign_api_url(f"/api/voice-clone/outputs/{clone_id}/download/wav")
    if send_to_mobile:
        LATEST_TRANSFER = {
            "transfer_id": clone_id,
            "filename": f"{clone_id}_monologue.mp3",
            "size_mb": round(Path(res["master_mp3"]).stat().st_size / (1024 * 1024), 2),
            "content_type": "audio/mpeg",
            "download_url": mp3_url,
            "qr_url": sign_api_url("/api/qr"),
            "mobile_url": get_mobile_url(),
        }
    return {
        "clone_id": clone_id,
        "audio_job_id": mux_job_id,
        "voice_used": res["voice_used"],
        "backend": res["backend"],
        "beat_count": res["beat_count"],
        "add_ambient": res["add_ambient"],
        "download_mp3_url": mp3_url,
        "download_wav_url": wav_url,
    }


@app.post("/api/voice-clone/mux-instagram")
def api_voice_clone_mux_instagram(
    audio_job_id: str = Form(...),
    wm_id: str = Form(""),
    language: str = Form("ta"),
    platform_preset: str = Form("instagram_reels"),
    auto_reframe: bool = Form(True),
    blur_bg: bool = Form(False),
    use_whisper_words: bool = Form(True),
) -> dict[str, Any]:
    """Mux monologue_master.wav onto cleaned/dark-minimalist 9:16 video + burn M4.3 word-highlight ASS captions."""
    global LATEST_TRANSFER
    import subprocess
    import tempfile
    import soundfile as sf
    from app.dsp_engine import export_for_platform, generate_word_highlight_ass

    jdir = OUTPUTS_DIR / audio_job_id.strip()
    audio_path = jdir / "pakka.wav"
    if not audio_path.exists():
        audio_path = VOICE_CLONES_DIR / audio_job_id.strip() / "monologue_master.wav"
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Monologue audio not found.")

    job = JOBS.get(audio_job_id.strip())
    fallback_segs = (job.plan or {}).get("segments", []) if job and job.plan else []

    # 1. Obtain word-level timestamps via faster-whisper if enabled, else fallback to beat segments
    segs: list[dict[str, Any]] = []
    word_ts_used = False
    if use_whisper_words and os.getenv("PAKKA_SKIP_WHISPER_IN_MUX", "").strip() != "1":
        try:
            from watermark_agent.caption_seo import _transcribe_with_whisper

            _, w_segs, _, _ = _transcribe_with_whisper(
                audio_path, forced_language=language, local_only=True, word_timestamps=True
            )
            if w_segs:
                segs = w_segs
                word_ts_used = any(bool(s.get("words")) for s in w_segs)
        except Exception:
            segs = []
    if not segs:
        segs = fallback_segs or [{"start": 0.0, "end": 5.0, "text": "..."}]

    ass_path = jdir / "monologue_captions.ass"
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    generate_word_highlight_ass(segs, language=language, out_ass=ass_path)

    # 2. Resolve source video (cleaned video if wm_id provided, else dark-minimalist 9:16 canvas)
    src_video: Path | None = None
    if wm_id.strip() and wm_id.strip() in WM_JOBS and WM_JOBS[wm_id.strip()].get("status") == "done":
        cand = WATERMARK_DIR / wm_id.strip() / WM_JOBS[wm_id.strip()]["clean_filename"]
        if cand.exists():
            src_video = cand

    transfer_id = f"ig_{uuid.uuid4().hex[:8]}"
    tdir = TRANSFERS_DIR / transfer_id
    tdir.mkdir(parents=True, exist_ok=True)
    out_mp4 = tdir / f"{audio_job_id.strip()}_instagram_ready.mp4"

    tmp_bg_obj = tempfile.TemporaryDirectory() if src_video is None else None
    try:
        if src_video is None:
            info = sf.info(str(audio_path))
            dur_s = max(1.0, float(info.duration))
            src_video = Path(tmp_bg_obj.name) / "dark_minimal_9_16.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", f"color=c=#0b0f19:s=1080x1920:r=30:d={dur_s:.2f}",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    str(src_video),
                ],
                capture_output=True,
                check=True,
            )

        probe = export_for_platform(
            src_video,
            audio_path,
            out_mp4,
            preset_key=platform_preset,
            ass_path=ass_path,
            auto_reframe=auto_reframe,
            blur_bg=blur_bg,
        )
    finally:
        if tmp_bg_obj is not None:
            tmp_bg_obj.cleanup()

    dl_url = sign_api_url(f"/api/transfer/{transfer_id}/download")
    qr_url = sign_api_url(f"/api/transfer/{transfer_id}/qr")
    result = {
        "transfer_id": transfer_id,
        "filename": out_mp4.name,
        "size_mb": probe["size_mb"],
        "duration_s": probe["duration_s"],
        "lufs": probe["lufs"],
        "width": probe["width"],
        "height": probe["height"],
        "word_timestamps_used": word_ts_used,
        "content_type": "video/mp4",
        "download_url": dl_url,
        "qr_url": qr_url,
        "mobile_url": f"http://{get_lan_ip()}:{PORT}/?view=mobile&transfer={transfer_id}",
    }
    LATEST_TRANSFER = result
    return result


@app.post("/api/voice-clone/generate-script")
async def api_voice_clone_generate_script(
    profile_id: str = Form(...),
    topic: str = Form(""),
    language: str = Form("auto"),
    emotion: str = Form("auto"),
    skip_ai: bool = Form(False),
    custom_script: str = Form(""),
) -> dict[str, Any]:
    from app.voice_clone import analyze_emotion_and_create_content

    prof = _load_voice_profile(profile_id)
    return analyze_emotion_and_create_content(
        prof, topic=topic, language=language, emotion_override=emotion, skip_ai=skip_ai, custom_script=custom_script
    )


@app.post("/api/voice-clone/synthesize")
def api_voice_clone_synthesize(
    profile_id: str = Form(...),
    script: str = Form(...),
    language: str = Form("ta"),
    emotion: str = Form("heartfelt"),
    send_to_mobile: bool = Form(False),
) -> dict[str, Any]:
    global LATEST_TRANSFER
    from app.voice_clone import synthesize_in_cloned_voice

    prof = _load_voice_profile(profile_id)
    clone_id = f"vc_{uuid.uuid4().hex[:8]}"
    out_dir = VOICE_CLONES_DIR / clone_id
    res = synthesize_in_cloned_voice(prof, script=script, language=language, emotion=emotion, out_dir=out_dir)

    mp3_url = sign_api_url(f"/api/voice-clone/outputs/{clone_id}/download/mp3")
    wav_url = sign_api_url(f"/api/voice-clone/outputs/{clone_id}/download/wav")
    if send_to_mobile:
        LATEST_TRANSFER = {
            "transfer_id": clone_id,
            "filename": f"{clone_id}.mp3",
            "size_mb": round(Path(res["cloned_mp3"]).stat().st_size / (1024 * 1024), 2),
            "content_type": "audio/mpeg",
            "download_url": mp3_url,
            "qr_url": sign_api_url("/api/qr"),
            "mobile_url": get_mobile_url(),
        }
    return {
        "clone_id": clone_id,
        "voice_used": res["voice_used"],
        "rate": res["rate"],
        "pitch": res["pitch"],
        "download_mp3_url": mp3_url,
        "download_wav_url": wav_url,
    }


@app.post("/api/voice-clone/mux-instagram")
def api_voice_clone_mux_instagram(
    audio_job_id: str = Form(...),
    wm_id: str = Form(""),
    language: str = Form("ta"),
    platform_preset: str = Form("instagram_reels"),
    auto_reframe: bool = Form(True),
    blur_bg: bool = Form(False),
    use_whisper_words: bool = Form(True),
) -> dict[str, Any]:
    """Mux monologue_master.wav onto cleaned/dark-minimalist 9:16 video + burn M4.3 word-highlight ASS captions."""
    global LATEST_TRANSFER
    import subprocess
    import tempfile
    import soundfile as sf
    from app.dsp_engine import export_for_platform, generate_word_highlight_ass

    jdir = OUTPUTS_DIR / audio_job_id.strip()
    audio_path = jdir / "pakka.wav"
    if not audio_path.exists():
        audio_path = VOICE_CLONES_DIR / audio_job_id.strip() / "monologue_master.wav"
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Monologue audio not found.")

    job = JOBS.get(audio_job_id.strip())
    fallback_segs = (job.plan or {}).get("segments", []) if job and job.plan else []

    # 1. Obtain word-level timestamps via faster-whisper if enabled, else fallback to beat segments
    segs: list[dict[str, Any]] = []
    word_ts_used = False
    if use_whisper_words and os.getenv("PAKKA_SKIP_WHISPER_IN_MUX", "").strip() != "1":
        try:
            from watermark_agent.caption_seo import _transcribe_with_whisper

            _, w_segs, _, _ = _transcribe_with_whisper(
                audio_path, forced_language=language, local_only=True, word_timestamps=True
            )
            if w_segs:
                segs = w_segs
                word_ts_used = any(bool(s.get("words")) for s in w_segs)
        except Exception:
            segs = []
    if not segs:
        segs = fallback_segs or [{"start": 0.0, "end": 5.0, "text": "..."}]

    ass_path = jdir / "monologue_captions.ass"
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    generate_word_highlight_ass(segs, language=language, out_ass=ass_path)

    # 2. Resolve source video (cleaned video if wm_id provided, else dark-minimalist 9:16 canvas)
    src_video: Path | None = None
    if wm_id.strip() and wm_id.strip() in WM_JOBS and WM_JOBS[wm_id.strip()].get("status") == "done":
        cand = WATERMARK_DIR / wm_id.strip() / WM_JOBS[wm_id.strip()]["clean_filename"]
        if cand.exists():
            src_video = cand

    transfer_id = f"ig_{uuid.uuid4().hex[:8]}"
    tdir = TRANSFERS_DIR / transfer_id
    tdir.mkdir(parents=True, exist_ok=True)
    out_mp4 = tdir / f"{audio_job_id.strip()}_instagram_ready.mp4"

    tmp_bg_obj = tempfile.TemporaryDirectory() if src_video is None else None
    try:
        if src_video is None:
            info = sf.info(str(audio_path))
            dur_s = max(1.0, float(info.duration))
            src_video = Path(tmp_bg_obj.name) / "dark_minimal_9_16.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", f"color=c=#0b0f19:s=1080x1920:r=30:d={dur_s:.2f}",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    str(src_video),
                ],
                capture_output=True,
                check=True,
            )

        probe = export_for_platform(
            src_video,
            audio_path,
            out_mp4,
            preset_key=platform_preset,
            ass_path=ass_path,
            auto_reframe=auto_reframe,
            blur_bg=blur_bg,
        )
    finally:
        if tmp_bg_obj is not None:
            tmp_bg_obj.cleanup()

    dl_url = sign_api_url(f"/api/transfer/{transfer_id}/download")
    qr_url = sign_api_url(f"/api/transfer/{transfer_id}/qr")
    result = {
        "transfer_id": transfer_id,
        "filename": out_mp4.name,
        "size_mb": probe["size_mb"],
        "duration_s": probe["duration_s"],
        "lufs": probe["lufs"],
        "width": probe["width"],
        "height": probe["height"],
        "word_timestamps_used": word_ts_used,
        "content_type": "video/mp4",
        "download_url": dl_url,
        "qr_url": qr_url,
        "mobile_url": f"http://{get_lan_ip()}:{PORT}/?view=mobile&transfer={transfer_id}",
    }
    LATEST_TRANSFER = result
    return result


@app.get("/api/voice-clone/outputs/{clone_id}/download/{fmt}")
async def api_voice_clone_download(clone_id: str, fmt: str) -> FileResponse:
    _validate_safe_id(clone_id, "clone_id")
    cdir = VOICE_CLONES_DIR / clone_id
    if fmt == "mp3":
        p = cdir / "monologue_master.mp3"
        if not p.exists():
            p = cdir / "cloned.mp3"
        media = "audio/mpeg"
    elif fmt == "wav":
        p = cdir / "monologue_master.wav"
        if not p.exists():
            p = cdir / "cloned.wav"
        media = "audio/wav"
    else:
        raise HTTPException(status_code=400, detail="Unsupported format")
    if not p.exists():
        raise HTTPException(status_code=404, detail="Cloned audio not found")
    return FileResponse(path=str(p), media_type=media, filename=f"{clone_id}.{fmt}")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/info")
async def api_info() -> dict[str, Any]:
    assets = list_available_assets()
    return {
        "mobile_url": get_mobile_url(),
        "qr_url": sign_api_url("/api/qr"),
        "gemini_configured": bool(GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here"),
        "language_skills": LANGUAGE_SKILLS,
        "script_presets": {k: v["label"] for k, v in SCRIPT_PRESETS.items()},
        "voice_effects": VOICE_EFFECTS,
        "bgm_tracks": assets["bgm"],
        "sfx_cues": ["none"] + assets["sfx"],
    }


@app.get("/api/qr")
async def api_qr() -> Response:
    url = get_mobile_url()
    qr = qrcode.QRCode(version=1, box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="#ffffff")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post("/api/transfer/upload")
async def api_transfer_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload any video/audio/file from PC to send to mobile."""
    global LATEST_TRANSFER
    transfer_id = uuid.uuid4().hex[:10]
    tdir = TRANSFERS_DIR / transfer_id
    tdir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "file.bin").name
    dest = tdir / safe_name

    size_bytes = 0
    with dest.open("wb") as out_f:
        while chunk := await file.read(1024 * 1024):
            out_f.write(chunk)
            size_bytes += len(chunk)

    LATEST_TRANSFER = {
        "transfer_id": transfer_id,
        "filename": safe_name,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "content_type": file.content_type or "application/octet-stream",
        "download_url": f"/api/transfer/{transfer_id}/download",
        "mobile_url": f"http://{get_lan_ip()}:{PORT}/?view=mobile&transfer={transfer_id}",
    }
    return LATEST_TRANSFER


@app.get("/api/transfer/latest")
async def api_transfer_latest() -> dict[str, Any]:
    return {"transfer": LATEST_TRANSFER}


@app.get("/api/transfer/{transfer_id}/download")
async def api_transfer_download(transfer_id: str) -> FileResponse:
    tdir = TRANSFERS_DIR / transfer_id
    if not tdir.exists():
        raise HTTPException(status_code=404, detail="Transfer not found")
    files = [p for p in tdir.iterdir() if p.is_file()]
    if not files:
        raise HTTPException(status_code=404, detail="File not found")
    fpath = files[0]
    return FileResponse(path=str(fpath), filename=fpath.name)


@app.get("/api/transfer/{transfer_id}/qr")
async def api_transfer_qr(transfer_id: str) -> Response:
    url = f"http://{get_lan_ip()}:{PORT}/?view=mobile&transfer={transfer_id}"
    qr = qrcode.QRCode(version=1, box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="#ffffff")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


# --- Watermark Remover Integration (watermark_agent) ---

def _parse_roi_str(roi: str | None) -> tuple[int, int, int, int] | None:
    if not roi or not roi.strip():
        return None
    parts = [int(p.strip()) for p in roi.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be x,y,w,h")
    return (parts[0], parts[1], parts[2], parts[3])


def _run_watermark_job(
    wm_id: str,
    in_path: Path,
    out_path: Path,
    corner: str,
    sensitivity: float,
    video_strategy: str,
    manual_roi: tuple[int, int, int, int] | None,
    force: bool,
    generate_captions: bool,
    topic_hint: str,
    song_language: str,
) -> None:
    from watermark_agent import WatermarkRemovalAgent

    WM_JOBS[wm_id]["status"] = "processing"
    WM_JOBS[wm_id]["progress"] = 10
    WM_JOBS[wm_id]["message"] = "Detecting watermark & analyzing media..."

    def _on_progress(current: int, total: int) -> None:
        if total > 0:
            pct = 15 + int((current / total) * 75)
            WM_JOBS[wm_id]["progress"] = max(15, min(90, pct))
            WM_JOBS[wm_id]["message"] = f"Cleaning frame {current}/{total}..."

    try:
        agent = WatermarkRemovalAgent(
            corner=corner,
            sensitivity=sensitivity,
            video_strategy=video_strategy,
            save_mask_preview=True,
        )
        api_key = GEMINI_API_KEY if (GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here") else None
        report = agent.process(
            in_path,
            output_path=out_path,
            manual_roi=manual_roi,
            force_remove=force,
            progress_cb=_on_progress,
            generate_captions=generate_captions,
            topic_hint=topic_hint,
            gemini_api_key=api_key,
            song_language=song_language,
        )
        rep_dict = report.to_dict()
        WM_JOBS[wm_id]["status"] = "done"
        WM_JOBS[wm_id]["progress"] = 100
        WM_JOBS[wm_id]["message"] = "Watermark removed & analysis ready!"
        WM_JOBS[wm_id]["report"] = rep_dict
        WM_JOBS[wm_id]["mask_url"] = f"/api/watermark/jobs/{wm_id}/file/mask" if report.mask_preview_path else None
        WM_JOBS[wm_id]["mask_filename"] = Path(report.mask_preview_path).name if report.mask_preview_path else None
        WM_JOBS[wm_id]["size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 2) if out_path.exists() else 0.0
    except Exception as exc:
        WM_JOBS[wm_id]["status"] = "error"
        WM_JOBS[wm_id]["message"] = f"Error: {exc}"


@app.post("/api/watermark/process")
async def api_watermark_process(
    file: UploadFile = File(...),
    corner: str = Form("auto"),
    sensitivity: float = Form(0.55),
    video_strategy: str = Form("roi_inpaint"),
    roi: str | None = Form(None),
    force: bool = Form(False),
    generate_captions: bool = Form(True),
    topic_hint: str = Form(""),
    song_language: str = Form("all"),
) -> dict[str, Any]:
    wm_id = uuid.uuid4().hex[:10]
    wdir = WATERMARK_DIR / wm_id
    wdir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "media.mp4").name
    in_path = wdir / f"in_{safe_name}"
    out_path = wdir / f"clean_{safe_name}"

    try:
        manual_roi = _parse_roi_str(roi)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with in_path.open("wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    WM_JOBS[wm_id] = {
        "wm_id": wm_id,
        "filename": safe_name,
        "input_filename": in_path.name,
        "clean_filename": out_path.name,
        "mask_filename": None,
        "status": "queued",
        "progress": 5,
        "message": "Queued for watermark removal...",
        "download_url": f"/api/watermark/jobs/{wm_id}/download",
        "input_url": f"/api/watermark/jobs/{wm_id}/file/input",
        "mask_url": None,
        "report": None,
        "size_mb": 0.0,
    }
    threading.Thread(
        target=_run_watermark_job,
        args=(
            wm_id,
            in_path,
            out_path,
            corner,
            sensitivity,
            video_strategy,
            manual_roi,
            force,
            generate_captions,
            topic_hint,
            song_language,
        ),
        daemon=True,
    ).start()
    return WM_JOBS[wm_id]


@app.get("/api/watermark/jobs/{wm_id}/file/{kind}")
async def api_watermark_file(wm_id: str, kind: str) -> FileResponse:
    job = WM_JOBS.get(wm_id)
    if not job:
        raise HTTPException(status_code=404, detail="Watermark job not found")
    wdir = WATERMARK_DIR / wm_id
    if kind == "input":
        path = wdir / job["input_filename"]
    elif kind == "mask" and job.get("mask_filename"):
        path = wdir / job["mask_filename"]
    elif kind == "clean":
        path = wdir / job["clean_filename"]
    else:
        raise HTTPException(status_code=404, detail="File not found")
    if not path.exists():
        raise HTTPException(status_code=404, detail="File missing")
    return FileResponse(path=str(path), filename=path.name)


@app.post("/api/watermark/jobs/{wm_id}/caption-seo")
async def api_watermark_caption_seo(
    wm_id: str,
    topic_hint: str = Form(""),
    song_language: str = Form("all"),
    language_override: str = Form(""),
    edited_transcript: str = Form(""),
    confirm_transcript: bool = Form(False),
    local_only: bool = Form(False),
    word_timestamps: bool = Form(False),
) -> dict[str, Any]:
    from watermark_agent.caption_seo import CaptionSeoGenerator

    job = WM_JOBS.get(wm_id)
    if not job:
        raise HTTPException(status_code=404, detail="Watermark job not found")
    wdir = WATERMARK_DIR / wm_id
    target = wdir / job["clean_filename"]
    if not target.exists():
        target = wdir / job["input_filename"]
    api_key = GEMINI_API_KEY if (GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here") else None
    res = CaptionSeoGenerator().generate(
        target,
        topic_hint=topic_hint,
        api_key=api_key,
        song_language=song_language,
        cache_dir=wdir,
        language_override=language_override,
        edited_transcript=edited_transcript,
        confirm_transcript=confirm_transcript,
        local_only=local_only,
        word_timestamps=word_timestamps,
    )
    res_dict = res.to_dict()
    if job.get("report"):
        job["report"]["caption_seo"] = res_dict
    return res_dict


@app.get("/api/watermark/jobs/{wm_id}")
async def api_watermark_status(wm_id: str) -> dict[str, Any]:
    job = WM_JOBS.get(wm_id)
    if not job:
        raise HTTPException(status_code=404, detail="Watermark job not found")
    out = dict(job)
    out["download_url"] = sign_api_url(f"/api/watermark/jobs/{wm_id}/download")
    out["input_url"] = sign_api_url(f"/api/watermark/jobs/{wm_id}/file/input")
    if out.get("mask_url"):
        out["mask_url"] = sign_api_url(f"/api/watermark/jobs/{wm_id}/file/mask")
    return out


@app.get("/api/watermark/jobs/{wm_id}/download")
async def api_watermark_download(wm_id: str) -> FileResponse:
    job = WM_JOBS.get(wm_id)
    if not job or job["status"] != "done":
        raise HTTPException(status_code=404, detail="Cleaned file not ready")
    out_path = WATERMARK_DIR / wm_id / job["clean_filename"]
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned file missing")
    return FileResponse(path=str(out_path), filename=job["clean_filename"])


@app.post("/api/watermark/jobs/{wm_id}/send-to-mobile")
async def api_watermark_send_to_mobile(wm_id: str) -> dict[str, Any]:
    """Push a cleaned photo/video straight to the mobile transfer inbox."""
    global LATEST_TRANSFER
    job = WM_JOBS.get(wm_id)
    if not job or job["status"] != "done":
        raise HTTPException(status_code=400, detail="Cleaned file not ready")
    out_path = WATERMARK_DIR / wm_id / job["clean_filename"]
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned file missing")

    # Copy/link into TRANSFERS_DIR so existing mobile receiver & QR work seamlessly
    transfer_id = f"wm_{wm_id}"
    tdir = TRANSFERS_DIR / transfer_id
    tdir.mkdir(parents=True, exist_ok=True)
    dest = tdir / job["clean_filename"]
    if not dest.exists():
        import shutil
        shutil.copy2(out_path, dest)

    LATEST_TRANSFER = {
        "transfer_id": transfer_id,
        "filename": job["clean_filename"],
        "size_mb": job["size_mb"],
        "content_type": "video/mp4" if out_path.suffix.lower() in (".mp4", ".mov", ".webm", ".m4v") else "image/png",
        "download_url": f"/api/transfer/{transfer_id}/download",
        "mobile_url": f"http://{get_lan_ip()}:{PORT}/?view=mobile&transfer={transfer_id}",
    }
    return LATEST_TRANSFER


# --- 1-Click Cleaned Video + Enhanced Audio Muxer ---

@app.get("/api/mux/sources")
async def api_mux_sources() -> dict[str, Any]:
    """List completed cleaned videos and enhanced audio jobs available for muxing."""
    wm_videos = [
        {
            "wm_id": j["wm_id"],
            "filename": j["clean_filename"],
            "size_mb": j["size_mb"],
        }
        for j in WM_JOBS.values()
        if j.get("status") == "done" and (j.get("report") or {}).get("media_type") == "video"
    ]
    audio_jobs = [
        {
            "job_id": j.job_id,
            "filename": j.original_filename,
            "duration_seconds": j.duration_seconds,
        }
        for j in sorted(JOBS.values(), key=lambda x: x.created_at, reverse=True)
        if j.status == "done"
    ]
    return {"wm_videos": wm_videos, "audio_jobs": audio_jobs}


@app.post("/api/mux/merge")
async def api_mux_merge(
    wm_id: str = Form(...),
    audio_job_id: str = Form(...),
    send_to_mobile: bool = Form(True),
    burn_captions: bool = Form(False),
    auto_reframe: bool = Form(False),
    blur_bg: bool = Form(False),
    platform_preset: str = Form("none"),
) -> dict[str, Any]:
    """Merge a watermark-cleaned video (-c:v copy) with Audio Studio's enhanced audio (AAC), optionally burning ASS captions."""
    global LATEST_TRANSFER
    wm_job = WM_JOBS.get(wm_id)
    if not wm_job or wm_job.get("status") != "done":
        raise HTTPException(status_code=404, detail="Cleaned video job not found or not finished.")

    video_path = WATERMARK_DIR / wm_id / wm_job["clean_filename"]
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned video file missing.")

    audio_dir = OUTPUTS_DIR / audio_job_id
    audio_path = audio_dir / "pakka.wav"
    if not audio_path.exists():
        audio_path = audio_dir / "pakka.mp3"
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Enhanced audio file not found.")

    ass_path: Path | None = None
    if burn_captions:
        audio_job = JOBS.get(audio_job_id)
        if audio_job and audio_job.plan:
            ass_path = audio_dir / "subtitles.ass"
            generate_ass_subtitles(
                audio_job.plan.get("segments", []),
                audio_job.plan.get("detected_language", "en"),
                ass_path,
            )

    mux_id = uuid.uuid4().hex[:8]
    transfer_id = f"mux_{mux_id}"
    tdir = TRANSFERS_DIR / transfer_id
    tdir.mkdir(parents=True, exist_ok=True)
    stem = Path(wm_job["clean_filename"]).stem
    out_mp4 = tdir / f"{stem}_pakka.mp4"

    try:
        if platform_preset and platform_preset != "none":
            from app.dsp_engine import export_for_platform

            probe_info = export_for_platform(
                video_path,
                audio_path,
                out_mp4,
                preset_key=platform_preset,
                ass_path=ass_path,
                auto_reframe=auto_reframe,
                blur_bg=blur_bg,
            )
        else:
            probe_info = None
            mux_video_and_audio(video_path, audio_path, out_mp4, ass_path=ass_path, auto_reframe=auto_reframe, blur_bg=blur_bg)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    size_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)
    result = {
        "transfer_id": transfer_id,
        "filename": out_mp4.name,
        "size_mb": size_mb,
        "content_type": "video/mp4",
        "download_url": sign_api_url(f"/api/transfer/{transfer_id}/download"),
        "qr_url": sign_api_url(f"/api/transfer/{transfer_id}/qr"),
        "mobile_url": f"http://{get_lan_ip()}:{PORT}/?view=mobile&transfer={transfer_id}",
    }
    if send_to_mobile:
        LATEST_TRANSFER = result
    return result


def _run_batch_job(batch_id: str) -> None:
    """Process batch items sequentially (audio-only or full video pipeline) so VRAM stays under 4 GB."""
    from app.dsp_engine import export_for_platform, generate_word_highlight_ass

    batch = BATCH_JOBS.get(batch_id)
    if not batch:
        return
    batch["status"] = "processing"
    mode = batch.get("pipeline_mode", "audio_only")
    preset = batch.get("platform_preset", "youtube_shorts")
    auto_reframe = bool(batch.get("auto_reframe", True))
    burn_captions = bool(batch.get("burn_captions", True))

    for item in batch["items"]:
        jid = item["job_id"]
        try:
            process_job(jid)
            job = JOBS.get(jid)
            if not job or job.status != "done":
                item["status"] = "error"
                item["error"] = getattr(job, "error", "Processing failed")
                continue

            if mode == "full_video":
                import app.pipeline as pipeline_mod

                jdir = pipeline_mod.OUTPUTS_DIR / jid
                src_vid = next(pipeline_mod.UPLOADS_DIR.glob(f"{jid}*"), None)
                if src_vid is None or not src_vid.exists():
                    raise FileNotFoundError(f"Uploaded source video not found for job {jid}")
                enh_wav = jdir / "pakka.wav"
                ass_path: Path | None = None
                if burn_captions and job.plan and job.plan.get("segments"):
                    ass_path = jdir / "subtitles.ass"
                    generate_word_highlight_ass(
                        job.plan["segments"],
                        language=job.plan.get("detected_language", "en"),
                        out_ass=ass_path,
                    )
                out_mp4 = jdir / f"{Path(item['filename']).stem}_{preset}.mp4"
                export_for_platform(
                    src_vid,
                    enh_wav,
                    out_mp4,
                    preset_key=preset,
                    ass_path=ass_path,
                    auto_reframe=auto_reframe,
                )
                item["export_path"] = str(out_mp4)
                item["download_video_url"] = f"/api/batch/{batch_id}/file/{jid}"

            item["status"] = "done"
            item["progress_pct"] = 100
        except Exception as exc:
            item["status"] = "error"
            item["error"] = str(exc)

    batch["status"] = "error" if any(it["status"] == "error" for it in batch["items"]) else "done"


@app.post("/api/batch/upload")
async def api_batch_upload(
    files: list[UploadFile] = File(...),
    language_skill: str = Form("auto"),
    preferred_style: str = Form("auto"),
    enable_ai_fx: bool = Form(False),
    loudnorm_preset: str = Form("reels_youtube"),
    pipeline_mode: str = Form("audio_only"),
    platform_preset: str = Form("youtube_shorts"),
    auto_reframe: bool = Form(True),
    burn_captions: bool = Form(True),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded for batch processing.")
    batch_id = f"batch_{uuid.uuid4().hex[:8]}"
    items: list[dict[str, Any]] = []
    for f in files:
        data = await f.read()
        if not data:
            continue
        job = create_job(
            upload_bytes=data,
            filename=f.filename or "clip.wav",
            language_skill=language_skill,
            preferred_style=preferred_style,
            enable_ai_fx=enable_ai_fx,
        )
        items.append(
            {
                "filename": f.filename or "clip.wav",
                "job_id": job.job_id,
                "status": "queued",
                "progress_pct": 0,
                "download_wav_url": sign_api_url(f"/api/jobs/{job.job_id}/download/wav"),
                "download_mp3_url": sign_api_url(f"/api/jobs/{job.job_id}/download/mp3"),
                "download_video_url": "",
                "export_path": "",
                "error": "",
            }
        )
    if not items:
        raise HTTPException(status_code=400, detail="All uploaded batch files were empty.")
    BATCH_JOBS[batch_id] = {
        "batch_id": batch_id,
        "status": "queued",
        "pipeline_mode": pipeline_mode,
        "platform_preset": platform_preset,
        "auto_reframe": auto_reframe,
        "burn_captions": burn_captions,
        "zip_url": sign_api_url(f"/api/batch/{batch_id}/download-zip"),
        "items": items,
    }
    threading.Thread(target=_run_batch_job, args=(batch_id,), daemon=True).start()
    return BATCH_JOBS[batch_id]


@app.get("/api/batch/{batch_id}/file/{job_id}")
async def api_batch_file(batch_id: str, job_id: str) -> FileResponse:
    _validate_safe_id(batch_id, "batch_id")
    _validate_safe_id(job_id, "job_id")
    batch = BATCH_JOBS.get(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch job not found")
    item = next((it for it in batch["items"] if it["job_id"] == job_id), None)
    if not item or not item.get("export_path") or not Path(item["export_path"]).exists():
        raise HTTPException(status_code=404, detail="Exported batch video not found")
    p = Path(item["export_path"])
    return FileResponse(path=str(p), media_type="video/mp4", filename=p.name)


@app.get("/api/batch/{batch_id}/download-zip")
async def api_batch_download_zip(batch_id: str) -> FileResponse:
    _validate_safe_id(batch_id, "batch_id")
    batch = BATCH_JOBS.get(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch job not found")
    zip_path = OUTPUTS_DIR / f"{batch_id}.zip"
    mode = batch.get("pipeline_mode", "audio_only")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in batch["items"]:
            if item["status"] != "done":
                continue
            if mode == "full_video" and item.get("export_path") and Path(item["export_path"]).exists():
                p = Path(item["export_path"])
                zf.write(p, arcname=p.name)
            else:
                mp3 = OUTPUTS_DIR / item["job_id"] / "pakka.mp3"
                if mp3.exists():
                    zf.write(mp3, arcname=f"{Path(item['filename']).stem}_pakka.mp3")
    return FileResponse(path=str(zip_path), media_type="application/zip", filename=f"{batch_id}.zip")


@app.get("/api/batch/{batch_id}")
async def api_batch_status(batch_id: str) -> dict[str, Any]:
    batch = BATCH_JOBS.get(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch job not found")
    for item in batch["items"]:
        job = JOBS.get(item["job_id"])
        if job and item["status"] not in ("done", "error"):
            item["status"] = job.status
            item["progress_pct"] = int(getattr(job, "progress", 0))
            if job.error:
                item["error"] = job.error
    out_batch = dict(batch)
    out_batch["zip_url"] = sign_api_url(f"/api/batch/{batch_id}/download-zip")
    out_items = []
    for it in batch["items"]:
        oit = dict(it)
        jid = oit["job_id"]
        oit["download_wav_url"] = sign_api_url(f"/api/jobs/{jid}/download/wav")
        oit["download_mp3_url"] = sign_api_url(f"/api/jobs/{jid}/download/mp3")
        if oit.get("download_video_url"):
            oit["download_video_url"] = sign_api_url(f"/api/batch/{batch_id}/file/{jid}")
        out_items.append(oit)
    out_batch["items"] = out_items
    return out_batch


@app.post("/api/upload")
async def api_upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    language_skill: str = Form("auto"),
    preferred_style: str = Form("auto"),
    enable_ai_fx: bool = Form(False),
) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    job = create_job(
        upload_bytes=data,
        filename=file.filename or "recording.webm",
        language_skill=language_skill,
        preferred_style=preferred_style,
        enable_ai_fx=enable_ai_fx,
    )
    background_tasks.add_task(process_job, job.job_id)
    return job.to_dict()


@app.get("/api/jobs")
async def api_jobs() -> list[dict[str, Any]]:
    ordered = sorted(JOBS.values(), key=lambda j: j.created_at, reverse=True)
    return [j.to_dict() for j in ordered[:25]]


@app.get("/api/jobs/{job_id}")
async def api_job_detail(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    d = job.to_dict()
    d["download_mp3_url"] = sign_api_url(f"/api/jobs/{job_id}/download/mp3")
    d["download_wav_url"] = sign_api_url(f"/api/jobs/{job_id}/download/wav")
    d["download_raw_url"] = sign_api_url(f"/api/jobs/{job_id}/download/raw")
    d["subtitles_url"] = sign_api_url(f"/api/jobs/{job_id}/subtitles.ass")
    d["qr_url"] = sign_api_url(f"/api/jobs/{job_id}/qr")
    return d


@app.post("/api/jobs/{job_id}/rerender")
async def api_rerender(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    try:
        job = rerender_job(job_id, payload)
        return job.to_dict()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/download/{fmt}")
async def api_download(job_id: str, fmt: str) -> FileResponse:
    _validate_safe_id(job_id, "job_id")
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    jdir = OUTPUTS_DIR / job_id
    file_map = {
        "mp3": (jdir / "pakka.mp3", "audio/mpeg", f"pakka_{job_id}.mp3"),
        "wav": (jdir / "pakka.wav", "audio/wav", f"pakka_{job_id}.wav"),
        "raw": (jdir / "raw.wav", "audio/wav", f"raw_{job_id}.wav"),
    }
    if fmt not in file_map:
        raise HTTPException(status_code=400, detail="Format must be mp3, wav, or raw")
    path, media_type, dl_name = file_map[fmt]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Rendered file not ready yet")
    return FileResponse(path=str(path), media_type=media_type, filename=dl_name)


def srt_time(seconds: float) -> str:
    minutes, ms = divmod(max(0, round(seconds * 1000)), 60000)
    hours, minutes = divmod(minutes, 60)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


@app.post("/api/jobs/{job_id}/captions/{language}")
def export_captions(job_id: str, language: str):
    from fastapi.responses import PlainTextResponse
    from app.analyzer import transcribe_audio
    _validate_safe_id(job_id, "job_id")
    if language not in {"ta", "en", "auto"}:
        raise HTTPException(400, "Choose Tamil, English or auto.")
    path = OUTPUTS_DIR / job_id / "pakka.wav"
    if job_id not in JOBS or not path.is_file():
        raise HTTPException(404, "Render the clip first.")
    try:
        _, rows = transcribe_audio(path, language_skill=language)
    except Exception as exc:
        raise HTTPException(503, "Check Whisper model availability and try again.") from exc
    cues = []
    for row in rows:
        text = " ".join(row["text"].split())
        if text and row["end"] > row["start"]:
            cues.append(f"{len(cues)+1}\n{srt_time(row['start'])} --> {srt_time(row['end'])}\n{text}\n")
    if not cues:
        raise HTTPException(422, "No speech detected.")
    return PlainTextResponse("\n".join(cues), media_type="application/x-subrip",
                             headers={"Content-Disposition": f'attachment; filename="{job_id}-{language}.srt"'})


@app.get("/api/jobs/{job_id}/subtitles.ass")
async def api_job_subtitles_ass(job_id: str) -> FileResponse:
    _validate_safe_id(job_id, "job_id")
    job = JOBS.get(job_id)
    if not job or not job.plan:
        raise HTTPException(status_code=404, detail="Job or plan not found")
    ass_path = OUTPUTS_DIR / job_id / "subtitles.ass"
    generate_ass_subtitles(
        job.plan.get("segments", []),
        job.plan.get("detected_language", "en"),
        ass_path,
    )
    return FileResponse(path=str(ass_path), media_type="text/plain; charset=utf-8", filename=f"{job_id}.ass")


@app.post("/api/jobs/{job_id}/send-to-mobile")
async def api_send_to_mobile(job_id: str) -> dict[str, Any]:
    global MOBILE_INBOX_JOB_ID
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "done":
        raise HTTPException(status_code=400, detail="Audio is not finished rendering yet.")
    MOBILE_INBOX_JOB_ID = job_id
    receive_url = f"http://{get_lan_ip()}:{PORT}/?view=receive&job={job_id}"
    return {"status": "sent", "job_id": job_id, "receive_url": receive_url}


@app.get("/api/mobile/latest")
async def api_mobile_latest() -> dict[str, Any]:
    if not MOBILE_INBOX_JOB_ID or MOBILE_INBOX_JOB_ID not in JOBS:
        return {"job": None}
    job = JOBS[MOBILE_INBOX_JOB_ID]
    if job.status != "done":
        return {"job": None}
    return {"job": job.to_dict()}


@app.get("/api/jobs/{job_id}/qr")
async def api_job_qr(job_id: str) -> Response:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    url = f"http://{get_lan_ip()}:{PORT}/?view=receive&job={job_id}"
    qr = qrcode.QRCode(version=1, box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="#ffffff")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post("/api/transfer/upload")
async def api_transfer_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload any video/audio/file from PC to send to mobile."""
    global LATEST_TRANSFER
    transfer_id = uuid.uuid4().hex[:10]
    tdir = TRANSFERS_DIR / transfer_id
    tdir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "file.bin").name
    dest = tdir / safe_name

    size_bytes = 0
    with dest.open("wb") as out_f:
        while chunk := await file.read(1024 * 1024):
            out_f.write(chunk)
            size_bytes += len(chunk)

    LATEST_TRANSFER = {
        "transfer_id": transfer_id,
        "filename": safe_name,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "content_type": file.content_type or "application/octet-stream",
        "download_url": f"/api/transfer/{transfer_id}/download",
        "mobile_url": f"http://{get_lan_ip()}:{PORT}/?view=mobile&transfer={transfer_id}",
    }
    return LATEST_TRANSFER


@app.get("/api/transfer/latest")
async def api_transfer_latest() -> dict[str, Any]:
    return {"transfer": LATEST_TRANSFER}


@app.get("/api/transfer/{transfer_id}/download")
async def api_transfer_download(transfer_id: str) -> FileResponse:
    tdir = TRANSFERS_DIR / transfer_id
    if not tdir.exists():
        raise HTTPException(status_code=404, detail="Transfer not found")
    files = [p for p in tdir.iterdir() if p.is_file()]
    if not files:
        raise HTTPException(status_code=404, detail="File not found")
    fpath = files[0]
    return FileResponse(path=str(fpath), filename=fpath.name)


@app.get("/api/transfer/{transfer_id}/qr")
async def api_transfer_qr(transfer_id: str) -> Response:
    url = f"http://{get_lan_ip()}:{PORT}/?view=mobile&transfer={transfer_id}"
    qr = qrcode.QRCode(version=1, box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="#ffffff")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


# --- Watermark Remover Integration (watermark_agent) ---

def _parse_roi_str(roi: str | None) -> tuple[int, int, int, int] | None:
    if not roi or not roi.strip():
        return None
    parts = [int(p.strip()) for p in roi.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be x,y,w,h")
    return (parts[0], parts[1], parts[2], parts[3])


def _run_watermark_job(
    wm_id: str,
    in_path: Path,
    out_path: Path,
    corner: str,
    sensitivity: float,
    video_strategy: str,
    manual_roi: tuple[int, int, int, int] | None,
    force: bool,
    generate_captions: bool,
    topic_hint: str,
    song_language: str,
) -> None:
    from watermark_agent import WatermarkRemovalAgent

    WM_JOBS[wm_id]["status"] = "processing"
    WM_JOBS[wm_id]["progress"] = 10
    WM_JOBS[wm_id]["message"] = "Detecting watermark & analyzing media..."

    def _on_progress(current: int, total: int) -> None:
        if total > 0:
            pct = 15 + int((current / total) * 75)
            WM_JOBS[wm_id]["progress"] = max(15, min(90, pct))
            WM_JOBS[wm_id]["message"] = f"Cleaning frame {current}/{total}..."

    try:
        agent = WatermarkRemovalAgent(
            corner=corner,
            sensitivity=sensitivity,
            video_strategy=video_strategy,
            save_mask_preview=True,
        )
        api_key = GEMINI_API_KEY if (GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here") else None
        report = agent.process(
            in_path,
            output_path=out_path,
            manual_roi=manual_roi,
            force_remove=force,
            progress_cb=_on_progress,
            generate_captions=generate_captions,
            topic_hint=topic_hint,
            gemini_api_key=api_key,
            song_language=song_language,
        )
        rep_dict = report.to_dict()
        WM_JOBS[wm_id]["status"] = "done"
        WM_JOBS[wm_id]["progress"] = 100
        WM_JOBS[wm_id]["message"] = "Watermark removed & analysis ready!"
        WM_JOBS[wm_id]["report"] = rep_dict
        WM_JOBS[wm_id]["mask_url"] = f"/api/watermark/jobs/{wm_id}/file/mask" if report.mask_preview_path else None
        WM_JOBS[wm_id]["mask_filename"] = Path(report.mask_preview_path).name if report.mask_preview_path else None
        WM_JOBS[wm_id]["size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 2) if out_path.exists() else 0.0
    except Exception as exc:
        WM_JOBS[wm_id]["status"] = "error"
        WM_JOBS[wm_id]["message"] = f"Error: {exc}"


@app.post("/api/watermark/process")
async def api_watermark_process(
    file: UploadFile = File(...),
    corner: str = Form("auto"),
    sensitivity: float = Form(0.55),
    video_strategy: str = Form("roi_inpaint"),
    roi: str | None = Form(None),
    force: bool = Form(False),
    generate_captions: bool = Form(True),
    topic_hint: str = Form(""),
    song_language: str = Form("all"),
) -> dict[str, Any]:
    wm_id = uuid.uuid4().hex[:10]
    wdir = WATERMARK_DIR / wm_id
    wdir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "media.mp4").name
    in_path = wdir / f"in_{safe_name}"
    out_path = wdir / f"clean_{safe_name}"

    try:
        manual_roi = _parse_roi_str(roi)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with in_path.open("wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    WM_JOBS[wm_id] = {
        "wm_id": wm_id,
        "filename": safe_name,
        "input_filename": in_path.name,
        "clean_filename": out_path.name,
        "mask_filename": None,
        "status": "queued",
        "progress": 5,
        "message": "Queued for watermark removal...",
        "download_url": f"/api/watermark/jobs/{wm_id}/download",
        "input_url": f"/api/watermark/jobs/{wm_id}/file/input",
        "mask_url": None,
        "report": None,
        "size_mb": 0.0,
    }
    threading.Thread(
        target=_run_watermark_job,
        args=(
            wm_id,
            in_path,
            out_path,
            corner,
            sensitivity,
            video_strategy,
            manual_roi,
            force,
            generate_captions,
            topic_hint,
            song_language,
        ),
        daemon=True,
    ).start()
    return WM_JOBS[wm_id]


@app.get("/api/watermark/jobs/{wm_id}/file/{kind}")
async def api_watermark_file(wm_id: str, kind: str) -> FileResponse:
    job = WM_JOBS.get(wm_id)
    if not job:
        raise HTTPException(status_code=404, detail="Watermark job not found")
    wdir = WATERMARK_DIR / wm_id
    if kind == "input":
        path = wdir / job["input_filename"]
    elif kind == "mask" and job.get("mask_filename"):
        path = wdir / job["mask_filename"]
    elif kind == "clean":
        path = wdir / job["clean_filename"]
    else:
        raise HTTPException(status_code=404, detail="File not found")
    if not path.exists():
        raise HTTPException(status_code=404, detail="File missing")
    return FileResponse(path=str(path), filename=path.name)


@app.post("/api/watermark/jobs/{wm_id}/caption-seo")
async def api_watermark_caption_seo(
    wm_id: str,
    topic_hint: str = Form(""),
    song_language: str = Form("all"),
    language_override: str = Form(""),
    edited_transcript: str = Form(""),
    confirm_transcript: bool = Form(False),
    local_only: bool = Form(False),
    word_timestamps: bool = Form(False),
) -> dict[str, Any]:
    from watermark_agent.caption_seo import CaptionSeoGenerator

    job = WM_JOBS.get(wm_id)
    if not job:
        raise HTTPException(status_code=404, detail="Watermark job not found")
    wdir = WATERMARK_DIR / wm_id
    target = wdir / job["clean_filename"]
    if not target.exists():
        target = wdir / job["input_filename"]
    api_key = GEMINI_API_KEY if (GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here") else None
    res = CaptionSeoGenerator().generate(
        target,
        topic_hint=topic_hint,
        api_key=api_key,
        song_language=song_language,
        cache_dir=wdir,
        language_override=language_override,
        edited_transcript=edited_transcript,
        confirm_transcript=confirm_transcript,
        local_only=local_only,
        word_timestamps=word_timestamps,
    )
    res_dict = res.to_dict()
    if job.get("report"):
        job["report"]["caption_seo"] = res_dict
    return res_dict


@app.get("/api/watermark/jobs/{wm_id}")
async def api_watermark_status(wm_id: str) -> dict[str, Any]:
    job = WM_JOBS.get(wm_id)
    if not job:
        raise HTTPException(status_code=404, detail="Watermark job not found")
    out = dict(job)
    out["download_url"] = sign_api_url(f"/api/watermark/jobs/{wm_id}/download")
    out["input_url"] = sign_api_url(f"/api/watermark/jobs/{wm_id}/file/input")
    if out.get("mask_url"):
        out["mask_url"] = sign_api_url(f"/api/watermark/jobs/{wm_id}/file/mask")
    return out


@app.get("/api/watermark/jobs/{wm_id}/download")
async def api_watermark_download(wm_id: str) -> FileResponse:
    job = WM_JOBS.get(wm_id)
    if not job or job["status"] != "done":
        raise HTTPException(status_code=404, detail="Cleaned file not ready")
    out_path = WATERMARK_DIR / wm_id / job["clean_filename"]
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned file missing")
    return FileResponse(path=str(out_path), filename=job["clean_filename"])


@app.post("/api/watermark/jobs/{wm_id}/send-to-mobile")
async def api_watermark_send_to_mobile(wm_id: str) -> dict[str, Any]:
    """Push a cleaned photo/video straight to the mobile transfer inbox."""
    global LATEST_TRANSFER
    job = WM_JOBS.get(wm_id)
    if not job or job["status"] != "done":
        raise HTTPException(status_code=400, detail="Cleaned file not ready")
    out_path = WATERMARK_DIR / wm_id / job["clean_filename"]
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned file missing")

    # Copy/link into TRANSFERS_DIR so existing mobile receiver & QR work seamlessly
    transfer_id = f"wm_{wm_id}"
    tdir = TRANSFERS_DIR / transfer_id
    tdir.mkdir(parents=True, exist_ok=True)
    dest = tdir / job["clean_filename"]
    if not dest.exists():
        import shutil
        shutil.copy2(out_path, dest)

    LATEST_TRANSFER = {
        "transfer_id": transfer_id,
        "filename": job["clean_filename"],
        "size_mb": job["size_mb"],
        "content_type": "video/mp4" if out_path.suffix.lower() in (".mp4", ".mov", ".webm", ".m4v") else "image/png",
        "download_url": f"/api/transfer/{transfer_id}/download",
        "mobile_url": f"http://{get_lan_ip()}:{PORT}/?view=mobile&transfer={transfer_id}",
    }
    return LATEST_TRANSFER


# --- 1-Click Cleaned Video + Enhanced Audio Muxer ---

@app.get("/api/mux/sources")
async def api_mux_sources() -> dict[str, Any]:
    """List completed cleaned videos and enhanced audio jobs available for muxing."""
    wm_videos = [
        {
            "wm_id": j["wm_id"],
            "filename": j["clean_filename"],
            "size_mb": j["size_mb"],
        }
        for j in WM_JOBS.values()
        if j.get("status") == "done" and (j.get("report") or {}).get("media_type") == "video"
    ]
    audio_jobs = [
        {
            "job_id": j.job_id,
            "filename": j.original_filename,
            "duration_seconds": j.duration_seconds,
        }
        for j in sorted(JOBS.values(), key=lambda x: x.created_at, reverse=True)
        if j.status == "done"
    ]
    return {"wm_videos": wm_videos, "audio_jobs": audio_jobs}


@app.post("/api/mux/merge")
async def api_mux_merge(
    wm_id: str = Form(...),
    audio_job_id: str = Form(...),
    send_to_mobile: bool = Form(True),
    burn_captions: bool = Form(False),
    auto_reframe: bool = Form(False),
    blur_bg: bool = Form(False),
    platform_preset: str = Form("none"),
) -> dict[str, Any]:
    """Merge a watermark-cleaned video (-c:v copy) with Audio Studio's enhanced audio (AAC), optionally burning ASS captions."""
    global LATEST_TRANSFER
    wm_job = WM_JOBS.get(wm_id)
    if not wm_job or wm_job.get("status") != "done":
        raise HTTPException(status_code=404, detail="Cleaned video job not found or not finished.")

    video_path = WATERMARK_DIR / wm_id / wm_job["clean_filename"]
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned video file missing.")

    audio_dir = OUTPUTS_DIR / audio_job_id
    audio_path = audio_dir / "pakka.wav"
    if not audio_path.exists():
        audio_path = audio_dir / "pakka.mp3"
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Enhanced audio file not found.")

    ass_path: Path | None = None
    if burn_captions:
        audio_job = JOBS.get(audio_job_id)
        if audio_job and audio_job.plan:
            ass_path = audio_dir / "subtitles.ass"
            generate_ass_subtitles(
                audio_job.plan.get("segments", []),
                audio_job.plan.get("detected_language", "en"),
                ass_path,
            )

    mux_id = uuid.uuid4().hex[:8]
    transfer_id = f"mux_{mux_id}"
    tdir = TRANSFERS_DIR / transfer_id
    tdir.mkdir(parents=True, exist_ok=True)
    stem = Path(wm_job["clean_filename"]).stem
    out_mp4 = tdir / f"{stem}_pakka.mp4"

    try:
        if platform_preset and platform_preset != "none":
            from app.dsp_engine import export_for_platform

            probe_info = export_for_platform(
                video_path,
                audio_path,
                out_mp4,
                preset_key=platform_preset,
                ass_path=ass_path,
                auto_reframe=auto_reframe,
                blur_bg=blur_bg,
            )
        else:
            probe_info = None
            mux_video_and_audio(video_path, audio_path, out_mp4, ass_path=ass_path, auto_reframe=auto_reframe, blur_bg=blur_bg)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    size_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)
    result = {
        "transfer_id": transfer_id,
        "filename": out_mp4.name,
        "size_mb": size_mb,
        "content_type": "video/mp4",
        "download_url": sign_api_url(f"/api/transfer/{transfer_id}/download"),
        "qr_url": sign_api_url(f"/api/transfer/{transfer_id}/qr"),
        "mobile_url": f"http://{get_lan_ip()}:{PORT}/?view=mobile&transfer={transfer_id}",
    }
    if send_to_mobile:
        LATEST_TRANSFER = result
    return result
