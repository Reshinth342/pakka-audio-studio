"""FastAPI web server and UI for the Gemini Watermark Removal Agent."""

from __future__ import annotations

import io
import shutil
import socket
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import qrcode
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from .agent import WatermarkRemovalAgent, classify_media
from .caption_seo import CaptionSeoGenerator

STATIC_DIR = Path(__file__).parent / "static"
JOBS_DIR = Path(tempfile.gettempdir()) / "watermark_agent_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Gemini Watermark Removal Agent", version="1.1.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory job tracker for live UI progress updates
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Gemini Watermark Removal Agent</h1>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


def _get_lan_ip() -> str:
    """Best-effort detection of this machine's LAN IPv4 address for phone access."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/qr")
def generate_qr(url: str = Query(..., min_length=1)) -> Response:
    """Generate a PNG QR code for the given URL."""
    img = qrcode.make(url, box_size=8, border=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


def _parse_roi_str(roi: Optional[str]) -> Optional[tuple[int, int, int, int]]:
    if not roi or not roi.strip():
        return None
    try:
        parts = [int(p.strip()) for p in roi.split(",")]
        if len(parts) != 4:
            raise ValueError
        return (parts[0], parts[1], parts[2], parts[3])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="ROI must be 'x,y,w,h'") from exc


def _run_job(
    job_id: str,
    in_path: Path,
    out_path: Path,
    corner: str,
    sensitivity: float,
    video_strategy: str,
    manual_roi: Optional[tuple[int, int, int, int]],
    force: bool,
    generate_captions: bool,
    topic_hint: str,
    gemini_api_key: Optional[str],
    song_language: str,
) -> None:
    started = time.time()

    def _on_progress(done: int, total: int) -> None:
        pct = int((done / total) * 100) if total > 0 else 0
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["progress_done"] = done
                JOBS[job_id]["progress_total"] = total
                JOBS[job_id]["progress_pct"] = min(99, pct)
                JOBS[job_id]["stage"] = f"Removing watermark (frame {done}/{total or '?'})"
                JOBS[job_id]["elapsed_sec"] = round(time.time() - started, 1)

    try:
        with JOBS_LOCK:
            JOBS[job_id]["stage"] = "Detecting Gemini watermark..."
            JOBS[job_id]["progress_pct"] = 10

        agent = WatermarkRemovalAgent(
            corner=corner,
            sensitivity=sensitivity,
            video_strategy=video_strategy,
            save_mask_preview=True,
        )
        report = agent.process(
            in_path,
            output_path=out_path,
            manual_roi=manual_roi,
            force_remove=force,
            progress_cb=_on_progress,
            generate_captions=generate_captions,
            topic_hint=topic_hint,
            gemini_api_key=gemini_api_key,
            song_language=song_language,
        )
        data = report.to_dict()
        data["job_id"] = job_id
        data["input_url"] = f"/api/files/{job_id}/{in_path.name}"
        data["download_url"] = f"/api/files/{job_id}/{out_path.name}"
        data["mobile_path"] = f"/mobile/{job_id}/{out_path.name}"
        data["mask_preview_url"] = (
            f"/api/files/{job_id}/{Path(report.mask_preview_path).name}"
            if report.mask_preview_path
            else None
        )

        with JOBS_LOCK:
            JOBS[job_id].update(
                {
                    "status": "done",
                    "stage": "Completed",
                    "progress_pct": 100,
                    "elapsed_sec": round(time.time() - started, 1),
                    "result": data,
                }
            )
    except Exception as exc:  # pragma: no cover - surfaced to UI
        with JOBS_LOCK:
            JOBS[job_id].update(
                {
                    "status": "error",
                    "stage": "Failed",
                    "error": str(exc),
                    "elapsed_sec": round(time.time() - started, 1),
                }
            )


@app.post("/api/jobs")
async def start_job(
    file: UploadFile = File(...),
    corner: str = Form("auto"),
    sensitivity: float = Form(0.55),
    video_strategy: str = Form("roi_inpaint"),
    roi: Optional[str] = Form(None),
    force: bool = Form(False),
    generate_captions: bool = Form(True),
    topic_hint: str = Form(""),
    gemini_api_key: Optional[str] = Form(None),
    song_language: str = Form("all"),
) -> dict[str, Any]:
    """Start an asynchronous watermark removal job and return its job_id for polling."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(file.filename).name
    in_path = job_dir / f"input_{safe_name}"
    with in_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        media_type = classify_media(in_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    manual_roi = _parse_roi_str(roi)
    out_path = job_dir / f"clean_{safe_name}"

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "stage": "Queued...",
            "media_type": media_type.value,
            "progress_done": 0,
            "progress_total": 0,
            "progress_pct": 5,
            "elapsed_sec": 0.0,
            "result": None,
            "error": None,
        }

    thread = threading.Thread(
        target=_run_job,
        args=(
            job_id,
            in_path,
            out_path,
            corner,
            float(sensitivity),
            video_strategy,
            manual_roi,
            force,
            generate_captions,
            topic_hint,
            gemini_api_key,
            song_language,
        ),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id, "status": "running", "media_type": media_type.value}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(job)


@app.post("/api/caption-seo")
def regenerate_caption_seo(
    job_id: str = Form(...),
    topic_hint: str = Form(""),
    gemini_api_key: Optional[str] = Form(None),
    song_language: str = Form("all"),
) -> dict[str, Any]:
    """Generate or regenerate captions & SEO metadata for an existing job."""
    safe_job = Path(job_id).name
    job_dir = JOBS_DIR / safe_job
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")

    candidates = [p for p in job_dir.iterdir() if p.name.startswith("clean_") and "_mask_preview" not in p.name]
    if not candidates:
        candidates = [p for p in job_dir.iterdir() if p.name.startswith("input_")]
    if not candidates:
        raise HTTPException(status_code=404, detail="No media file found for job")

    res = CaptionSeoGenerator().generate(
        candidates[0],
        topic_hint=topic_hint,
        api_key=gemini_api_key,
        song_language=song_language,
    )
    return res.to_dict()


@app.post("/api/remove")
async def remove_watermark(
    file: UploadFile = File(...),
    corner: str = Form("auto"),
    sensitivity: float = Form(0.55),
    video_strategy: str = Form("roi_inpaint"),
    roi: Optional[str] = Form(None),
    force: bool = Form(False),
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(file.filename).name
    in_path = job_dir / f"input_{safe_name}"
    with in_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        classify_media(in_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    manual_roi = _parse_roi_str(roi)
    out_path = job_dir / f"clean_{safe_name}"
    agent = WatermarkRemovalAgent(
        corner=corner,
        sensitivity=float(sensitivity),
        video_strategy=video_strategy,
        save_mask_preview=True,
    )
    report = agent.process(
        in_path,
        output_path=out_path,
        manual_roi=manual_roi,
        force_remove=force,
    )

    data = report.to_dict()
    data["job_id"] = job_id
    data["download_url"] = f"/api/files/{job_id}/{out_path.name}"
    if report.mask_preview_path:
        preview_name = Path(report.mask_preview_path).name
        data["mask_preview_url"] = f"/api/files/{job_id}/{preview_name}"
    else:
        data["mask_preview_url"] = None
    return data


@app.get("/api/files/{job_id}/{filename}")
def get_job_file(
    job_id: str,
    filename: str,
    download: bool = Query(False),
) -> FileResponse:
    safe_job = Path(job_id).name
    safe_file = Path(filename).name
    target = JOBS_DIR / safe_job / safe_file
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found")
    headers = {"Content-Disposition": f'attachment; filename="{safe_file}"'} if download else None
    return FileResponse(path=str(target), filename=safe_file if download else None, headers=headers)


@app.get("/mobile/{job_id}/{filename}", response_class=HTMLResponse)
def mobile_download_page(job_id: str, filename: str) -> HTMLResponse:
    """Mobile-friendly page for saving the cleaned photo/video to a phone."""
    safe_job = Path(job_id).name
    safe_file = Path(filename).name
    target = JOBS_DIR / safe_job / safe_file
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found")

    is_video = target.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    raw_url = f"/api/files/{safe_job}/{safe_file}"
    dl_url = f"{raw_url}?download=1"
    media_el = (
        f'<video src="{raw_url}" controls playsinline style="width:100%;border-radius:12px;background:#000;"></video>'
        if is_video
        else f'<img src="{raw_url}" alt="Cleaned media" style="width:100%;border-radius:12px;" />'
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Save to Phone - {safe_file}</title>
  <style>
    body {{ margin:0; padding:1.25rem; font-family:system-ui,-apple-system,sans-serif; background:#0b0f17; color:#e6edf7; }}
    .wrap {{ max-width:520px; margin:0 auto; }}
    h2 {{ margin:0 0 0.4rem; font-size:1.25rem; }}
    p {{ margin:0 0 1rem; color:#8fa1bd; font-size:0.9rem; word-break:break-all; }}
    .btn {{ display:block; text-align:center; margin-top:1rem; padding:0.95rem; border-radius:12px;
            background:#22c55e; color:#05140b; font-weight:700; text-decoration:none; font-size:1rem; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h2>Cleaned Media Ready</h2>
    <p>{safe_file}</p>
    {media_el}
    <a class="btn" href="{dl_url}" download="{safe_file}">Save to Phone</a>
  </div>
</body>
</html>"""
    return HTMLResponse(html)


@app.get("/api/network-info")
def network_info(request: Request) -> dict[str, Any]:
    lan_ip = _get_lan_ip()
    port = request.url.port or 8000
    return {
        "lan_ip": lan_ip,
        "port": port,
        "lan_base_url": f"http://{lan_ip}:{port}",
    }


def run_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    lan_ip = _get_lan_ip()
    print(f"Local URL:  http://127.0.0.1:{port}")
    print(f"Phone URL:  http://{lan_ip}:{port}")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
