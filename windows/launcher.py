"""Launcher for the Windows installer. Run with the included interpreter and -I."""
import hashlib
import io
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
import wave
import webbrowser

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
PAKKA = (ROOT / "run.py").exists()
CHECK = "--check" in sys.argv


def setup_media():
    lock = ROOT / "windows.lock"
    version = hashlib.sha256(lock.read_bytes()).hexdigest()[:12]
    packages = ROOT / ("packages-" + version)
    marker = packages / ".ready"
    if not marker.exists():
        print("First run: downloading pinned Python dependencies from PyPI. Keep this window open.")
        subprocess.run([sys.executable, "-I", "-m", "ensurepip"], check=True)
        subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "install", "--no-user",
                        "--ignore-installed", "--only-binary=:all:", "--require-hashes",
                        "--target", str(packages), "-r", str(lock)], check=True)
        marker.touch()
    import site
    site.addsitedir(str(packages))
    if not all(shutil.which(cmd) for cmd in ("ffmpeg", "ffprobe")):
        if not CHECK and shutil.which("winget") and input("Install FFmpeg Essentials using WinGet? [y/N] ").lower() == "y":
            subprocess.run(["winget", "install", "--exact", "--id", "Gyan.FFmpeg.Essentials",
                            "--source", "winget"], check=True)
            print("Restart the app after FFmpeg setup completes.")
            raise SystemExit(0)
        raise RuntimeError("Install ffmpeg and ffprobe on PATH and reopen the app.")


def smoke(app):
    from fastapi.testclient import TestClient
    with TestClient(app) as client:
        client.get("/").raise_for_status()
        if PAKKA:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setparams((1, 2, 44100, 0, "NONE", "NONE"))
                w.writeframes(b"".join(struct.pack("<h", int(9000*math.sin(i*.03))) for i in range(88200)))
            job = client.post("/api/upload", files={"file":("check.wav", buf.getvalue(), "audio/wav")})
            job.raise_for_status()
            path = "/api/jobs/" + job.json()["job_id"]
            for _ in range(300):
                status = client.get(path).json()
                if status["status"] in ("done", "error"):
                    break
                time.sleep(.2)
            assert status["status"] == "done", status
            assert len(client.get(path + "/download/mp3").raise_for_status().content) > 500
        else:
            result = client.post("/draft", json=dict(home="City", away="United", league="Cup",
                                                      ground="Park", h=2, a=1))
            assert "2-1" in result.raise_for_status().json()["content_x"]
    print("Installed app passed the smoke test.")


def start():
    if PAKKA:
        setup_media()
        from app.server import app
        from app.config import PORT as port
    else:
        from main import app
        port = 8060
    if CHECK:
        smoke(app)
        return
    import uvicorn
    url = f"http://127.0.0.1:{port}/"
    print("Keep this window open. Press Ctrl+C to stop.", url)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port))
    def open_when_ready():
        for _ in range(600):
            if server.started:
                webbrowser.open(url)
                return
            time.sleep(.1)
    threading.Thread(target=open_when_ready, daemon=True).start()
    server.run()


if __name__ == "__main__":
    try:
        start()
    except Exception:
        traceback.print_exc()
        if not CHECK:
            input("Press Enter to close.")
        raise
