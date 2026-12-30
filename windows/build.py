"""Build a private Python runtime from a clean Windows x64 CI image."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

root = Path("bundle")
runtime = root / "runtime"
runtime.mkdir(parents=True)
base = Path(sys.base_prefix)
for pattern in ("python.exe", "*.dll", "LICENSE.txt"):
    for src in base.glob(pattern):
        shutil.copy2(src, runtime)
for sub in ("DLLs", "Lib"):
    shutil.copytree(base / sub, runtime / sub, ignore=shutil.ignore_patterns(
        "site-packages", "__pycache__", "idlelib", "test", "tkinter", "turtledemo"))
pakka = Path("run.py").exists()
paths = ["app", "static", "watermark_agent", "run.py"] if pakka else ["main.py", "index.html", "src"]
for path in paths + ["README.md", "requirements.txt", "windows/launcher.py"]:
    if Path(path).is_dir():
        shutil.copytree(path, root / path, ignore=shutil.ignore_patterns("__pycache__"))
    else:
        shutil.copy2(path, root)
cmd = [sys.executable, "-m", "pip", "install", "--ignore-installed", "--only-binary=:all:",
       "--report", "packages.json", "-r", "requirements.txt"]
if pakka:
    cmd.append("--dry-run")
else:
    cmd.extend(["--target", str(runtime / "Lib" / "site-packages"), "google-genai", "httpx"])
subprocess.run(cmd, check=True)
pins = []
for pkg in json.loads(Path("packages.json").read_text(encoding="utf8"))["install"]:
    meta = pkg["metadata"]
    checksum = pkg["download_info"]["archive_info"]["hashes"]["sha256"]
    pins.append(f"{meta['name']}=={meta['version']} --hash=sha256:{checksum}")
(root / "windows.lock").write_text("\n".join(sorted(pins)) + "\n", encoding="utf8")
