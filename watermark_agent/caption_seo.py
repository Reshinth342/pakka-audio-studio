"""Multimodal Video/Photo SEO & Caption Generator (Whisper small + FFmpeg frames + Gemini structured output)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from PIL import Image
from pydantic import BaseModel, Field

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}

INDIC_UNICODE_RANGES: dict[str, tuple[int, int]] = {
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
    "ml": (0x0D00, 0x0D7F),  # Malayalam
    "hi": (0x0900, 0x097F),  # Devanagari
    "kn": (0x0C80, 0x0CFF),  # Kannada
}


def _has_script_chars(text: str, lang: str) -> bool:
    rng = INDIC_UNICODE_RANGES.get((lang or "").lower())
    if not rng:
        return bool(text.strip())
    lo, hi = rng
    return any(lo <= ord(ch) <= hi for ch in text)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _fmt_sec(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _parse_time_to_sec(t_str: str) -> float:
    parts = [p.strip() for p in str(t_str).split(":")]
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        pass
    return -1.0


class ChapterSchema(BaseModel):
    time: str
    title: str


class SeoOutputSchema(BaseModel):
    topic_summary: str = Field(description="Concise English summary of what the video is about.")
    visual_summary: str = Field(description="Objective description of what is visible in the video frames.")
    title_options: list[str] = Field(description="Exactly 3 distinct titles, <=60 chars each, keyword first.")
    description: str = Field(description="Keyword sentence, 2-3 line summary, CTA, and hashtags. No pasted transcript.")
    hashtags: list[str] = Field(description="3 to 5 focused hashtags.")
    tags: list[str] = Field(description="Keywords in spoken language script plus English search keywords.")
    chapters: list[ChapterSchema] = Field(description="Empty if video <60s; >=3 chapters >=10s apart if >=60s.")
    thumbnail_text: str = Field(description="2-5 punchy words in the spoken language script.")
    hook_line: str = Field(description="Scroll-stopping opening hook in the spoken language script.")
    language: str = Field(description="Exact spoken language ISO code matching the transcript.")


def register_cuda_dll_dirs() -> list[str]:
    """Add nvidia cublas/cudnn/nvrtc bin directories to PATH and os.add_dll_directory on Windows."""
    added: list[str] = []
    if os.name != "nt":
        return added
    import site
    roots = [Path(p) for p in site.getsitepackages()]
    for root in roots:
        nvidia_dir = root / "nvidia"
        if not nvidia_dir.exists():
            continue
        for sub in ("cublas", "cudnn", "cuda_nvrtc"):
            bdir = nvidia_dir / sub / "bin"
            if bdir.exists():
                bstr = str(bdir)
                if bstr not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bstr + os.pathsep + os.environ.get("PATH", "")
                try:
                    os.add_dll_directory(bstr)
                except Exception:
                    pass
                added.append(bstr)
    return added


def _ensure_small_whisper_model() -> str:
    """Verify faster-whisper small model is downloaded locally; download once if missing."""
    from faster_whisper.utils import download_model

    try:
        return download_model("small", local_files_only=True)
    except Exception:
        return download_model("small", local_files_only=False)


def _call_gemini_with_backoff(
    client: Any,
    primary_model: str,
    contents: Any,
    config: Any,
    secondary_model: str = "gemini-2.5-flash-lite",
) -> tuple[Any, str]:
    """Call Gemini with 3x exponential backoff on 503/transient errors and secondary model fallback."""
    models_to_try = [primary_model]
    if secondary_model and secondary_model != primary_model:
        models_to_try.append(secondary_model)

    last_exc: Exception | None = None
    for m_name in models_to_try:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=m_name, contents=contents, config=config)
                return resp, m_name
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "503" in msg or "unavailable" in msg or "429" in msg or "timeout" in msg:
                    time.sleep(1.0 * (2 ** attempt))
                    continue
                break
    raise RuntimeError(f"Gemini request failed after retries: {last_exc}")


def check_transcript_quality(segments: list[dict[str, Any]], language: str) -> tuple[bool, list[str]]:
    """Text-quality gate: flag low quality if Latin ratio >10% (Indic), avg_logprob < -1.0, compression_ratio > 2.4, or no_speech_prob > 0.6."""
    if not segments:
        return False, ["Empty transcript"]
    reasons: list[str] = []
    full_text = " ".join(str(s.get("text", "")) for s in segments)
    if (language or "").lower() in INDIC_UNICODE_RANGES:
        non_ws = [c for c in full_text if not c.isspace()]
        latin_cnt = sum(1 for c in non_ws if ("a" <= c <= "z") or ("A" <= c <= "Z"))
        ratio = (latin_cnt / len(non_ws)) if non_ws else 0.0
        if ratio > 0.10:
            reasons.append(f"Latin-letter ratio {ratio:.0%} (>10%) in {language} transcript")

    for i, s in enumerate(segments):
        lp = s.get("avg_logprob")
        if lp is not None and float(lp) < -1.0:
            reasons.append(f"Segment {i} avg_logprob={float(lp):.2f} (<-1.0)")
            break
    for i, s in enumerate(segments):
        cr = s.get("compression_ratio")
        if cr is not None and float(cr) > 2.4:
            reasons.append(f"Segment {i} compression_ratio={float(cr):.2f} (>2.4)")
            break
    for i, s in enumerate(segments):
        nsp = s.get("no_speech_prob")
        if nsp is not None and float(nsp) > 0.6:
            reasons.append(f"Segment {i} no_speech_prob={float(nsp):.2f} (>0.6)")
            break

    return len(reasons) == 0, reasons


def check_transcript_completeness(segments: list[dict[str, Any]], audio_duration_s: float) -> tuple[bool, float, str]:
    """Return (is_complete, coverage_pct, reason). Incomplete if start > 1.5s or coverage < 80%."""
    if not segments:
        return False, 0.0, "No segments transcribed."
    first_start = float(segments[0].get("start", 0.0))
    if audio_duration_s <= 0.0:
        return True, 100.0, ""
    covered = sum(max(0.0, float(s.get("end", 0.0)) - float(s.get("start", 0.0))) for s in segments)
    cov_pct = round((covered / audio_duration_s) * 100.0, 1)
    if first_start > 1.5:
        return False, cov_pct, f"First segment starts late at {first_start:.2f}s (>1.5s)."
    if cov_pct < 80.0:
        return False, cov_pct, f"Transcript coverage is {cov_pct}% (<80% of {audio_duration_s:.1f}s)."
    return True, cov_pct, ""


def _transcribe_with_gemini_audio(wav_path: Path, verbatim_retry: bool = False) -> tuple[str, list[dict[str, Any]], str]:
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError("No GEMINI_API_KEY available for audio transcription.")

    from google import genai
    from google.genai import types

    mp3_tmp = wav_path.with_suffix(".mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-ac", "1", "-ar", "16000", "-b:a", "48k", str(mp3_tmp)],
        capture_output=True,
        check=True,
    )
    audio_bytes = mp3_tmp.read_bytes()
    mp3_tmp.unlink(missing_ok=True)

    model_name = os.getenv("GEMINI_SEO_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    client = genai.Client(api_key=api_key)
    prompt = (
        "Transcribe the ENTIRE audio from 0:00 verbatim, including the first sentence, in the original script. "
        "Split into short natural phrase/sentence segments (each 1.5s to 5.5s max, split at pauses/clauses, NEVER merge the whole audio into one segment). "
        'Include accurate start/end timestamps in seconds. Return ONLY JSON: {"language":"iso_code","segments":[{"start":0.0,"end":2.5,"text":"..."}]}'
        if verbatim_retry
        else 'Transcribe the spoken words accurately in their original script/language with short phrase-level timestamps in seconds from 0:00 (each segment 1.5s to 5.5s max, never one merged block). Return ONLY JSON: {"language":"iso_code","segments":[{"start":0.0,"end":2.5,"text":"..."}]}'
    )
    resp, used_model = _call_gemini_with_backoff(
        client,
        model_name,
        [types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"), prompt],
        types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
    )
    data = json.loads(resp.text or "{}")
    segs = _split_long_segments(list(data.get("segments", [])), max_dur_s=6.0)
    return str(data.get("language", "unknown")), segs, f"gemini-audio ({used_model})"


def _split_long_segments(segments: list[dict[str, Any]], max_dur_s: float = 6.0) -> list[dict[str, Any]]:
    """Ensure no segment exceeds max_dur_s by splitting long blocks at commas/clauses proportionally."""
    out: list[dict[str, Any]] = []
    for seg in segments:
        st = float(seg.get("start", 0.0))
        en = float(seg.get("end", 0.0))
        txt = str(seg.get("text", "")).strip()
        if not txt or en <= st:
            continue
        if (en - st) <= max_dur_s:
            out.append({**seg, "start": round(st, 2), "end": round(en, 2), "text": txt})
            continue
        parts = [p.strip() for p in re.split(r"(?<=[,.;!?।])\s+", txt) if p.strip()]
        if len(parts) <= 1:
            words = txt.split()
            n_chunks = max(2, int((en - st) / max_dur_s) + 1)
            step = max(1, (len(words) + n_chunks - 1) // n_chunks)
            parts = [" ".join(words[i : i + step]) for i in range(0, len(words), step)]
        total_chars = sum(max(1, len(p)) for p in parts)
        cur = st
        dur = en - st
        for p in parts:
            pdur = dur * (max(1, len(p)) / total_chars)
            out.append({"start": round(cur, 2), "end": round(cur + pdur, 2), "text": p})
            cur += pdur
    return out


def _format_segments_text(segments: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"[{_fmt_sec(s.get('start', 0.0))} - {_fmt_sec(s.get('end', 0.0))}] {str(s.get('text', '')).strip()}"
        for s in segments
        if str(s.get("text", "")).strip()
    )


def _transcript_similarity(segs_a: list[dict[str, Any]], segs_b: list[dict[str, Any]]) -> float:
    from difflib import SequenceMatcher

    txt_a = " ".join(str(s.get("text", "")) for s in segs_a).strip()
    txt_b = " ".join(str(s.get("text", "")) for s in segs_b).strip()
    if not txt_a or not txt_b:
        return 0.0
    return SequenceMatcher(None, txt_a, txt_b).ratio()


def _transcribe_with_whisper(
    wav_path: Path,
    audio_duration_s: float = 0.0,
    forced_language: str = "",
    local_only: bool = False,
    word_timestamps: bool = False,
) -> tuple[str, list[dict[str, Any]], str, dict[str, Any]]:
    """Transcribe with Gemini-audio (temp=0, 2x consistency check) primary for Indic/auto, or Whisper medium."""
    register_cuda_dll_dirs()
    w_model = os.getenv("WHISPER_MODEL", "medium").strip() or "medium"
    notes: list[str] = []

    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    has_gemini = bool(api_key and api_key != "your_gemini_api_key_here")
    prefer_gemini = (not local_only) and has_gemini and (not forced_language or forced_language in INDIC_UNICODE_RANGES)

    g_lang, g_segs, g_qual_ok, g_qual_reasons = "unknown", [], False, []
    if prefer_gemini:
        try:
            g_lang, g_segs, g_note = _transcribe_with_gemini_audio(wav_path, verbatim_retry=True)
            g_qual_ok, g_qual_reasons = check_transcript_quality(g_segs, g_lang)
            g_comp_ok, _, _ = check_transcript_completeness(g_segs, audio_duration_s)
            diverged = False
            try:
                _, g_segs_2, _ = _transcribe_with_gemini_audio(wav_path, verbatim_retry=True)
                sim = _transcript_similarity(g_segs, g_segs_2)
                if sim < 0.70:
                    diverged = True
                    notes.append(f"Gemini audio runs diverged (similarity={sim:.2f} < 0.70); please review transcript.")
            except Exception:
                pass
            if g_segs and g_qual_ok and g_comp_ok:
                both_info = {
                    "whisper_transcript": "",
                    "whisper_quality_ok": True,
                    "whisper_quality_reasons": [],
                    "gemini_transcript": _format_segments_text(g_segs),
                    "gemini_quality_ok": True,
                    "primary_intended": True,
                    "transcript_diverged": diverged,
                    "notes": "; ".join(n for n in [g_note, *notes] if n),
                }
                return g_lang, g_segs, "gemini-audio", both_info
        except Exception as exc:
            notes.append(f"Primary gemini-audio failed ({exc}); falling back to Whisper.")

    init_prompt = "வணக்கம், இது ஒரு தமிழ் பதிவு." if forced_language == "ta" else ""
    sub_script = (
        "import json, os, sys; "
        "os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'; "
        "from watermark_agent.caption_seo import register_cuda_dll_dirs; register_cuda_dll_dirs(); "
        "from faster_whisper import WhisperModel; "
        "m = WhisperModel(sys.argv[2], device=sys.argv[3], compute_type=sys.argv[4], cpu_threads=4, num_workers=1); "
        "lang_arg = sys.argv[5] if sys.argv[5] else None; "
        "prompt_arg = sys.argv[6] if sys.argv[6] else None; "
        "use_wt = bool(int(sys.argv[7])) if len(sys.argv) > 7 else False; "
        "segs, info = m.transcribe(sys.argv[1], language=lang_arg, task='transcribe', beam_size=5, condition_on_previous_text=False, vad_filter=True, vad_parameters={'min_silence_duration_ms': 300}, initial_prompt=prompt_arg, word_timestamps=use_wt); "
        "det_lang = lang_arg or getattr(info, 'language', 'en') or 'en'; "
        "out = [{'start': round(float(s.start), 2), 'end': round(float(s.end), 2), 'text': s.text.strip(), 'avg_logprob': round(float(s.avg_logprob), 3), 'compression_ratio': round(float(s.compression_ratio), 3), 'no_speech_prob': round(float(s.no_speech_prob), 3), **({'words': [{'word': w.word.strip(), 'start': round(float(w.start), 2), 'end': round(float(w.end), 2)} for w in (getattr(s, 'words', None) or []) if getattr(w, 'word', '').strip()]} if use_wt else {})} for s in segs if s.text.strip()]; "
        "print(json.dumps({'language': det_lang, 'segments': out}, ensure_ascii=False))"
    )
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    w_lang, w_segs, w_src = "unknown", [], ""
    for dev, ctype in [("cuda", "int8_float16"), ("cpu", "int8")]:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", sub_script, str(wav_path), w_model, dev, ctype, forced_language, init_prompt, "1" if word_timestamps else "0"],
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout.strip().splitlines()[-1])
                w_lang = str(data.get("language", "unknown"))
                w_segs = list(data.get("segments", []))
                w_src = f"whisper-{dev}"
                break
            err_txt = (proc.stderr or "").strip()
            if dev == "cuda" and ("cublas" in err_txt.lower() or "cuda" in err_txt.lower() or "cudnn" in err_txt.lower()):
                notes.append("CUDA DLLs missing; fell back to CPU.")
            elif err_txt:
                notes.append(f"Whisper {dev} failed: {err_txt.splitlines()[-1]}")
        except subprocess.TimeoutExpired:
            notes.append(f"Whisper {dev} timed out (>60s).")
        except Exception as exc:
            notes.append(f"Whisper {dev} error: {exc}")

    w_qual_ok, w_qual_reasons = check_transcript_quality(w_segs, w_lang)
    w_comp_ok, _, w_comp_reason = check_transcript_completeness(w_segs, audio_duration_s)
    if not w_qual_ok:
        notes.append(f"Whisper low quality: {'; '.join(w_qual_reasons)}")
    if not w_comp_ok:
        notes.append(f"Whisper incomplete: {w_comp_reason}")

    if not local_only and has_gemini and not g_segs:
        try:
            g_lang, g_segs, g_note = _transcribe_with_gemini_audio(wav_path, verbatim_retry=True)
            g_qual_ok, g_qual_reasons = check_transcript_quality(g_segs, g_lang)
            notes.append(g_note)
        except Exception as exc:
            notes.append(f"gemini-audio failed: {exc}")

    both_info = {
        "whisper_transcript": _format_segments_text(w_segs),
        "whisper_quality_ok": w_qual_ok and w_comp_ok,
        "whisper_quality_reasons": w_qual_reasons + ([w_comp_reason] if not w_comp_ok and w_comp_reason else []),
        "gemini_transcript": _format_segments_text(g_segs),
        "gemini_quality_ok": g_qual_ok,
        "primary_intended": bool(prefer_gemini),
        "notes": "; ".join(n for n in notes if n),
    }

    if local_only:
        if w_segs:
            return w_lang, w_segs, w_src, both_info
        raise RuntimeError(both_info["notes"] or "Local Whisper transcription failed.")

    if g_segs and (g_qual_ok or not w_segs or not w_qual_ok):
        return g_lang, g_segs, "gemini-audio", both_info
    if w_segs:
        return w_lang, w_segs, w_src, both_info
    raise RuntimeError(both_info["notes"] or "Transcription failed.")


def get_or_create_transcript(
    media_path: Path,
    cache_dir: Optional[Path] = None,
    confirm_save: bool = False,
    forced_language: str = "",
    local_only: bool = False,
    word_timestamps: bool = False,
) -> tuple[str, list[dict[str, Any]], str, bool, float, dict[str, Any]]:
    """Reuse transcript_cache.json by job/file_hash. Never auto-cache low-quality, incomplete, or fallback transcripts unless confirmed."""
    cdir = cache_dir or media_path.parent
    cdir.mkdir(parents=True, exist_ok=True)
    cache_file = cdir / "transcript_cache.json"
    file_hash = _file_sha256(media_path)

    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("file_hash") == file_hash or cached.get("source") == media_path.name:
                segs = list(cached.get("segments", []))
                src = str(cached.get("transcript_source", "whisper-cuda"))
                is_confirmed = bool(cached.get("confirmed", False))
                if segs and (is_confirmed or not local_only or src.startswith("whisper") or src == "user-edited"):
                    return (
                        str(cached.get("language", "unknown")),
                        segs,
                        src,
                        bool(cached.get("incomplete", False)),
                        float(cached.get("coverage_pct", 100.0)),
                        dict(cached.get("both_info", {})),
                    )
        except Exception:
            pass

    if media_path.suffix.lower() in IMAGE_EXTENSIONS:
        return "unknown", [], "none", False, 100.0, {}

    audio_dur = _probe_duration(media_path)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)

    try:
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000", str(tmp_wav)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not tmp_wav.exists() or tmp_wav.stat().st_size < 1000:
            return "unknown", [], "none", True, 0.0, {"notes": "No audio stream detected."}
        lang, segments, t_source, both_info = _transcribe_with_whisper(
            tmp_wav,
            audio_duration_s=audio_dur,
            forced_language=forced_language,
            local_only=local_only,
            word_timestamps=word_timestamps,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)

    if audio_dur > 0:
        clamped: list[dict[str, Any]] = []
        for s in segments:
            st = max(0.0, min(audio_dur, float(s.get("start", 0.0))))
            en = max(st, min(audio_dur, float(s.get("end", 0.0))))
            if en > st and str(s.get("text", "")).strip():
                clamped.append({**s, "start": round(st, 2), "end": round(en, 2)})
        segments = clamped

    is_complete, cov_pct, comp_reason = check_transcript_completeness(segments, audio_dur)
    qual_ok, qual_reasons = check_transcript_quality(segments, lang)
    is_incomplete = not is_complete
    both_info["quality_ok"] = qual_ok and is_complete
    both_info["quality_reasons"] = qual_reasons + ([comp_reason] if comp_reason else [])

    # Auto-cache when quality & completeness pass for the intended primary (or user confirmed)
    is_primary_ok = qual_ok and is_complete and not both_info.get("transcript_diverged", False) and (t_source.startswith("whisper") or both_info.get("primary_intended", False))
    should_cache = bool(segments) and (is_primary_ok or confirm_save)
    if should_cache:
        cache_file.write_text(
            json.dumps(
                {
                    "source": media_path.name,
                    "file_hash": file_hash,
                    "language": lang,
                    "transcript_source": t_source,
                    "confirmed": bool(confirm_save),
                    "incomplete": is_incomplete,
                    "coverage_pct": cov_pct,
                    "both_info": both_info,
                    "segments": segments,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return lang, segments, t_source, is_incomplete, cov_pct, both_info


def _probe_duration(video_path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    try:
        return max(0.5, float(proc.stdout.strip()))
    except Exception:
        return 5.0


def _resize_jpeg(img_bytes: bytes, max_size: int = 768) -> bytes:
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    if max(im.size) > max_size:
        im.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def extract_video_frames(
    media_path: Path,
    min_frames: int = 8,
    max_frames: int = 12,
    max_size: int = 768,
) -> list[bytes]:
    """Extract 8-12 evenly spaced + scene-change frames via FFmpeg, resized to <=768px."""
    if media_path.suffix.lower() in IMAGE_EXTENSIONS:
        return [_resize_jpeg(media_path.read_bytes(), max_size=max_size)]

    duration = _probe_duration(media_path)
    with tempfile.TemporaryDirectory() as tmpdir:
        tdir = Path(tmpdir)
        scale_filter = f"scale=w={max_size}:h={max_size}:force_original_aspect_ratio=decrease"

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(media_path),
                "-vf",
                f"select='gt(scene,0.3)',{scale_filter}",
                "-vsync",
                "vfr",
                "-frames:v",
                "4",
                str(tdir / "scene_%02d.jpg"),
            ],
            capture_output=True,
        )
        scene_files = sorted(tdir.glob("scene_*.jpg"))

        target_even = max(min_frames, min(max_frames, max_frames - len(scene_files)))
        fps = target_even / max(duration, 0.5)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(media_path),
                "-vf",
                f"fps={fps:.4f},{scale_filter}",
                "-frames:v",
                str(target_even),
                str(tdir / "even_%02d.jpg"),
            ],
            capture_output=True,
        )
        even_files = sorted(tdir.glob("even_*.jpg"))

        selected = (scene_files + even_files)[:max_frames]
        frames = [_resize_jpeg(f.read_bytes(), max_size=max_size) for f in selected]
        if 0 < len(frames) < min_frames:
            idx = 0
            while len(frames) < min_frames:
                frames.append(frames[idx % len(frames)])
                idx += 1
        return frames


def chunk_transcript_segments(
    segments: list[dict[str, Any]],
    max_chars_per_chunk: int = 1800,
) -> list[str]:
    """Group timestamped transcript segments into bounded chunks for long videos without truncating."""
    if not segments:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for seg in segments:
        txt = str(seg.get("text", "")).strip()
        if not txt:
            continue
        line = f"[{_fmt_sec(seg.get('start', 0.0))} - {_fmt_sec(seg.get('end', 0.0))}] {txt}"
        if cur and cur_len + len(line) + 1 > max_chars_per_chunk:
            chunks.append("\n".join(cur))
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def build_seo_prompt(
    language: str,
    transcript_chunks: list[str],
    frame_count: int,
    duration_s: float,
    topic_hint: str = "",
) -> str:
    """Build the strict, fact-grounded multimodal SEO prompt."""
    transcript_block = "\n\n".join(
        f"--- Transcript Chunk {i + 1}/{len(transcript_chunks)} ---\n{chunk}"
        for i, chunk in enumerate(transcript_chunks)
    ) if transcript_chunks else "(No spoken dialogue; user confirmed target language.)"

    chapter_rule = (
        f"7. Video duration is {duration_s:.1f}s (>=60s): provide at least 3 `chapters`, each >=10s apart, using exact transcript timestamps."
        if duration_s >= 60.0
        else f"7. Video duration is {duration_s:.1f}s (<60s): `chapters` MUST be an empty list []."
    )

    if language == "ta":
        title_rule = (
            "3. `title_options` (EXACTLY 3 DISTINCT titles, <=60 chars each, primary keyword FIRST, NO reordered duplicates):\n"
            "   - Title 1: Search-intent Tamil title in CASUAL SPOKEN style (not formal/literary), including the core concept keyword (e.g. 'Note To Self' / 'Letter To Past Self') if present in transcript/visuals.\n"
            "   - Title 2: Pure English search-intent title including the core concept keyword.\n"
            "   - Title 3: Natural Tanglish (Tamil words in English letters + English).\n"
            "   - At most ONE title may quote the transcript; the other two must be search-intent titles."
        )
    else:
        title_rule = (
            f"3. `title_options` (EXACTLY 3 DISTINCT titles, <=60 chars each, primary keyword FIRST, NO reordered duplicates):\n"
            f"   - Title 1: Casual spoken search-intent title in `{language}` including core concept keyword.\n"
            f"   - Title 2: Pure English search-intent title.\n"
            f"   - Title 3: Natural mixed/bilingual title.\n"
            f"   - At most ONE title may quote the transcript."
        )

    return f"""You are a YouTube & Instagram Reels SEO strategist.
Analyze the {frame_count} attached video frames and the full timestamped transcript below.

Video duration: {duration_s:.1f}s
Fixed spoken language (DO NOT change): {language}
Creator hint (niche / topic / channel): {topic_hint or "(None)"}

{transcript_block}

STRICT RULES:
1. Fill `topic_summary` (in English) and `visual_summary` (what is visible in the frames). Include the visual story (e.g., letter to past self, rain, rooftop) in `topic_summary` and `title_options`.
2. Use ONLY facts from the transcript and frames, but you MAY infer topic, mood, and search intent. NEVER invent names, places, or claims.
{title_rule}
4. `description`:
   - Line 1: Main keyword sentence.
   - Next 2-3 lines: Engaging summary reflecting topic + visuals (DO NOT paste the transcript; NO generic filler lines like "watch until the end" or "for peace of mind").
   - Next line: Clear call to action (like / follow / comment).
   - Final line: The 3-5 hashtags.
5. `hashtags`: 3 to 5 focused hashtags, each starting with `#`.
6. `tags`: MUST match language `{language}` (no contradicting language tags) and include BOTH `{language}` native-script tags (using ONLY words present in the transcript) AND English search keywords.
{chapter_rule}
8. `hook_line`: verbatim or lightly cleaned line from the confirmed transcript in `{language}`.
9. `thumbnail_text`: pick a short EMOTIONAL line/phrase from the confirmed transcript (2-5 words in `{language}`), NOT just the opening phrase.
10. Every `{language}` native-script word used in `title_options`, `tags`, `hook_line`, and `thumbnail_text` MUST come from the transcript (do NOT invent ungrounded Tamil/Indic words).
11. `language` MUST be set to exact string `"{language}"`."""


def _titles_are_distinct(titles: list[str]) -> bool:
    """Ensure titles are not identical or reordered word-bag duplicates."""
    token_sets: list[frozenset[str]] = []
    for t in titles:
        words = frozenset(re.findall(r"[\w\u0900-\u0DFF]+", t.lower()))
        for prev in token_sets:
            if not words or not prev:
                continue
            overlap = len(words & prev) / max(len(words), len(prev))
            if overlap >= 0.85:
                return False
        token_sets.append(words)
    return True


def _ungrounded_indic_words(data: dict[str, Any], transcript_text: str, lang: str) -> list[str]:
    """Return any Indic-script words in titles/tags/hook/thumbnail that do not appear in transcript_text."""
    if lang not in INDIC_UNICODE_RANGES or not transcript_text.strip():
        return []
    lo, hi = INDIC_UNICODE_RANGES[lang]
    script_re = re.compile(rf"[{chr(lo)}-{chr(hi)}]+")
    t_words = script_re.findall(transcript_text)
    if not t_words:
        return []
    t_stems = {w[: min(4, len(w))] for w in t_words}

    fields_to_check = (
        list(data.get("title_options") or [])
        + list(data.get("tags") or [])
        + [str(data.get("hook_line", "")), str(data.get("thumbnail_text", ""))]
    )
    bad: list[str] = []
    for item in fields_to_check:
        for w in script_re.findall(str(item)):
            stem = w[: min(4, len(w))]
            if w not in t_words and stem not in t_stems and not any(w in tw or tw in w for tw in t_words):
                if w not in bad:
                    bad.append(w)
    return bad


def validate_seo_payload(
    data: dict[str, Any],
    duration_s: float,
    expected_language: str,
    transcript_text: str = "",
) -> list[str]:
    """Post-check structured Gemini SEO output against all quality and language rules."""
    errors: list[str] = []
    if not str(data.get("topic_summary", "")).strip():
        errors.append("topic_summary must be non-empty")
    if not str(data.get("visual_summary", "")).strip():
        errors.append("visual_summary must be non-empty")

    got_lang = str(data.get("language", "")).strip().lower()
    if expected_language != "unknown" and got_lang != expected_language.lower():
        errors.append(f"language must be '{expected_language}', got '{got_lang}'")

    titles = [str(t).strip() for t in (data.get("title_options") or []) if str(t).strip()]
    if len(titles) != 3:
        errors.append(f"title_options must have 3 items, got {len(titles)}")
    else:
        for idx, t in enumerate(titles):
            if len(t) > 60:
                errors.append(f"title_options[{idx}] exceeds 60 chars ({len(t)})")
        if not _titles_are_distinct(titles):
            errors.append("title_options must be 3 distinct titles, not reordered duplicates")

    if expected_language in INDIC_UNICODE_RANGES:
        hook = str(data.get("hook_line", ""))
        thumb = str(data.get("thumbnail_text", ""))
        if not _has_script_chars(hook, expected_language):
            errors.append(f"hook_line must be in {expected_language} native script")
        if not _has_script_chars(thumb, expected_language):
            errors.append(f"thumbnail_text must be in {expected_language} native script")
        thumb_words = [w for w in thumb.strip().split() if w]
        if not (2 <= len(thumb_words) <= 5):
            errors.append(f"thumbnail_text must be 2-5 words, got {len(thumb_words)}")
        plain_tr = re.sub(r"\[\d+:\d+\s*-\s*\d+:\d+\]\s*", "", transcript_text).strip()
        if len(plain_tr.split()) > 6 and thumb.strip() and plain_tr.startswith(thumb.strip()):
            errors.append("thumbnail_text must be a 2-5 word emotional line from the transcript, NOT the opening phrase")
        ungrounded = _ungrounded_indic_words(data, transcript_text, expected_language)
        if ungrounded:
            errors.append(f"ungrounded {expected_language} words not in transcript: {', '.join(ungrounded[:5])}")

    hashtags = [str(h).strip() for h in (data.get("hashtags") or []) if str(h).strip()]
    if not (3 <= len(hashtags) <= 5):
        errors.append(f"hashtags must have 3-5 items, got {len(hashtags)}")

    chapters = data.get("chapters") or []
    if duration_s < 60.0:
        if len(chapters) > 0:
            errors.append("chapters must be empty [] for videos under 60s")
    else:
        if len(chapters) < 3:
            errors.append("chapters must have >=3 items for videos >=60s")
        else:
            prev_t = -10.0
            for ch in chapters:
                t_sec = _parse_time_to_sec(ch.get("time", ""))
                if t_sec < 0 or (prev_t >= 0 and t_sec - prev_t < 10.0):
                    errors.append("chapters timestamps must be valid and >=10s apart")
                    break
                prev_t = t_sec

    return errors


@dataclass
class CaptionSeoResult:
    topic_summary: str = ""
    visual_summary: str = ""
    title_options: list[str] = field(default_factory=list)
    description: str = ""
    hashtags: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    chapters: list[dict[str, str]] = field(default_factory=list)
    thumbnail_text: str = ""
    hook_line: str = ""
    language: str = "unknown"
    format_detected: str = "video"
    needs_language_selection: bool = False
    transcript_source: str = ""
    transcript_quality_ok: bool = True
    transcript_quality_reasons: list[str] = field(default_factory=list)
    whisper_transcript: str = ""
    whisper_quality_ok: bool = True
    gemini_transcript: str = ""
    gemini_quality_ok: bool = True
    transcript_incomplete: bool = False
    transcript_coverage_pct: float = 0.0
    transcript_full: str = ""
    transcript_excerpt: str = ""
    engine: str = "gemini-3.5-flash-lite (multimodal)"
    prompt_used: str = ""
    fallback_used: bool = False
    fallback_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["seo_title"] = self.title_options[0] if self.title_options else ""
        d["seo_description"] = self.description
        d["seo_keywords"] = self.tags
        d["hook"] = self.hook_line
        d["captions"] = [self.hook_line] + self.title_options if self.hook_line else self.title_options
        return d


class CaptionSeoGenerator:
    """Multimodal Video/Photo SEO generator using faster-whisper + FFmpeg frames + Gemini structured output."""

    def generate(
        self,
        media_path: str | Path,
        topic_hint: str = "",
        platform: str = "all",
        api_key: Optional[str] = None,
        song_language: str = "all",
        cache_dir: Optional[Path] = None,
        language_override: str = "",
        edited_transcript: str = "",
        confirm_transcript: bool = False,
        local_only: bool = False,
        word_timestamps: bool = False,
    ) -> CaptionSeoResult:
        path = Path(media_path)
        if not path.exists():
            raise FileNotFoundError(f"Media file not found: {path}")

        is_image = path.suffix.lower() in IMAGE_EXTENSIONS
        duration_s = 0.0 if is_image else _probe_duration(path)
        whisper_err = ""
        cdir = cache_dir or path.parent

        if edited_transcript.strip():
            # Creator edited/confirmed transcript in the UI: parse lines & save to cache
            parsed_segs: list[dict[str, Any]] = []
            for ln in edited_transcript.strip().splitlines():
                m = re.match(r"^\[(\d+:\d+(?::\d+)?)\s*-\s*(\d+:\d+(?::\d+)?)\]\s*(.+)$", ln.strip())
                if m:
                    parsed_segs.append({"start": _parse_time_to_sec(m.group(1)), "end": _parse_time_to_sec(m.group(2)), "text": m.group(3).strip()})
                elif ln.strip():
                    parsed_segs.append({"start": 0.0, "end": duration_s, "text": ln.strip()})
            segments = parsed_segs
            lang = (language_override or "").strip().lower() or "ta"
            t_source = "user-edited"
            is_incomplete = False
            cov_pct = 100.0
            both_info: dict[str, Any] = {"quality_ok": True, "quality_reasons": [], "notes": ""}
            (cdir / "transcript_cache.json").write_text(
                json.dumps(
                    {
                        "source": path.name,
                        "file_hash": _file_sha256(path),
                        "language": lang,
                        "transcript_source": t_source,
                        "confirmed": True,
                        "incomplete": False,
                        "coverage_pct": 100.0,
                        "both_info": both_info,
                        "segments": segments,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            try:
                forced = (language_override or "").strip().lower()
                if forced in ("auto", "all", "unknown"):
                    forced = ""
                lang, segments, t_source, is_incomplete, cov_pct, both_info = get_or_create_transcript(
                    path,
                    cache_dir=cdir,
                    confirm_save=confirm_transcript,
                    forced_language=forced,
                    local_only=local_only,
                    word_timestamps=word_timestamps,
                )
                whisper_err = str(both_info.get("notes", ""))
            except Exception as exc:
                lang, segments, t_source, is_incomplete, cov_pct, both_info = "unknown", [], "none", True, 0.0, {}
                whisper_err = f"Transcription failed: {exc}"

        qual_ok = bool(both_info.get("quality_ok", True)) and not is_incomplete
        qual_reasons = list(both_info.get("quality_reasons", []))

        override = (language_override or "").strip().lower()
        if override and override not in ("auto", "all", "unknown"):
            lang = override

        # Never guess language when transcript is unavailable and creator hasn't picked one
        if not lang or lang == "unknown":
            return CaptionSeoResult(
                topic_summary="Transcript unavailable — please select the video's spoken language to generate SEO titles.",
                visual_summary="",
                title_options=[],
                description="",
                hashtags=[],
                tags=[],
                chapters=[],
                thumbnail_text="",
                hook_line="",
                language="unknown",
                needs_language_selection=True,
                transcript_source=t_source,
                transcript_incomplete=is_incomplete,
                transcript_coverage_pct=cov_pct,
                transcript_full="",
                transcript_excerpt="",
                engine="awaiting-language-confirmation",
                prompt_used="",
                fallback_used=True,
                fallback_reason=whisper_err or "No speech transcript detected; please select language.",
            )

        frames = extract_video_frames(path, min_frames=8, max_frames=12, max_size=768)
        chunks = chunk_transcript_segments(segments, max_chars_per_chunk=1800)
        transcript_text = "\n".join(chunks)

        prompt = build_seo_prompt(
            language=lang,
            transcript_chunks=chunks,
            frame_count=len(frames),
            duration_s=duration_s,
            topic_hint=topic_hint,
        )

        model_name = os.getenv("GEMINI_SEO_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        fallback_reason = whisper_err

        if not key or key == "your_gemini_api_key_here":
            fallback_reason = fallback_reason or "GEMINI_API_KEY is not configured."
        else:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=key)
                base_contents: list[Any] = [prompt]
                for jb in frames:
                    base_contents.append(types.Part.from_bytes(data=jb, mime_type="image/jpeg"))

                last_errors: list[str] = []
                data: dict[str, Any] = {}
                used_model = model_name
                for attempt in range(2):
                    req_contents = list(base_contents)
                    if attempt == 1 and last_errors:
                        req_contents[0] = (
                            prompt
                            + "\n\nPREVIOUS OUTPUT FAILED POST-CHECK. FIX THESE ERRORS:\n- "
                            + "\n- ".join(last_errors)
                        )
                    resp, used_model = _call_gemini_with_backoff(
                        client,
                        model_name,
                        req_contents,
                        types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=SeoOutputSchema,
                            temperature=0.2,
                        ),
                    )
                    data = json.loads(resp.text or "{}")
                    last_errors = validate_seo_payload(
                        data, duration_s=duration_s, expected_language=lang, transcript_text=transcript_text
                    )
                    if not last_errors:
                        break

                titles = [str(t).strip()[:60] for t in (data.get("title_options") or []) if str(t).strip()][:3]
                hashtags = [f"#{str(h).strip().lstrip('#')}" for h in (data.get("hashtags") or []) if str(h).strip().lstrip("#")][:5]
                desc_lines = [ln for ln in str(data.get("description", "")).strip().splitlines() if ln.strip() and not ln.strip().startswith("#")]
                if hashtags:
                    desc_lines.append(" ".join(hashtags))
                description_clean = "\n".join(desc_lines)
                tags = [str(k).strip() for k in (data.get("tags") or []) if str(k).strip()]
                chapters = (
                    []
                    if duration_s < 60.0
                    else [
                        {"time": str(c.get("time", "0:00")), "title": str(c.get("title", ""))}
                        for c in (data.get("chapters") or [])
                        if isinstance(c, dict)
                    ]
                )
                is_fallback = bool(
                    last_errors
                    or is_incomplete
                    or not qual_ok
                    or both_info.get("transcript_diverged", False)
                    or (t_source == "gemini-audio" and not both_info.get("primary_intended", False))
                )
                return CaptionSeoResult(
                    topic_summary=str(data.get("topic_summary", "")).strip(),
                    visual_summary=str(data.get("visual_summary", "")).strip(),
                    title_options=titles,
                    description=description_clean,
                    hashtags=hashtags,
                    tags=tags,
                    chapters=chapters,
                    thumbnail_text=str(data.get("thumbnail_text", "")).strip(),
                    hook_line=str(data.get("hook_line", "")).strip(),
                    language=lang,
                    needs_language_selection=False,
                    transcript_source=t_source,
                    transcript_quality_ok=qual_ok,
                    transcript_quality_reasons=qual_reasons,
                    whisper_transcript=str(both_info.get("whisper_transcript", "")),
                    whisper_quality_ok=bool(both_info.get("whisper_quality_ok", True)),
                    gemini_transcript=str(both_info.get("gemini_transcript", "")),
                    gemini_quality_ok=bool(both_info.get("gemini_quality_ok", True)),
                    transcript_incomplete=is_incomplete,
                    transcript_coverage_pct=cov_pct,
                    transcript_full=transcript_text,
                    transcript_excerpt=transcript_text[:600],
                    engine=f"{used_model} (multimodal)",
                    prompt_used=prompt,
                    fallback_used=is_fallback,
                    fallback_reason="; ".join(x for x in ["; ".join(last_errors), whisper_err] if x) if is_fallback else "",
                )
            except Exception as exc:
                fallback_reason = f"Gemini SEO call failed ({model_name}): {exc}"

        first_line = segments[0]["text"] if segments else path.stem.replace("_", " ")
        return CaptionSeoResult(
            topic_summary="Local fallback: could not run Gemini multimodal analysis.",
            visual_summary="Local fallback: visual frames not analyzed.",
            title_options=[first_line[:60]] if first_line else ["Video Clip"],
            description=f"{first_line}\n\n#Shorts #Reels #Video",
            hashtags=["#Shorts", "#Reels", "#Video"],
            tags=[lang, "shorts", "reels"],
            chapters=[],
            thumbnail_text=first_line[:24],
            hook_line=first_line[:80],
            language=lang,
            needs_language_selection=False,
            transcript_source=t_source,
            transcript_quality_ok=qual_ok,
            transcript_quality_reasons=qual_reasons,
            whisper_transcript=str(both_info.get("whisper_transcript", "")),
            whisper_quality_ok=bool(both_info.get("whisper_quality_ok", True)),
            gemini_transcript=str(both_info.get("gemini_transcript", "")),
            gemini_quality_ok=bool(both_info.get("gemini_quality_ok", True)),
            transcript_incomplete=is_incomplete,
            transcript_coverage_pct=cov_pct,
            transcript_full=transcript_text,
            transcript_excerpt=transcript_text[:600],
            engine="local-fallback",
            prompt_used=prompt,
            fallback_used=True,
            fallback_reason=fallback_reason or "Unknown fallback",
        )
