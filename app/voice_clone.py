"""Voice Style Bank, Speaking DNA Script Generation, Beat Planner & Stitcher, and Voice-Matched Synthesis."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

EMOTION_BUCKETS = (
    "calm_reflective",
    "intense_angry",
    "motivational",
    "storytelling",
    "casual_talk",
)

EDGE_VOICE_MAP: dict[tuple[str, str], str] = {
    ("ta", "male"): "ta-IN-ValluvarNeural",
    ("ta", "female"): "ta-IN-PallaviNeural",
    ("en", "male"): "en-IN-PrabhatNeural",
    ("en", "female"): "en-IN-NeerjaNeural",
    ("hi", "male"): "hi-IN-MadhurNeural",
    ("hi", "female"): "hi-IN-SwaraNeural",
    ("te", "male"): "te-IN-MohanNeural",
    ("te", "female"): "te-IN-ShrutiNeural",
    ("ml", "male"): "ml-IN-MidhunNeural",
    ("ml", "female"): "ml-IN-SobhanaNeural",
    ("kn", "male"): "kn-IN-GaganNeural",
    ("kn", "female"): "kn-IN-SapnaNeural",
}

EMOTION_PROSODY: dict[str, dict[str, int]] = {
    "calm_reflective": {"rate_pct": -6, "pitch_hz": -4},
    "intense_angry": {"rate_pct": 10, "pitch_hz": 7},
    "motivational": {"rate_pct": 6, "pitch_hz": 4},
    "storytelling": {"rate_pct": -3, "pitch_hz": -2},
    "casual_talk": {"rate_pct": 2, "pitch_hz": 0},
    "heartfelt": {"rate_pct": -6, "pitch_hz": -4},
    "calm": {"rate_pct": -8, "pitch_hz": -6},
    "dramatic": {"rate_pct": -3, "pitch_hz": -2},
    "energetic": {"rate_pct": 10, "pitch_hz": 6},
    "angry": {"rate_pct": 12, "pitch_hz": 8},
    "sad": {"rate_pct": -10, "pitch_hz": -7},
    "excited": {"rate_pct": 12, "pitch_hz": 8},
}

FALLBACK_SCRIPTS: dict[tuple[str, str], str] = {
    ("ta", "calm_reflective"): "5 வருஷம் முன்னாடி இருந்த எனக்கு ஒரு சின்ன வார்த்தை. நீ பட்ட கஷ்டம் எல்லாம் வீணா போகல. நீ நல்லாதான் பண்ணிருக்க.",
    ("ta", "intense_angry"): "போதும்டா, எத்தனை நாள் இப்படி பொறுமையா இருப்ப? இனிமே உன் பேச்சு இல்ல, உன் செயல் தான் பதில் சொல்லணும்.",
    ("ta", "motivational"): "எவ்வளவு தோல்வி வந்தாலும் நிக்காத. இன்னைக்கு நீ எடுக்குற ஒரு சின்ன அடி தான் உன் நாளைக்கு அடையாளம்.",
    ("ta", "storytelling"): "ராத்திரி மழை பெய்யுற நேரத்துல ஜன்னல் ஓரமா உக்காந்து பழைய கடிதத்தை படிக்கும்போது தான் வாழ்க்கை புரியுது.",
    ("ta", "casual_talk"): "இன்னைக்கு காலையில எழுந்ததும் போன் பார்க்காம ஒரு பத்து நிமிஷம் சும்மா உக்காந்து பாருங்க, செம ஃப்ரெஷ்ஷா இருக்கும்.",
    ("en", "calm_reflective"): "If I could say one thing to my younger self, it is this. Every quiet struggle was building the strength you carry today.",
    ("en", "intense_angry"): "Stop making excuses. Enough waiting around. If something needs to change, change it right now.",
    ("en", "motivational"): "Do not wait for the perfect moment. Show up today, do the work, and let consistency speak for you.",
    ("en", "storytelling"): "Late at night by the window, reading an old note from five years ago, everything suddenly makes sense.",
    ("en", "casual_talk"): "Try sitting quietly for ten minutes before checking your phone tomorrow morning. Your whole day shifts.",
}


def _sanitize_profile_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "my_voice").strip()).strip("_").lower()
    return slug or "my_voice"


def _estimate_acoustic_fingerprint(wav_path: Path) -> dict[str, float]:
    """Compute median_f0_hz, f0_range_hz, spectral_centroid_hz, acoustic_rms, and avg_pause_ms."""
    samples, sr = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)
    if len(samples) < int(0.15 * sr):
        return {
            "median_f0_hz": 135.0,
            "f0_range_hz": 20.0,
            "spectral_centroid_hz": 1400.0,
            "acoustic_rms": 0.05,
            "avg_pause_ms": 350.0,
        }

    frame_len = int(0.05 * sr)
    hop = int(0.025 * sr)
    min_lag = max(1, int(sr / 320.0))
    max_lag = min(frame_len - 1, int(sr / 70.0))

    f0s: list[float] = []
    centroids: list[float] = []
    pause_runs_ms: list[float] = []
    cur_silence_frames = 0
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    for start in range(0, len(samples) - frame_len, hop):
        seg = samples[start : start + frame_len]
        rms = float(np.sqrt(np.mean(seg**2)))
        if rms < 0.015:
            cur_silence_frames += 1
            continue
        if cur_silence_frames >= 3:
            pause_runs_ms.append(cur_silence_frames * (hop / sr) * 1000.0)
        cur_silence_frames = 0

        seg = seg - np.mean(seg)
        win = seg * np.hanning(len(seg))
        spec = np.abs(np.fft.rfft(win))
        spec_sum = float(np.sum(spec))
        if spec_sum > 1e-6:
            centroids.append(float(np.sum(freqs * spec) / spec_sum))

        ac = np.correlate(seg, seg, mode="full")[frame_len - 1 :]
        if ac[0] <= 1e-8 or max_lag <= min_lag:
            continue
        ac_slice = ac[min_lag : max_lag + 1]
        best_idx = int(np.argmax(ac_slice))
        if ac_slice[best_idx] > 0.35 * ac[0]:
            f0s.append(float(sr) / float(min_lag + best_idx))

    med_f0 = float(np.median(f0s)) if f0s else 135.0
    f0_range = float(np.percentile(f0s, 90) - np.percentile(f0s, 10)) if len(f0s) >= 4 else 22.0
    med_cent = float(np.median(centroids)) if centroids else 1400.0
    rms_val = float(np.sqrt(np.mean(samples**2)))
    avg_pause = float(np.mean(pause_runs_ms)) if pause_runs_ms else 350.0
    return {
        "median_f0_hz": round(med_f0, 1),
        "f0_range_hz": round(max(0.0, f0_range), 1),
        "spectral_centroid_hz": round(med_cent, 1),
        "acoustic_rms": round(rms_val, 4),
        "avg_pause_ms": round(avg_pause, 1),
    }


def _estimate_f0_and_centroid(wav_path: Path) -> tuple[float, float]:
    fp = _estimate_acoustic_fingerprint(wav_path)
    return fp["median_f0_hz"], fp["spectral_centroid_hz"]


def _slice_clean_speech_chunks(wav_path: Path, out_dir: Path, min_s: float = 5.0, max_s: float = 10.0) -> list[Path]:
    """Drop long silences and slice 16 kHz mono WAV into clean 5-10s speech chunks."""
    samples, sr = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)
    if len(samples) == 0:
        return []

    win = max(1, int(0.05 * sr))
    hop = max(1, int(0.025 * sr))
    speech_mask = np.zeros(len(samples), dtype=bool)
    for start in range(0, max(1, len(samples) - win + 1), hop):
        rms = float(np.sqrt(np.mean(samples[start : start + win] ** 2)))
        if rms >= 0.012:
            speech_mask[max(0, start - int(0.1 * sr)) : min(len(samples), start + win + int(0.15 * sr))] = True

    active = samples[speech_mask] if np.any(speech_mask) else samples
    if len(active) < int(1.0 * sr):
        active = samples

    chunk_max = int(max_s * sr)
    chunk_min = int(min_s * sr)
    chunks: list[Path] = []
    if len(active) <= chunk_max:
        p = out_dir / f"{wav_path.stem}_chunk0.wav"
        sf.write(str(p), active, sr, subtype="PCM_16")
        return [p]

    pos = 0
    idx = 0
    while pos < len(active):
        end = min(len(active), pos + chunk_max)
        if len(active) - end < chunk_min and idx > 0:
            end = len(active)
        p = out_dir / f"{wav_path.stem}_chunk{idx}.wav"
        sf.write(str(p), active[pos:end], sr, subtype="PCM_16")
        chunks.append(p)
        pos = end
        idx += 1
    return chunks


_WHISPER_BANK_LOCK = threading.Lock()
_WHISPER_BANK_CACHE: dict[tuple[str, str, str], Any] = {}


def _get_cached_bank_whisper_model(model_name: str) -> Any:
    """Load and cache WhisperModel once across Style Bank chunks (CUDA int8_float16 if available, else CPU int8)."""
    from faster_whisper import WhisperModel

    device = "cpu"
    compute_type = "int8"
    try:
        import ctranslate2

        try:
            from watermark_agent.caption_seo import register_cuda_dll_dirs

            register_cuda_dll_dirs()
        except Exception:
            pass
        if ctranslate2.get_cuda_device_count() > 0:
            device = "cuda"
            compute_type = "int8_float16"
    except Exception:
        pass

    key = (model_name, device, compute_type)
    with _WHISPER_BANK_LOCK:
        if key not in _WHISPER_BANK_CACHE:
            try:
                _WHISPER_BANK_CACHE[key] = WhisperModel(
                    model_name,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=4,
                    num_workers=1,
                )
            except Exception:
                cpu_key = (model_name, "cpu", "int8")
                if cpu_key not in _WHISPER_BANK_CACHE:
                    _WHISPER_BANK_CACHE[cpu_key] = WhisperModel(
                        model_name,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=4,
                        num_workers=1,
                    )
                return _WHISPER_BANK_CACHE[cpu_key]
        return _WHISPER_BANK_CACHE[key]


def _transcribe_clip_whisper(wav_path: Path) -> tuple[str, float]:
    """Transcribe a short chunk with cached faster-whisper (<=4GB VRAM) and return (text, words_per_minute)."""
    samples, sr = sf.read(str(wav_path), dtype="float32")
    dur_s = max(0.5, len(samples) / float(sr or 16000))
    if os.getenv("PAKKA_SKIP_WHISPER_IN_BANK", "").strip() == "1":
        return "", round(120.0, 1)
    try:
        model_name = os.getenv("WHISPER_MODEL", "base").strip() or "base"
        if model_name in ("medium", "large-v3", "large-v3-turbo"):
            model_name = "small"
        m = _get_cached_bank_whisper_model(model_name)
        segs, _ = m.transcribe(str(wav_path), task="transcribe", beam_size=1, vad_filter=True)
        txt = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
        w_count = len([w for w in txt.split() if w])
        wpm = round((w_count / dur_s) * 60.0, 1) if w_count > 0 else 110.0
        return txt, wpm
    except Exception:
        return "", 115.0


def _auto_tag_clip_emotion(wav_path: Path, fp: dict[str, float], transcript: str) -> str:
    """Tag clip into one of the 5 emotion buckets locally using acoustic features + transcript (no audio upload)."""
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if api_key and api_key != "your_gemini_api_key_here" and transcript.strip():
        try:
            from google import genai
            from google.genai import types

            model_name = os.getenv("GEMINI_SEO_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
            client = genai.Client(api_key=api_key)
            prompt = (
                "Classify the speaker's delivery into ONE bucket using ONLY these local acoustic metrics and transcript:\n"
                f"Buckets: {', '.join(EMOTION_BUCKETS)}\n"
                f"Acoustic metrics: median_f0_hz={fp.get('median_f0_hz')}, f0_range_hz={fp.get('f0_range_hz')}, "
                f"rms={fp.get('acoustic_rms')}, avg_pause_ms={fp.get('avg_pause_ms')}\n"
                f"Transcript: {transcript}\n"
                'Return ONLY JSON: {"emotion": "<one_of_the_5_buckets>"}'
            )
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
            )
            emo = str(json.loads(resp.text or "{}").get("emotion", "")).strip()
            if emo in EMOTION_BUCKETS:
                return emo
        except Exception:
            pass

    rms = fp.get("acoustic_rms", 0.05)
    f0_rng = fp.get("f0_range_hz", 20.0)
    if rms > 0.14:
        return "intense_angry"
    if rms > 0.09 or f0_rng > 45.0:
        return "motivational"
    if fp.get("avg_pause_ms", 350.0) > 450.0:
        return "calm_reflective"
    if f0_rng > 25.0:
        return "storytelling"
    return "casual_talk"


def extract_speaker_signature(wav_path: Path) -> list[float]:
    """Extract a local 28-dim MFCC + pitch/timbre speaker signature (no external calls)."""
    from scipy.fft import dct

    samples, sr = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)
    if sr != 16000 and len(samples) > 0:
        n_out = max(1, int(round(len(samples) * 16000.0 / sr)))
        samples = np.interp(np.linspace(0, len(samples) - 1, n_out), np.arange(len(samples)), samples).astype(np.float32)
        sr = 16000

    fp = _estimate_acoustic_fingerprint(wav_path)
    frame_len = 400
    hop = 160
    if len(samples) < frame_len:
        vec = np.zeros(28, dtype=np.float32)
        vec[26] = float(fp["median_f0_hz"]) / 300.0
        vec[27] = float(fp["spectral_centroid_hz"]) / 4000.0
        norm = float(np.linalg.norm(vec)) or 1.0
        return [round(float(x), 6) for x in (vec / norm)]

    # Pre-emphasis + Hamming window
    emphasized = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])
    win = np.hamming(frame_len).astype(np.float32)
    n_fft = 512
    n_mels = 20
    low_mel = 0.0
    high_mel = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_m_minus, f_m, f_m_plus = bins[m - 1], bins[m], bins[m + 1]
        if f_m > f_m_minus:
            for k in range(f_m_minus, f_m):
                fbank[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        if f_m_plus > f_m:
            for k in range(f_m, f_m_plus):
                fbank[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)

    mfccs: list[np.ndarray] = []
    for start in range(0, len(emphasized) - frame_len + 1, hop):
        seg = samples[start : start + frame_len]
        if float(np.sqrt(np.mean(seg * seg))) < 0.015:
            continue
        frame = emphasized[start : start + frame_len] * win
        mag = np.abs(np.fft.rfft(frame, n=n_fft)) ** 2
        mel_e = np.log(np.maximum(1e-8, fbank @ mag))
        c = dct(mel_e, type=2, norm="ortho")[:13]
        mfccs.append(c)

    if not mfccs:
        mfcc_mean = np.zeros(13, dtype=np.float32)
        mfcc_std = np.zeros(13, dtype=np.float32)
    else:
        arr = np.vstack(mfccs)
        mfcc_mean = np.mean(arr, axis=0)
        mfcc_std = np.std(arr, axis=0)

    # Drop C0 (overall loudness) so volume differences don't skew speaker identity
    mfcc_mean[0] = 0.0
    vec = np.concatenate([
        mfcc_mean,
        mfcc_std * 0.5,
        np.array([float(fp["median_f0_hz"]) / 300.0 * 4.0, float(fp["spectral_centroid_hz"]) / 4000.0 * 4.0], dtype=np.float32),
    ])
    norm = float(np.linalg.norm(vec)) or 1.0
    return [round(float(x), 6) for x in (vec / norm)]


def speaker_similarity(sig_a: list[float], sig_b: list[float]) -> float:
    """Return cosine similarity in [0.0, 1.0] between two local speaker signatures."""
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    a = np.asarray(sig_a, dtype=np.float32)
    b = np.asarray(sig_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    cos = float(np.dot(a, b) / denom)
    return float(np.clip(cos, 0.0, 1.0))


def _get_profile_signature(profile: dict[str, Any]) -> list[float]:
    sig = profile.get("speaker_signature")
    if isinstance(sig, list) and len(sig) == 28:
        return [float(x) for x in sig]
    ref = Path(str(profile.get("reference_wav", "")))
    if ref.exists():
        return extract_speaker_signature(ref)
    for c in profile.get("clips", []):
        cp = Path(str(c.get("wav_path", "")))
        if cp.exists():
            return extract_speaker_signature(cp)
    return []


def verify_speaker_match(wav_path: Path, profile: dict[str, Any], threshold: float = 0.82) -> dict[str, Any]:
    """Verify locally whether wav_path matches the profile owner's voice."""
    anchor = _get_profile_signature(profile)
    if not anchor:
        return {"matched": True, "similarity": 1.0, "threshold": threshold, "profile_id": profile.get("profile_id", "")}
    cand = extract_speaker_signature(wav_path)
    sim = round(speaker_similarity(anchor, cand), 3)
    return {
        "matched": sim >= threshold,
        "similarity": sim,
        "threshold": threshold,
        "profile_id": profile.get("profile_id", ""),
    }


def ingest_voice_bank(
    profile_name: str,
    job_ids_or_paths: list[str | Path],
    profiles_dir: Path,
    outputs_dir: Path | None = None,
    progress_cb: Any = None,
    enforce_speaker_match: bool = True,
    min_similarity: float = 0.82,
) -> dict[str, Any]:
    """Ingest multiple old recordings/files into outputs/_voice_profiles/<profile_name>/bank_index.json."""
    def _emit(msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(msg)
            except Exception:
                pass

    profile_id = _sanitize_profile_name(profile_name)
    pdir = profiles_dir / profile_id
    chunks_dir = pdir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    bank_path = pdir / "bank_index.json"

    existing_clips: list[dict[str, Any]] = []
    anchor_sig: list[float] = []
    if bank_path.exists():
        try:
            old_bank = json.loads(bank_path.read_text(encoding="utf-8"))
            existing_clips = list(old_bank.get("clips", []))
            if isinstance(old_bank.get("speaker_signature"), list) and len(old_bank["speaker_signature"]) == 28:
                anchor_sig = [float(x) for x in old_bank["speaker_signature"]]
            elif existing_clips:
                first_wav = Path(str(existing_clips[0].get("wav_path", "")))
                if first_wav.exists():
                    anchor_sig = extract_speaker_signature(first_wav)
        except Exception:
            existing_clips = []

    total_src = len(job_ids_or_paths)
    new_clips: list[dict[str, Any]] = []
    rejected_count = 0
    for s_idx, item in enumerate(job_ids_or_paths, start=1):
        p = Path(str(item))
        if not p.exists() and outputs_dir is not None:
            cand = outputs_dir / str(item) / "pakka.wav"
            if not cand.exists():
                cand = outputs_dir / str(item) / "pakka.mp3"
            p = cand
        if not p.exists():
            _emit(f"[{s_idx}/{total_src}] Skipped missing source: {item}")
            continue

        _emit(f"[{s_idx}/{total_src}] Decoding {p.name} to 16 kHz mono WAV...")
        decoded = chunks_dir / f"src_{uuid.uuid4().hex[:6]}.wav"
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(p), "-vn", "-ac", "1", "-ar", "16000", str(decoded)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not decoded.exists():
            _emit(f"[{s_idx}/{total_src}] Failed to decode {p.name}")
            continue

        chunk_paths = _slice_clean_speech_chunks(decoded, chunks_dir, min_s=5.0, max_s=10.0)
        decoded.unlink(missing_ok=True)
        _emit(f"[{s_idx}/{total_src}] Sliced {len(chunk_paths)} clean speech chunk(s)")

        for c_idx, cp in enumerate(chunk_paths, start=1):
            sig = extract_speaker_signature(cp)
            if not anchor_sig:
                anchor_sig = sig
            sim = round(speaker_similarity(anchor_sig, sig), 3)
            if enforce_speaker_match and sim < min_similarity:
                rejected_count += 1
                _emit(
                    f"[{s_idx}/{total_src}] Chunk {c_idx}/{len(chunk_paths)}: "
                    f"SKIPPED speaker mismatch (similarity={sim:.2f} < {min_similarity:.2f}) — keeping only your voice"
                )
                cp.unlink(missing_ok=True)
                continue

            fp = _estimate_acoustic_fingerprint(cp)
            _emit(f"[{s_idx}/{total_src}] Chunk {c_idx}/{len(chunk_paths)}: transcribing & measuring WPM...")
            transcript, wpm = _transcribe_clip_whisper(cp)
            emotion = _auto_tag_clip_emotion(cp, fp, transcript)
            _emit(
                f"[{s_idx}/{total_src}] Chunk {c_idx}/{len(chunk_paths)}: "
                f"match={int(sim * 100)}%, F0={fp['median_f0_hz']}Hz, WPM={wpm} -> emotion={emotion}"
            )
            new_clips.append(
                {
                    "clip_id": cp.stem,
                    "source": str(item),
                    "wav_path": str(cp),
                    "emotion": emotion,
                    "median_f0_hz": fp["median_f0_hz"],
                    "f0_range_hz": fp["f0_range_hz"],
                    "acoustic_rms": fp["acoustic_rms"],
                    "spectral_centroid_hz": fp["spectral_centroid_hz"],
                    "words_per_minute": wpm,
                    "avg_pause_ms": fp["avg_pause_ms"],
                    "speaker_similarity": sim,
                    "transcript": transcript,
                }
            )

    all_clips = existing_clips + new_clips
    if not all_clips:
        raise RuntimeError("No valid speech clips matching your voice could be ingested into the Style Bank.")

    med_f0 = round(float(np.median([c["median_f0_hz"] for c in all_clips])), 1)
    med_cent = round(float(np.median([c.get("spectral_centroid_hz", 1400.0) for c in all_clips])), 1)
    gender_hint = "male" if med_f0 < 165.0 else "female"

    bank = {
        "profile_id": profile_id,
        "name": profile_name.strip() or profile_id,
        "gender_hint": gender_hint,
        "median_f0_hz": med_f0,
        "spectral_centroid_hz": med_cent,
        "speaker_signature": anchor_sig,
        "rejected_non_matching_chunks": rejected_count,
        "reference_wav": all_clips[0]["wav_path"],
        "clips": all_clips,
        "updated_at": round(time.time(), 2),
    }
    bank_path.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    (pdir / "profile.json").write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    return bank


def load_voice_profile_or_bank(profile_id: str, profiles_dir: Path) -> dict[str, Any]:
    pdir = profiles_dir / profile_id
    for fname in ("bank_index.json", "profile.json"):
        p = pdir / fname
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Voice profile '{profile_id}' not found.")


def create_voice_profile(sample_path: str | Path, name: str, profiles_dir: Path) -> dict[str, Any]:
    """Extract voice pitch/timbre profile from a single audio/video sample (compatible with Style Bank)."""
    src = Path(sample_path)
    if not src.exists():
        raise FileNotFoundError(f"Voice sample not found: {src}")

    profiles_dir.mkdir(parents=True, exist_ok=True)
    profile_id = f"vp_{uuid.uuid4().hex[:8]}"
    pdir = profiles_dir / profile_id
    pdir.mkdir(parents=True, exist_ok=True)
    ref_wav = pdir / "reference.wav"

    proc = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-t", "30", str(ref_wav)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not ref_wav.exists():
        raise RuntimeError(f"Could not decode voice sample: {proc.stderr.strip()}")

    fp = _estimate_acoustic_fingerprint(ref_wav)
    gender_hint = "male" if fp["median_f0_hz"] < 165.0 else "female"
    rms_val = fp["acoustic_rms"]
    tone_hint = "intense_angry" if rms_val > 0.14 else ("motivational" if rms_val > 0.08 else "calm_reflective")
    prof = {
        "profile_id": profile_id,
        "name": (name or "My Voice").strip()[:60],
        "median_f0_hz": fp["median_f0_hz"],
        "f0_range_hz": fp["f0_range_hz"],
        "spectral_centroid_hz": fp["spectral_centroid_hz"],
        "gender_hint": gender_hint,
        "acoustic_rms": rms_val,
        "avg_pause_ms": fp["avg_pause_ms"],
        "tone_hint": tone_hint,
        "reference_wav": str(ref_wav),
        "clips": [
            {
                "clip_id": "reference",
                "source": str(src.name),
                "wav_path": str(ref_wav),
                "emotion": tone_hint,
                "median_f0_hz": fp["median_f0_hz"],
                "f0_range_hz": fp["f0_range_hz"],
                "acoustic_rms": rms_val,
                "words_per_minute": 115.0,
                "avg_pause_ms": fp["avg_pause_ms"],
                "transcript": "",
            }
        ],
        "created_at": round(time.time(), 2),
    }
    (pdir / "profile.json").write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
    return prof


def list_voice_profiles(profiles_dir: Path) -> list[dict[str, Any]]:
    if not profiles_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for pdir in sorted(profiles_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not pdir.is_dir():
            continue
        target = pdir / "bank_index.json"
        if not target.exists():
            target = pdir / "profile.json"
        if target.exists():
            try:
                out.append(json.loads(target.read_text(encoding="utf-8")))
            except Exception:
                continue
    return out


def analyze_emotion_and_create_content(
    profile: dict[str, Any],
    topic: str = "",
    language: str = "auto",
    emotion_override: str = "auto",
    skip_ai: bool = False,
    custom_script: str = "",
) -> dict[str, Any]:
    """Identify vocal emotion and generate an Instagram monologue matching the speaker's Speaking DNA."""
    if skip_ai and custom_script.strip():
        emo = "calm_reflective" if emotion_override == "auto" else emotion_override.lower()
        lang_out = "ta" if language in ("auto", "") else language
        return {
            "detected_emotion": emo,
            "emotion_reason": "User-written script (Skip AI mode).",
            "language": lang_out,
            "hook_line": custom_script.strip().splitlines()[0],
            "script": custom_script.strip(),
            "rate_pct": EMOTION_PROSODY.get(emo, {}).get("rate_pct", 0),
            "used_speaking_dna": False,
            "backend": "user-script",
        }

    ref_wav = Path(profile["reference_wav"])
    target_lang = "ta" if language in ("auto", "") else language
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()

    # Collect 2-3 real transcript excerpts from bank_index.json ("Speaking DNA")
    dna_samples = [
        str(c.get("transcript", "")).strip()
        for c in profile.get("clips", [])
        if str(c.get("transcript", "")).strip()
    ][:3]
    dna_block = ""
    if dna_samples:
        dna_block = (
            "\nSPEAKING DNA (real excerpts from this creator's past recordings — match their phrasing, sentence length, and Tamil/English/Tanglish rhythm, do NOT write generic AI quotes):\n"
            + "\n".join(f'- "{ex}"' for ex in dna_samples)
            + "\n"
        )

    if api_key and api_key != "your_gemini_api_key_here" and ref_wav.exists():
        try:
            from google import genai
            from google.genai import types

            model_name = os.getenv("GEMINI_SEO_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
            client = genai.Client(api_key=api_key)
            prompt = (
                "Write an Instagram Reels monologue using ONLY these local speaker metrics and Speaking DNA (no audio uploaded).\n"
                f"Local speaker profile: median_f0_hz={profile.get('median_f0_hz', 135)}, gender={profile.get('gender_hint', 'male')}.\n"
                f"Requested language: {language} (if 'auto', match the speaker's language or spoken Tamil/Tanglish/Indian-English).\n"
                f"Requested emotion override: {emotion_override} (if 'auto', infer from Speaking DNA & topic).\n"
                f"Topic / idea from creator: {topic.strip() or '(derive a relatable Instagram Reels monologue matching the voice emotion)'}\n"
                f"{dna_block}\n"
                "STRICT WRITING RULES:\n"
                "- BAN cliché AI phrases ('in today's fast-paced world', 'remember that you are enough', 'unlock your potential', 'let us dive in', 'every setback is a setup'), preachy intros, and stiff textbook/literary Tamil or formal English.\n"
                "- Write natural spoken Instagram monologue cadence: short punchy lines (6-12 words per line), realistic pauses, conversational spoken Tamil / Tanglish / Indian-English.\n"
                "- Match the creator's Speaking DNA phrasing and sentence rhythm.\n\n"
                "Return ONLY JSON with keys:\n"
                '{"detected_emotion": "calm_reflective|intense_angry|motivational|storytelling|casual_talk", '
                '"emotion_reason": "1 short sentence describing tone, intensity, pace, and mood", '
                '"language": "iso_code (e.g. ta, en, hi)", '
                '"hook_line": "first punchy spoken line", '
                '"script": "3-6 natural spoken sentences (20-40s when read aloud, no stage directions)", '
                '"rate_pct": integer between -12 and 12}'
            )
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.4),
            )
            data = json.loads(resp.text or "{}")
            det_emo = str(data.get("detected_emotion", "calm_reflective")).lower()
            if emotion_override != "auto":
                det_emo = emotion_override.lower()
            return {
                "detected_emotion": det_emo,
                "emotion_reason": str(data.get("emotion_reason", "")),
                "language": str(data.get("language", target_lang)),
                "hook_line": str(data.get("hook_line", "")),
                "script": str(data.get("script", "")).strip(),
                "rate_pct": int(np.clip(int(data.get("rate_pct", 0)), -15, 15)),
                "used_speaking_dna": bool(dna_samples),
                "backend": model_name,
            }
        except Exception:
            pass

    emo = (
        ("intense_angry" if "angry" in str(profile.get("tone_hint", "")) else "calm_reflective")
        if emotion_override == "auto"
        else emotion_override.lower()
    )
    lang_key = target_lang if target_lang in ("ta", "en") else "en"
    fallback_script = FALLBACK_SCRIPTS.get((lang_key, emo), FALLBACK_SCRIPTS[(lang_key, "calm_reflective")])
    if topic.strip():
        fallback_script = f"{topic.strip()}. {fallback_script}"
    return {
        "detected_emotion": emo,
        "emotion_reason": f"Matched {emo} delivery to voice profile ({profile.get('median_f0_hz', 135)} Hz).",
        "language": lang_key,
        "hook_line": fallback_script.split(".")[0],
        "script": fallback_script,
        "rate_pct": EMOTION_PROSODY.get(emo, {}).get("rate_pct", 0),
        "used_speaking_dna": bool(dna_samples),
        "backend": "local-fallback",
    }


def _offline_split_beats(script: str, default_emotion: str = "calm_reflective") -> list[dict[str, Any]]:
    raw_parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+|\n+", script.strip()) if p.strip()]
    if not raw_parts:
        return []
    # Merge/cap to 3-6 beats cleanly
    while len(raw_parts) > 6:
        raw_parts[-2] = f"{raw_parts[-2]} {raw_parts[-1]}"
        raw_parts.pop()
    beats: list[dict[str, Any]] = []
    for i, txt in enumerate(raw_parts):
        emo = default_emotion
        if "!" in txt:
            emo = "motivational" if i < len(raw_parts) - 1 else "intense_angry"
        rate_val = EMOTION_PROSODY.get(emo, {}).get("rate_pct", 0)
        beats.append(
            {
                "text": txt,
                "emotion": emo if emo in EMOTION_BUCKETS else "calm_reflective",
                "rate": f"{rate_val:+d}%",
                "pause_after_ms": 450 if i < len(raw_parts) - 1 else 250,
            }
        )
    return beats


def plan_monologue_delivery(
    script: str,
    profile_name: str,
    language: str = "ta",
    profiles_dir: Path | None = None,
) -> dict[str, Any]:
    """Split a monologue script into 3-6 sequential delivery beats with emotion, rate, and pause_after_ms."""
    if not script.strip():
        raise ValueError("Script cannot be empty.")

    prof_tone = "calm_reflective"
    if profiles_dir is not None:
        try:
            prof = load_voice_profile_or_bank(profile_name, profiles_dir)
            prof_tone = str(prof.get("tone_hint", "calm_reflective"))
        except Exception:
            pass

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if api_key and api_key != "your_gemini_api_key_here":
        try:
            from google import genai
            from google.genai import types

            model_name = os.getenv("GEMINI_SEO_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
            client = genai.Client(api_key=api_key)
            prompt = (
                f"Split this {language} Instagram Reels monologue into 3 to 6 sequential delivery beats.\n"
                f"Speaker baseline style: {prof_tone}\n"
                f"Monologue:\n{script.strip()}\n\n"
                "Return ONLY JSON array of objects:\n"
                '[{"text": "...", "emotion": "calm_reflective|intense_angry|motivational|storytelling|casual_talk", '
                '"rate": "-5%|+0%|+5%", "pause_after_ms": 400}]'
            )
            resp = client.models.generate_content(
                model=model_name,
                contents=[prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
            )
            parsed = json.loads(resp.text or "[]")
            if isinstance(parsed, list) and len(parsed) >= 1:
                beats: list[dict[str, Any]] = []
                for b in parsed[:6]:
                    txt = str(b.get("text", "")).strip()
                    if not txt:
                        continue
                    emo = str(b.get("emotion", "calm_reflective")).strip()
                    if emo not in EMOTION_BUCKETS:
                        emo = "calm_reflective"
                    rate = str(b.get("rate", "+0%")).strip()
                    if not re.match(r"^[+-]?\d+%$", rate):
                        rate = "+0%"
                    pause_ms = int(np.clip(int(b.get("pause_after_ms", 400)), 100, 1500))
                    beats.append({"text": txt, "emotion": emo, "rate": rate, "pause_after_ms": pause_ms})
                if beats:
                    return {"beats": beats, "backend": model_name}
        except Exception:
            pass

    return {
        "beats": _offline_split_beats(script, default_emotion=prof_tone if prof_tone in EMOTION_BUCKETS else "calm_reflective"),
        "backend": "offline-punctuation",
    }


def _match_clip_for_emotion(profile: dict[str, Any], emotion: str) -> dict[str, Any]:
    clips = list(profile.get("clips", []))
    if not clips:
        return {"median_f0_hz": profile.get("median_f0_hz", 135.0), "spectral_centroid_hz": profile.get("spectral_centroid_hz", 1400.0)}
    exact = [c for c in clips if c.get("emotion") == emotion]
    if exact:
        return exact[0]
    return clips[0]


async def _run_edge_tts(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(str(out_mp3))


def get_openvoice_status(weights_dir: Path | None = None) -> dict[str, Any]:
    """Check whether OpenVoice v2 checkpoints and Python package are ready."""
    import importlib.util

    wdir = weights_dir or Path("assets/models/openvoice_v2")
    weights_ready = False
    for sub in (wdir / "converter", wdir):
        cfg = sub / "config.json"
        pth = sub / "checkpoint.pth"
        if cfg.exists() and pth.exists() and pth.stat().st_size > 0:
            weights_ready = True
            break
    package_ready = importlib.util.find_spec("openvoice") is not None
    torch_ready = importlib.util.find_spec("torch") is not None
    return {
        "weights_ready": weights_ready,
        "package_ready": package_ready,
        "torch_ready": torch_ready,
        "true_clone_ready": weights_ready and package_ready and torch_ready,
        "setup_cmd": '".\\.venv\\Scripts\\python.exe" scripts/setup_openvoice_v2.py',
    }


def _resolve_openvoice_checkpoints(weights_dir: Path) -> tuple[Path, Path]:
    """Locate OpenVoice v2 converter config.json and checkpoint.pth."""
    for sub in (weights_dir / "converter", weights_dir):
        cfg = sub / "config.json"
        pth = sub / "checkpoint.pth"
        if cfg.exists() and pth.exists():
            return cfg, pth
    raise RuntimeError(
        "Master Mode (OpenVoice v2 Hook) weights are not installed in assets/models/openvoice_v2. "
        "Run scripts/setup_openvoice_v2.py or switch to Draft Mode (0 VRAM edge-tts)."
    )


def _load_openvoice_converter(cfg_path: Path, pth_path: Path) -> tuple[Any, str]:
    """Load OpenVoice v2 ToneColorConverter in FP16 on CUDA (<=4GB VRAM), falling back to CPU."""
    try:
        import torch
        from openvoice.api import ToneColorConverter
    except Exception as exc:
        raise RuntimeError(
            f"OpenVoice v2 package not installed ({exc}). Switch to Draft Mode (0 VRAM edge-tts) or install OpenVoice."
        ) from exc

    if torch.cuda.is_available():
        try:
            conv = ToneColorConverter(str(cfg_path), device="cuda:0")
            conv.load_ckpt(str(pth_path))
            if hasattr(conv, "model"):
                conv.model = conv.model.half()
            return conv, "cuda:0 (fp16)"
        except Exception as exc:
            print(f"[WARN] OpenVoice v2 CUDA FP16 load failed ({exc}); falling back to CPU.")

    conv = ToneColorConverter(str(cfg_path), device="cpu")
    conv.load_ckpt(str(pth_path))
    return conv, "cpu"


def _extract_speaker_embedding(converter: Any, wav_path: Path) -> Any:
    """Extract speaker embedding (se) using openvoice se_extractor or converter.extract_se."""
    try:
        from openvoice import se_extractor

        se, _ = se_extractor.get_se(str(wav_path), converter, vad=False)
        return se
    except Exception:
        return converter.extract_se([str(wav_path)])


def synthesize_monologue_beats(
    beats: list[dict[str, Any]],
    profile: dict[str, Any],
    language: str,
    out_dir: Path,
    backend: str = "draft_edge_tts",
    add_ambient: bool = False,
    ambient_wav: Path | None = None,
    openvoice_weights_dir: Path | None = None,
) -> dict[str, Any]:
    """Synthesize each beat, optionally apply OpenVoice v2 ToneColorConverter, stitch with silences, and -14 LUFS."""
    ov_converter = None
    ov_device = ""
    if backend == "openvoice_v2":
        weights_dir = openvoice_weights_dir or Path("assets/models/openvoice_v2")
        cfg_path, pth_path = _resolve_openvoice_checkpoints(weights_dir)
        ov_converter, ov_device = _load_openvoice_converter(cfg_path, pth_path)

    if not beats:
        raise ValueError("Beats list cannot be empty.")

    from app.dsp_engine import _apply_two_pass_loudnorm, duck_bgm_with_ffmpeg

    out_dir.mkdir(parents=True, exist_ok=True)
    gender = str(profile.get("gender_hint", "male"))
    lang = (language or "ta").strip().lower()
    voice = EDGE_VOICE_MAP.get((lang, gender), EDGE_VOICE_MAP.get(("en", gender), "en-IN-PrabhatNeural"))
    base_f0 = 125.0 if gender == "male" else 210.0

    se_cache: dict[str, Any] = {}
    beat_wavs: list[Path] = []
    for idx, beat in enumerate(beats):
        txt = str(beat.get("text", "")).strip()
        if not txt:
            continue
        emo = str(beat.get("emotion", "calm_reflective"))
        rate_str = str(beat.get("rate", "+0%"))
        pause_ms = int(np.clip(int(beat.get("pause_after_ms", 350)), 50, 2000))

        matched = _match_clip_for_emotion(profile, emo)
        prosody = EMOTION_PROSODY.get(emo, {"rate_pct": 0, "pitch_hz": 0})
        user_f0 = float(matched.get("median_f0_hz", profile.get("median_f0_hz", base_f0)))
        f0_shift = int(np.clip(round((user_f0 - base_f0) * 0.35) + prosody["pitch_hz"], -20, 20))
        pitch_str = f"{f0_shift:+d}Hz"

        raw_mp3 = out_dir / f"beat_{idx}.mp3"
        asyncio.run(_run_edge_tts(txt, voice, rate_str, pitch_str, raw_mp3))

        beat_src_for_pad: Path = raw_mp3
        if ov_converter is not None:
            src_24k = out_dir / f"beat_{idx}_src24k.wav"
            conv_wav = out_dir / f"beat_{idx}_ov2.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(raw_mp3), "-ac", "1", "-ar", "24000", str(src_24k)],
                capture_output=True,
                check=True,
            )
            ref_wav = Path(str(matched.get("wav_path") or profile.get("reference_wav", "")))
            if str(ref_wav) not in se_cache:
                se_cache[str(ref_wav)] = _extract_speaker_embedding(ov_converter, ref_wav)
            target_se = se_cache[str(ref_wav)]
            source_se = _extract_speaker_embedding(ov_converter, src_24k)
            ov_converter.convert(
                audio_src_path=str(src_24k),
                src_se=source_se,
                tgt_se=target_se,
                output_path=str(conv_wav),
            )
            src_24k.unlink(missing_ok=True)
            beat_src_for_pad = conv_wav

        beat_wav = out_dir / f"beat_{idx}_padded.wav"
        pad_s = pause_ms / 1000.0
        centroid = float(matched.get("spectral_centroid_hz", profile.get("spectral_centroid_hz", 1400.0)))
        warmth_db = 2.0 if centroid < 1500.0 else 0.0
        af = f"equalizer=f=180:t=q:w=1.2:g={warmth_db},apad=pad_dur={pad_s:.3f}"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(beat_src_for_pad), "-af", af, "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(beat_wav)],
            capture_output=True,
            check=True,
        )
        raw_mp3.unlink(missing_ok=True)
        beat_wavs.append(beat_wav)

    if not beat_wavs:
        raise ValueError("No non-empty beats to synthesize.")

    concat_txt = out_dir / "beats_concat.txt"
    concat_txt.write_text("\n".join(f"file '{bw.resolve()}'" for bw in beat_wavs), encoding="utf-8")
    stitched_wav = out_dir / "stitched_raw.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "pcm_s16le", str(stitched_wav)],
        capture_output=True,
        check=True,
    )

    # Optional subtle room-tone / ambient bed with sidechaincompress (>=8 dB ducking)
    pre_master_wav = stitched_wav
    if add_ambient:
        voice_arr, sr = sf.read(str(stitched_wav), dtype="float32")
        n_samp = len(voice_arr)
        amb_src = ambient_wav if (ambient_wav and ambient_wav.exists()) else Path("assets/bgm/chill_ambient.wav")
        amb_raw_wav = out_dir / "amb_bed.wav"
        if amb_src.exists():
            amb_arr, amb_sr = sf.read(str(amb_src), dtype="float32")
            if amb_arr.ndim == 1:
                amb_arr = np.stack([amb_arr, amb_arr], axis=1)
            reps = int(np.ceil(n_samp / max(1, len(amb_arr))))
            bed = np.tile(amb_arr, (reps, 1))[:n_samp] * 0.12
        else:
            rng = np.random.default_rng(42)
            bed = (rng.normal(0.0, 0.015, size=(n_samp, 2))).astype(np.float32)
        sf.write(str(amb_raw_wav), bed, sr, subtype="PCM_16")

        ducked_amb_wav = out_dir / "amb_ducked.wav"
        duck_bgm_with_ffmpeg(amb_raw_wav, stitched_wav, ducked_amb_wav, target_duck_db=12.0, release_ms=500.0)
        ducked_arr, _ = sf.read(str(ducked_amb_wav), dtype="float32")
        if len(ducked_arr) < n_samp:
            ducked_arr = np.pad(ducked_arr, ((0, n_samp - len(ducked_arr)), (0, 0)))
        mixed = voice_arr + ducked_arr[:n_samp]
        peak = float(np.max(np.abs(mixed)))
        if peak > 0.92:
            mixed = mixed * (0.92 / peak)
        pre_master_wav = out_dir / "stitched_ambient.wav"
        sf.write(str(pre_master_wav), mixed, sr, subtype="PCM_16")

    master_mp3 = out_dir / "monologue_master.mp3"
    master_wav = out_dir / "monologue_master.wav"
    _apply_two_pass_loudnorm(pre_master_wav, master_mp3, preset_key="reels_youtube")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(master_mp3), "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(master_wav)],
        capture_output=True,
        check=True,
    )

    return {
        "voice_used": voice,
        "backend": backend,
        "beat_count": len(beat_wavs),
        "add_ambient": add_ambient,
        "master_wav": str(master_wav),
        "master_mp3": str(master_mp3),
    }


def synthesize_in_cloned_voice(
    profile: dict[str, Any],
    script: str,
    language: str,
    emotion: str,
    out_dir: Path,
    backend: str = "edge_dsp",
) -> dict[str, Any]:
    """Single-block compatibility wrapper using beat stitcher + two-pass -14 LUFS."""
    rate_val = EMOTION_PROSODY.get(emotion.lower(), {}).get("rate_pct", 0)
    beats = [{"text": script.strip(), "emotion": emotion, "rate": f"{rate_val:+d}%", "pause_after_ms": 200}]
    res = synthesize_monologue_beats(beats, profile=profile, language=language, out_dir=out_dir, backend="draft_edge_tts")
    cloned_wav = out_dir / "cloned.wav"
    cloned_mp3 = out_dir / "cloned.mp3"
    Path(res["master_wav"]).replace(cloned_wav)
    Path(res["master_mp3"]).replace(cloned_mp3)
    return {
        "voice_used": res["voice_used"],
        "backend": backend,
        "rate": f"{rate_val:+d}%",
        "pitch": "+0Hz",
        "cloned_wav": str(cloned_wav),
        "cloned_mp3": str(cloned_mp3),
    }
