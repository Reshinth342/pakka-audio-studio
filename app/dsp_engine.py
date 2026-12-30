"""Audio enhancement, per-segment DSP effects, SFX placement, BGM ducking, and mastering."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import noisereduce as nr
import numpy as np
import soundfile as sf
from pedalboard import (
    Compressor,
    Delay,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    Limiter,
    LowShelfFilter,
    LowpassFilter,
    NoiseGate,
    PeakFilter,
    Pedalboard,
    Reverb,
)

from app.analyzer import AudioPlan
from app.config import PLATFORM_EXPORT_PRESETS
from app.assets_gen import resolve_asset_path
from app.config import BGM_DIR, LOUDNORM_PRESETS, SAMPLE_RATE, SCRIPT_PRESETS, SFX_DIR


def convert_to_wav(input_path: Path, output_wav: Path, sr: int = SAMPLE_RATE) -> Path:
    """Decode any audio/video file (m4a, mp3, mp4, webm, ogg, wav) to 44.1kHz stereo WAV via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(sr),
        "-sample_fmt",
        "s16",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg decode failed: {proc.stderr.strip()}")
    return output_wav


def _load_stereo(path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != target_sr:
        # Simple linear resample fallback if an asset has a different sample rate
        ratio = target_sr / sr
        n_out = int(len(data) * ratio)
        x_old = np.linspace(0.0, 1.0, len(data))
        x_new = np.linspace(0.0, 1.0, n_out)
        data = np.stack(
            [np.interp(x_new, x_old, data[:, 0]), np.interp(x_new, x_old, data[:, 1])],
            axis=1,
        ).astype(np.float32)
    return data


def get_loudnorm_filter(preset_key: str = "reels_youtube") -> str:
    p = LOUDNORM_PRESETS.get(preset_key, LOUDNORM_PRESETS["reels_youtube"])
    return f"loudnorm=I={p['i']}:TP={p['tp']}:LRA={p['lra']}"


def measure_ebur128_lufs(audio_path: Path) -> float:
    """Measure integrated loudness (I, LUFS) via FFmpeg ebur128 filter."""
    proc = subprocess.run(
        ["ffmpeg", "-i", str(audio_path), "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    matches = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", proc.stderr)
    if not matches:
        raise RuntimeError(f"Could not parse ebur128 LUFS from ffmpeg output: {proc.stderr[-300:]}")
    return float(matches[-1])


def compute_audio_quality_metrics(audio_path: Path) -> dict[str, Any]:
    """Compute local objective audio quality metrics (LUFS, peak dBFS, RMS dBFS, crest factor, clipping)."""
    samples, sr = sf.read(str(audio_path), dtype="float32")
    dur_s = round(len(samples) / float(sr or SAMPLE_RATE), 2)
    peak_lin = float(np.max(np.abs(samples))) if len(samples) else 0.0
    rms_lin = float(np.sqrt(np.mean(samples**2))) if len(samples) else 0.0
    peak_dbfs = round(20.0 * np.log10(max(peak_lin, 1e-8)), 2)
    rms_dbfs = round(20.0 * np.log10(max(rms_lin, 1e-8)), 2)
    crest_db = round(max(0.0, peak_dbfs - rms_dbfs), 2)
    clipped = int(np.sum(np.abs(samples) >= 0.999)) if len(samples) else 0

    lufs: float | None = None
    if peak_lin > 1e-5:
        try:
            lufs = round(measure_ebur128_lufs(audio_path), 2)
        except Exception:
            lufs = None

    return {
        "duration_s": dur_s,
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "crest_factor_db": crest_db,
        "clipped_samples": clipped,
        "integrated_lufs": lufs,
    }


def _apply_two_pass_loudnorm(in_wav: Path, out_mp3: Path, preset_key: str = "reels_youtube") -> None:
    """Apply two-pass linear FFmpeg loudnorm so output lands within ±1 LU of target."""
    p = LOUDNORM_PRESETS.get(preset_key, LOUDNORM_PRESETS["reels_youtube"])
    base = f"loudnorm=I={p['i']}:TP={p['tp']}:LRA={p['lra']}"

    p1 = subprocess.run(
        ["ffmpeg", "-y", "-i", str(in_wav), "-af", f"{base}:print_format=json", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.DOTALL)
    if m:
        stats = json.loads(m.group(0))
        if str(stats.get("input_i", "")).strip() == "-inf":
            ln_p2 = base
        else:
            ln_p2 = (
                f"{base}:measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}:linear=true"
            )
    else:
        ln_p2 = base

    p2 = subprocess.run(
        ["ffmpeg", "-y", "-i", str(in_wav), "-af", ln_p2, "-c:a", "libmp3lame", "-b:a", "320k", str(out_mp3)],
        capture_output=True,
        text=True,
    )
    if p2.returncode != 0:
        raise RuntimeError(f"FFmpeg two-pass loudnorm failed: {p2.stderr.strip()}")


def duck_bgm_with_ffmpeg(
    bgm_wav: Path,
    voice_wav: Path,
    out_wav: Path,
    threshold: float = 0.015,
    ratio: float = 10.0,
    attack_ms: float = 20.0,
    release_ms: float = 500.0,
    target_duck_db: float = 12.0,
) -> Path:
    """Duck BGM under active voice using FFmpeg sidechaincompress (~12 dB default, configurable 6-15 dB)."""
    clamped_db = max(6.0, min(15.0, float(target_duck_db)))
    dry_floor = 10.0 ** (-clamped_db / 20.0)
    mix_val = round(max(0.45, min(0.92, 1.0 - dry_floor * 0.90)), 4)
    filt = f"[0:a][1:a]sidechaincompress=threshold={threshold}:ratio={ratio}:attack={attack_ms}:release={release_ms}:makeup=1:mix={mix_val}[out]"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(bgm_wav),
            "-i",
            str(voice_wav),
            "-filter_complex",
            filt,
            "-map",
            "[out]",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg sidechaincompress failed: {proc.stderr.strip()}")
    return out_wav


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _bgm_percent_to_db(bgm_percent: float) -> float:
    """Map intuitive 0-100% BGM slider to dB (-34 dB at 1% to -10 dB at 100%)."""
    pct = float(np.clip(bgm_percent, 0.0, 100.0))
    if pct <= 0.5:
        return -90.0
    return -34.0 + (pct / 100.0) * 24.0


def enhance_voice(
    stereo: np.ndarray,
    script_style: str = "storytelling",
    sr: int = SAMPLE_RATE,
    mix_settings: dict | None = None,
) -> np.ndarray:
    """Apply studio voice enhancement with user-friendly toggles (enhance, noise clean, clarity, grace)."""
    cfg = mix_settings or {}
    if not cfg.get("voice_enhance", True):
        return stereo.astype(np.float32)

    preset = SCRIPT_PRESETS.get(script_style, SCRIPT_PRESETS["storytelling"])
    base_presence = float(preset["voice_presence_db"])
    comp_ratio = float(preset["compression_ratio"])

    clarity_map = {"natural": 0.0, "crisp": base_presence, "punchy": base_presence + 2.0}
    presence_db = clarity_map.get(str(cfg.get("voice_clarity", "crisp")), base_presence)

    nr_mode = str(cfg.get("noise_reduction", "strong"))
    if nr_mode == "off":
        cleaned = stereo.astype(np.float32)
    else:
        mono = np.mean(stereo, axis=1)
        try:
            from pyrnnoise import RNNoise

            denoiser = RNNoise(sample_rate=sr)
            mono_i16 = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16)
            out_chunks = [d.squeeze() for _, d in denoiser.denoise_chunk(mono_i16)]
            rn_clean = np.concatenate(out_chunks).astype(np.float32) / 32768.0 if out_chunks else mono
            if len(rn_clean) < len(mono):
                rn_clean = np.pad(rn_clean, (0, len(mono) - len(rn_clean)))
            else:
                rn_clean = rn_clean[: len(mono)]
            cleaned_mono = rn_clean if nr_mode == "strong" else (0.7 * rn_clean + 0.3 * mono)
        except Exception:
            prop = 0.82 if nr_mode == "strong" else 0.55
            cleaned_mono = nr.reduce_noise(y=mono, sr=sr, prop_decrease=prop, stationary=True)
        cleaned = np.stack([cleaned_mono, cleaned_mono], axis=1).astype(np.float32)

    grace_mode = str(cfg.get("voice_grace", "dry"))
    grace_plugins = []
    if grace_mode == "warm":
        grace_plugins.append(Reverb(room_size=0.22, damping=0.65, wet_level=0.09, dry_level=0.95, width=0.65))
    elif grace_mode == "lush":
        grace_plugins.append(Reverb(room_size=0.40, damping=0.55, wet_level=0.18, dry_level=0.90, width=0.85))

    board = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=85.0),
            LowShelfFilter(cutoff_frequency_hz=150.0, gain_db=1.5),
            PeakFilter(cutoff_frequency_hz=320.0, gain_db=-2.0, q=1.2),
            PeakFilter(cutoff_frequency_hz=3200.0, gain_db=presence_db, q=1.0),
            HighShelfFilter(cutoff_frequency_hz=9500.0, gain_db=1.8),
            Compressor(threshold_db=-18.0, ratio=comp_ratio, attack_ms=8.0, release_ms=110.0),
            *grace_plugins,
            Gain(gain_db=2.5),
            Limiter(threshold_db=-1.5, release_ms=60.0),
        ]
    )
    processed = board(cleaned.T, sr).T
    return processed.astype(np.float32)


def _apply_segment_effect(chunk: np.ndarray, effect_name: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Apply a named DSP effect to a speech segment, including tail padding for reverb/delay."""
    if effect_name == "clean" or len(chunk) == 0:
        return chunk

    tail_samples = int(0.8 * sr) if effect_name in ("warm_reverb", "dramatic_echo", "cinematic_deep", "stadium") else 0
    padded = np.pad(chunk, ((0, tail_samples), (0, 0)), mode="constant")

    if effect_name == "warm_reverb":
        board = Pedalboard([Reverb(room_size=0.45, damping=0.55, wet_level=0.26, dry_level=0.88, width=0.85)])
        return board(padded.T, sr).T

    if effect_name == "dramatic_echo":
        board = Pedalboard(
            [
                Delay(delay_seconds=0.28, feedback=0.35, mix=0.28),
                Reverb(room_size=0.5, damping=0.5, wet_level=0.22, dry_level=0.9),
            ]
        )
        return board(padded.T, sr).T

    if effect_name == "cinematic_deep":
        board = Pedalboard(
            [
                LowShelfFilter(cutoff_frequency_hz=180.0, gain_db=4.5),
                Reverb(room_size=0.65, damping=0.45, wet_level=0.30, dry_level=0.85),
            ]
        )
        return board(padded.T, sr).T

    if effect_name == "telephone":
        board = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=420.0),
                LowpassFilter(cutoff_frequency_hz=2800.0),
                Compressor(threshold_db=-20.0, ratio=6.0, attack_ms=3.0, release_ms=60.0),
                Gain(gain_db=3.0),
            ]
        )
        return board(padded.T, sr).T

    if effect_name == "whisper_air":
        board = Pedalboard(
            [
                HighShelfFilter(cutoff_frequency_hz=5000.0, gain_db=4.5),
                Reverb(room_size=0.25, damping=0.4, wet_level=0.18, dry_level=0.92, width=1.0),
            ]
        )
        return board(padded.T, sr).T

    if effect_name == "spatial_8d":
        t = np.arange(len(padded), dtype=np.float32) / sr
        pan = 0.5 + 0.42 * np.sin(2.0 * np.pi * 0.25 * t)
        out = padded.copy()
        out[:, 0] *= np.sqrt(1.0 - pan) * 1.2
        out[:, 1] *= np.sqrt(pan) * 1.2
        board = Pedalboard([Reverb(room_size=0.38, damping=0.5, wet_level=0.22, dry_level=0.88)])
        return board(out.T, sr).T

    if effect_name == "stadium":
        board = Pedalboard(
            [
                Delay(delay_seconds=0.14, feedback=0.22, mix=0.22),
                Reverb(room_size=0.85, damping=0.4, wet_level=0.38, dry_level=0.78),
            ]
        )
        return board(padded.T, sr).T

    return chunk


def _overlay(canvas: np.ndarray, clip: np.ndarray, start_sample: int, gain: float = 1.0) -> None:
    """Add clip onto canvas at start_sample safely."""
    if start_sample >= len(canvas) or len(clip) == 0:
        return
    if start_sample < 0:
        clip = clip[-start_sample:]
        start_sample = 0
    end_sample = min(len(canvas), start_sample + len(clip))
    take = end_sample - start_sample
    if take > 0:
        canvas[start_sample:end_sample] += clip[:take] * gain


def _build_bgm_bed(
    bgm_name: str,
    total_samples: int,
    voice_bus: np.ndarray,
    bgm_volume_db: float,
    sr: int = SAMPLE_RATE,
    mix_settings: dict | None = None,
) -> np.ndarray:
    """Loop BGM to match duration and apply smooth sidechain-style ducking under speech."""
    cfg = mix_settings or {}
    if not cfg.get("add_bgm", False):
        return np.zeros((total_samples, 2), dtype=np.float32)
    if "bgm_percent" in cfg:
        pct = float(cfg["bgm_percent"])
        if pct <= 0.5:
            return np.zeros((total_samples, 2), dtype=np.float32)
        bgm_volume_db = _bgm_percent_to_db(pct)

    bgm_path = resolve_asset_path(BGM_DIR, bgm_name)
    if bgm_path is None:
        return np.zeros((total_samples, 2), dtype=np.float32)

    bgm_clip = _load_stereo(bgm_path, sr)
    if len(bgm_clip) == 0:
        return np.zeros((total_samples, 2), dtype=np.float32)

    reps = int(np.ceil(total_samples / len(bgm_clip)))
    looped = np.tile(bgm_clip, (reps, 1))[:total_samples].copy()

    smooth_s = float(np.clip(float(cfg.get("smooth_time_s", 0.35)), 0.05, 1.5))
    duck_mode = str(cfg.get("bgm_ducking", "strong"))
    base_gain = _db_to_linear(bgm_volume_db)
    looped *= base_gain

    if duck_mode != "off":
        target_duck_db = float(cfg.get("duck_db", 12.0 if duck_mode == "strong" else 8.0))
        release_ms = max(450.0, smooth_s * 1000.0)
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            b_wav = td / "bgm.wav"
            v_wav = td / "voice.wav"
            d_wav = td / "ducked.wav"
            sf.write(str(b_wav), looped, sr, subtype="PCM_16")
            sf.write(str(v_wav), voice_bus, sr, subtype="PCM_16")
            try:
                duck_bgm_with_ffmpeg(
                    b_wav,
                    v_wav,
                    d_wav,
                    threshold=0.015,
                    ratio=10.0,
                    attack_ms=20.0,
                    release_ms=release_ms,
                    target_duck_db=target_duck_db,
                )
                ducked_arr = _load_stereo(d_wav, sr)
                if len(ducked_arr) < total_samples:
                    looped = np.pad(ducked_arr, ((0, total_samples - len(ducked_arr)), (0, 0)))
                else:
                    looped = ducked_arr[:total_samples]
            except Exception:
                pass

    # Smooth fade in/out scaled by smooth_time_s
    n_in = min(int(max(0.4, smooth_s * 2.0) * sr), total_samples // 4)
    n_out = min(int(max(0.8, smooth_s * 3.0) * sr), total_samples // 4)
    if n_in > 0:
        looped[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)[:, None]
    if n_out > 0:
        looped[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)[:, None]

    return looped.astype(np.float32)


def reduce_echo(samples: np.ndarray, sr: int, delay_ms: float, amount: float) -> np.ndarray:
    """Invert a single delayed copy of the voice with a bounded feedback gain."""
    gain = float(np.clip(amount, 0, 0.65))
    delay = round(float(np.clip(delay_ms, 20, 500)) * sr / 1000)
    if not gain or delay < 1 or delay >= len(samples):
        return samples
    clean = samples.copy()
    for offset in range(delay, len(clean), delay):
        block = clean[offset:offset + delay]
        block -= gain * clean[offset-delay:offset-delay+len(block)]
    return clean


def render_pakka_mix(
    raw_wav: Path,
    plan: AudioPlan,
    out_wav: Path,
    out_mp3: Path,
    sr: int = SAMPLE_RATE,
) -> dict[str, float]:
    """Render enhanced voice, per-segment effects, SFX cues, and ducked BGM into final WAV + MP3."""
    raw_stereo = _load_stereo(raw_wav, sr)
    mix_cfg = getattr(plan, "mix_settings", None) or {}
    raw_stereo = reduce_echo(raw_stereo, sr, float(mix_cfg.get("echo_delay", 100)),
                             float(mix_cfg.get("echo_amount", 0)))
    enhanced_voice = enhance_voice(raw_stereo, script_style=plan.script_style, sr=sr, mix_settings=mix_cfg)
    if mix_cfg.get("trim_silence", False):
        enhanced_voice = trim_silence(enhanced_voice, sr=sr, pad_ms=150)
    ai_fx_enabled = bool(mix_cfg.get("add_ai_effects", False))

    # Build timeline with optional dramatic pauses (only when AI effects enabled)
    extra_pause_samples = int(sum(s.dramatic_pause_after for s in plan.segments) * sr) if ai_fx_enabled else 0
    tail_pad = int(1.0 * sr)
    total_samples = len(enhanced_voice) + extra_pause_samples + tail_pad

    voice_bus = np.zeros((total_samples, 2), dtype=np.float32)
    sfx_bus = np.zeros((total_samples, 2), dtype=np.float32)

    # Start with clean enhanced voice copied onto timeline, then replace/blend effected segments
    shift_samples = 0
    prev_end_sample = 0

    for seg in plan.segments:
        s_orig = max(0, int(seg.start * sr))
        e_orig = min(len(enhanced_voice), int(seg.end * sr))

        # Copy any gap before this segment
        if s_orig > prev_end_sample:
            gap = enhanced_voice[prev_end_sample:s_orig]
            _overlay(voice_bus, gap, prev_end_sample + shift_samples, gain=1.0)

        # Process this segment with its planned voice effect (or clean if AI effects disabled)
        seg_audio = enhanced_voice[s_orig:e_orig]
        v_fx = seg.voice_effect if ai_fx_enabled else "clean"
        effected = _apply_segment_effect(seg_audio, v_fx, sr=sr)

        # Smooth fade-in on segment boundaries scaled by smooth_time_s
        smooth_fade_s = min(0.06, max(0.012, float(mix_cfg.get("smooth_time_s", 0.35)) * 0.08))
        fade = min(int(smooth_fade_s * sr), len(effected) // 4)
        if fade > 0:
            effected = effected.copy()
            effected[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]

        seg_timeline_start = s_orig + shift_samples
        _overlay(voice_bus, effected, seg_timeline_start, gain=1.0)

        # SFX before segment (only if AI effects enabled)
        if ai_fx_enabled and seg.sfx_before and seg.sfx_before != "none":
            sfx_path = resolve_asset_path(SFX_DIR, seg.sfx_before)
            if sfx_path:
                sfx_clip = _load_stereo(sfx_path, sr)
                offset = max(0, seg_timeline_start - int(0.35 * sr))
                _overlay(sfx_bus, sfx_clip, offset, gain=_db_to_linear(-9.0))

        # SFX after segment (only if AI effects enabled)
        seg_timeline_end = seg_timeline_start + (e_orig - s_orig)
        if ai_fx_enabled and seg.sfx_after and seg.sfx_after != "none":
            sfx_path = resolve_asset_path(SFX_DIR, seg.sfx_after)
            if sfx_path:
                sfx_clip = _load_stereo(sfx_path, sr)
                offset = max(0, seg_timeline_end - int(0.08 * sr))
                _overlay(sfx_bus, sfx_clip, offset, gain=_db_to_linear(-8.5))

        if ai_fx_enabled:
            shift_samples += int(seg.dramatic_pause_after * sr)
        prev_end_sample = e_orig

    # Copy any remaining audio after the last segment
    if prev_end_sample < len(enhanced_voice):
        rem = enhanced_voice[prev_end_sample:]
        _overlay(voice_bus, rem, prev_end_sample + shift_samples, gain=1.0)

    # Trim trailing silence beyond 1.2s after last active audio
    active_idx = np.where(np.max(np.abs(voice_bus), axis=1) > 1e-4)[0]
    if len(active_idx) > 0:
        trim_end = min(total_samples, int(active_idx[-1]) + int(1.2 * sr))
    else:
        trim_end = len(enhanced_voice)

    voice_bus = voice_bus[:trim_end]
    sfx_bus = sfx_bus[:trim_end]

    bgm_bus = _build_bgm_bed(plan.bgm_track, trim_end, voice_bus, plan.bgm_volume_db, sr=sr, mix_settings=mix_cfg)

    # Master mix + final limiter
    master = voice_bus + sfx_bus + bgm_bus
    master_board = Pedalboard([Limiter(threshold_db=-1.0, release_ms=80.0)])
    master = master_board(master.T, sr).T

    # Normalize peak to -1 dBFS (~0.89)
    peak = float(np.max(np.abs(master)))
    if peak > 1e-6:
        master = master * (0.89 / peak)

    sf.write(str(out_wav), master, sr, subtype="PCM_16")

    # Export 320kbps MP3 via two-pass linear FFmpeg loudnorm
    _apply_two_pass_loudnorm(out_wav, out_mp3, preset_key=str(mix_cfg.get("loudnorm_preset", "reels_youtube")))

    duration_s = round(trim_end / sr, 2)
    return {"duration_seconds": duration_s}


def _format_ass_time(seconds: float) -> str:
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    cs = int(round((s - int(s)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{sec:02d}.{cs:02d}"


NOTO_FONT_BY_LANG: dict[str, str] = {
    "ta": "Noto Sans Tamil",
    "te": "Noto Sans Telugu",
    "ml": "Noto Sans Malayalam",
    "hi": "Noto Sans Devanagari",
    "kn": "Noto Sans Kannada",
    "en": "Noto Sans",
}


def get_noto_font_for_language(lang: str) -> str:
    code = (lang or "en").split("+")[0].split("-")[0].strip().lower()
    if os.name == "nt" and code in ("ta", "te", "ml", "hi", "kn"):
        # Nirmala UI ships with Windows and renders Indic ligatures cleanly in libass
        return "Nirmala UI"
    return NOTO_FONT_BY_LANG.get(code, "Noto Sans")


def _split_words_with_timings(seg: Any) -> list[tuple[float, float, str]]:
    """Return [(start, end, word), ...] using word-level timestamps if present, else weighted distribution."""
    st = float(seg.start if hasattr(seg, "start") else seg["start"])
    en = float(seg.end if hasattr(seg, "end") else seg["end"])
    words_meta = seg.get("words") if isinstance(seg, dict) else getattr(seg, "words", None)
    if words_meta:
        out = []
        for w in words_meta:
            wt = str(w.get("word", w.get("text", ""))).strip()
            if wt:
                out.append((float(w["start"]), float(w["end"]), wt))
        if out:
            return out

    txt = str(seg.text if hasattr(seg, "text") else seg["text"]).strip()
    tokens = [t for t in txt.split() if t]
    if not tokens or en <= st:
        return []
    weights = [max(1, len(re.sub(r"[^\w\u0900-\u0DFF]", "", t))) for t in tokens]
    total_w = sum(weights)
    dur = en - st
    cur = st
    out = []
    for t, w in zip(tokens, weights):
        wdur = dur * (w / total_w)
        out.append((cur, cur + wdur, t))
        cur += wdur
    return out


def generate_word_highlight_ass(
    segments: list[Any],
    language: str,
    out_ass: Path,
    max_words_per_line: int = 4,
) -> Path:
    """Generate 9:16 lower-third ASS subtitles with \\kf word-level karaoke highlight tags."""
    font_name = get_noto_font_for_language(language)
    # PrimaryColour=&H0000D7FF (gold highlight), SecondaryColour=&H00FFFFFF (white before highlight)
    # Alignment=2 (bottom-center), MarginV=320 (9:16 lower-third safe zone above Reels/Shorts UI)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},62,&H0000D7FF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,70,70,320,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for seg in segments:
        txt = str(seg.text if hasattr(seg, "text") else seg["text"]).strip()
        if not txt or txt.startswith("[Full recording"):
            continue
        word_spans = _split_words_with_timings(seg)
        for i in range(0, len(word_spans), max_words_per_line):
            group = word_spans[i : i + max_words_per_line]
            g_start = group[0][0]
            g_end = group[-1][1]
            kf_parts = []
            for wst, wen, wtxt in group:
                cs = max(5, int(round((wen - wst) * 100)))
                kf_parts.append(f"{{\\kf{cs}}}{wtxt}")
            lines.append(
                f"Dialogue: 0,{_format_ass_time(g_start)},{_format_ass_time(g_end)},Default,,0,0,0,,{' '.join(kf_parts)}\n"
            )

    out_ass.write_text("".join(lines), encoding="utf-8")
    return out_ass


def generate_ass_subtitles(
    segments: list[Any],
    language: str,
    out_ass: Path,
    word_highlight: bool = True,
) -> Path:
    """Generate styled ASS subtitles (with \\kf word highlights by default) for the script."""
    if word_highlight:
        return generate_word_highlight_ass(segments, language, out_ass)
    font_name = get_noto_font_for_language(language)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},64,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,180,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for seg in segments:
        st = seg.start if hasattr(seg, "start") else seg["start"]
        en = seg.end if hasattr(seg, "end") else seg["end"]
        txt = (seg.text if hasattr(seg, "text") else seg["text"]).strip()
        if not txt or txt.startswith("[Full recording"):
            continue
        txt_escaped = txt.replace("\n", "\\N")
        lines.append(f"Dialogue: 0,{_format_ass_time(st)},{_format_ass_time(en)},Default,,0,0,0,,{txt_escaped}\n")

    out_ass.write_text("".join(lines), encoding="utf-8")
    return out_ass


def trim_silence(
    stereo: np.ndarray,
    sr: int = SAMPLE_RATE,
    pad_ms: int = 150,
    silence_thresh_db: float = -38.0,
    min_silence_ms: int = 450,
) -> np.ndarray:
    """Trim dead-air silences longer than min_silence_ms while preserving pad_ms (150ms) around speech."""
    if len(stereo) == 0:
        return stereo
    mono = np.mean(stereo, axis=1)
    frame_len = max(1, int(0.025 * sr))
    n_frames = len(mono) // frame_len
    if n_frames == 0:
        return stereo

    frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    thresh = _db_to_linear(silence_thresh_db)
    active = rms >= thresh

    if not np.any(active):
        return stereo

    pad_samples = int((pad_ms / 1000.0) * sr)
    min_gap_samples = int((min_silence_ms / 1000.0) * sr)

    # Extract raw active spans
    raw_spans: list[list[int]] = []
    in_seg = False
    seg_start = 0
    for i, is_act in enumerate(active):
        if is_act and not in_seg:
            seg_start = i * frame_len
            in_seg = True
        elif not is_act and in_seg:
            raw_spans.append([seg_start, i * frame_len])
            in_seg = False
    if in_seg:
        raw_spans.append([seg_start, len(stereo)])

    # Expand by pad_ms (150ms) and merge spans separated by less than min_silence_ms
    merged: list[list[int]] = []
    for st, en in raw_spans:
        st_p = max(0, st - pad_samples)
        en_p = min(len(stereo), en + pad_samples)
        if not merged:
            merged.append([st_p, en_p])
        else:
            prev_st, prev_en = merged[-1]
            if st_p - prev_en < min_gap_samples:
                merged[-1][1] = max(prev_en, en_p)
            else:
                merged.append([st_p, en_p])

    fade = min(int(0.010 * sr), pad_samples // 2)
    chunks: list[np.ndarray] = []
    for st, en in merged:
        chunk = stereo[st:en].copy()
        if fade > 0 and len(chunk) > fade * 2:
            chunk[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            chunk[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
        chunks.append(chunk)

    return np.concatenate(chunks, axis=0).astype(np.float32) if chunks else stereo


def smooth_crop_centers(
    raw_centers: list[float],
    max_step_px: float = 12.0,
    ema_alpha: float = 0.18,
) -> list[float]:
    """Apply exponential smoothing + per-frame max-step clamping to eliminate crop jitter."""
    if not raw_centers:
        return []
    smoothed = [float(raw_centers[0])]
    for target in raw_centers[1:]:
        prev = smoothed[-1]
        ema = prev + ema_alpha * (float(target) - prev)
        delta = max(-max_step_px, min(max_step_px, ema - prev))
        smoothed.append(prev + delta)
    return smoothed


_MP_FACE_DETECTOR = None


def _get_mp_face_detector(mp_model: Path):
    """Return a cached CPU MediaPipe FaceDetector singleton (avoids Windows C-handle crash on repeated close)."""
    global _MP_FACE_DETECTOR
    if _MP_FACE_DETECTOR is not None:
        return _MP_FACE_DETECTOR
    from mediapipe.tasks import python as mp_py
    from mediapipe.tasks.python import vision as mp_vis

    opts = mp_vis.FaceDetectorOptions(
        base_options=mp_py.BaseOptions(
            model_asset_path=str(mp_model),
            delegate=mp_py.BaseOptions.Delegate.CPU,
        ),
        min_detection_confidence=0.4,
    )
    _MP_FACE_DETECTOR = mp_vis.FaceDetector.create_from_options(opts)
    return _MP_FACE_DETECTOR


def reframe_to_9_16(
    video_path: Path,
    out_mp4: Path,
    detect_every_n: int = 6,
    blur_bg: bool = False,
    target_w: int = 1080,
    target_h: int = 1920,
) -> dict[str, Any]:
    """Auto-reframe landscape/square video to 9:16 (1080x1920) on CPU, skipping if already 9:16."""
    import shutil
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for reframing: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0

    if w <= 0 or h <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video dimensions: {w}x{h}")

    if abs((w / h) - (9.0 / 16.0)) <= 0.02:
        cap.release()
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(video_path, out_mp4)
        return {"reframed": False, "used_face_tracking": False, "width": w, "height": h}

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if blur_bg:
        cap.release()
        fc = (
            f"[0:v]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
            f"crop={target_w}:{target_h},boxblur=25:2[bg];"
            f"[0:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2[v]"
        )
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(video_path),
                "-filter_complex", fc,
                "-map", "[v]", "-map", "0:a?",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-c:a", "copy", "-movflags", "+faststart",
                str(out_mp4),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg blur-bg reframe failed: {proc.stderr.strip()}")
        return {"reframed": True, "used_face_tracking": False, "blur_bg": True, "width": target_w, "height": target_h}

    cascade = None
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is not None and hasattr(cv2, "data"):
        c_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        c_obj = cascade_cls(c_path)
        if not c_obj.empty():
            cascade = c_obj

    crop_w = min(w, int(round(h * 9.0 / 16.0)))
    crop_h = h if crop_w < w else min(h, int(round(w * 16.0 / 9.0)))

    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames read from video: {video_path}")

    step_n = max(1, detect_every_n)
    sampled_indices = list(range(0, len(frames), step_n))
    haar_hits: dict[int, float] = {}
    if cascade is not None:
        for idx in sampled_indices:
            gray = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                haar_hits[idx] = float(fx + fw / 2.0)

    haar_rate = len(haar_hits) / max(1, len(sampled_indices))
    chosen_hits = haar_hits
    detector_used = "haar" if haar_hits else "center"
    det_rate = haar_rate

    mp_model = BGM_DIR.parent / "models" / "blaze_face_short_range.tflite"
    if haar_rate < 0.50 and mp_model.exists():
        try:
            import mediapipe as mp

            det = _get_mp_face_detector(mp_model)
            mp_hits: dict[int, float] = {}
            for idx in sampled_indices:
                rgb = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB)
                res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if res.detections:
                    best = max(res.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height)
                    bb = best.bounding_box
                    mp_hits[idx] = float(bb.origin_x + bb.width / 2.0)
            mp_rate = len(mp_hits) / max(1, len(sampled_indices))
            if mp_rate > haar_rate:
                chosen_hits = mp_hits
                detector_used = "mediapipe"
                det_rate = mp_rate
        except Exception:
            pass

    raw_centers: list[float] = []
    last_cx = w / 2.0
    used_face = bool(chosen_hits)
    for idx in range(len(frames)):
        if idx in chosen_hits:
            last_cx = chosen_hits[idx]
        raw_centers.append(last_cx)

    smoothed = smooth_crop_centers(raw_centers, max_step_px=12.0, ema_alpha=0.18)
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{target_w}x{target_h}", "-r", f"{fps:.3f}",
        "-i", "-",
        "-i", str(video_path),
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "copy", "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    # A full stderr pipe can block the encoder while Python feeds raw frames.
    from tempfile import TemporaryFile
    with TemporaryFile() as log:
        with subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log) as proc:
            assert proc.stdin is not None
            half_cw = crop_w / 2.0
            y1 = max(0, (h - crop_h) // 2)
            for frame, cx in zip(frames, smoothed):
                x1 = int(round(max(0.0, min(float(w - crop_w), cx - half_cw))))
                cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
                resized = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)
                proc.stdin.write(resized.tobytes())
        log.seek(0)
        err = log.read()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg reframe encode failed: {err.decode('utf-8', errors='replace').strip()}")

    return {
        "reframed": True,
        "used_face_tracking": used_face,
        "detector": detector_used,
        "face_detection_rate": round(det_rate, 3),
        "blur_bg": False,
        "width": target_w,
        "height": target_h,
        "max_shift_px": max((abs(smoothed[i] - smoothed[i - 1]) for i in range(1, len(smoothed))), default=0.0),
    }


def mux_video_and_audio(
    video_path: Path,
    audio_path: Path,
    out_mp4: Path,
    ass_path: Path | None = None,
    auto_reframe: bool = False,
    blur_bg: bool = False,
) -> Path:
    """Remux cleaned video stream (-c:v copy), optionally auto-reframing to 9:16 BEFORE burning ASS captions."""
    import tempfile

    src_video = video_path
    tmp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    try:
        if auto_reframe:
            tmp_dir_obj = tempfile.TemporaryDirectory()
            reframed_path = Path(tmp_dir_obj.name) / "reframed_9_16.mp4"
            reframe_to_9_16(video_path, reframed_path, blur_bg=blur_bg)
            src_video = reframed_path

        if ass_path is not None and ass_path.exists():
            # FFmpeg ass filter on Windows needs forward slashes & escaped colon
            ass_escaped = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(src_video),
                "-i",
                str(audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                f"ass='{ass_escaped}'",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
        else:
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(src_video),
                "-i",
                str(audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg mux failed: {proc.stderr.strip()}")
        return out_mp4
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()


def validate_export_ffprobe(out_mp4: Path, preset_key: str) -> dict[str, Any]:
    """Run ffprobe on exported MP4 and fail loudly if codec, resolution, duration, or size exceeds preset limits."""
    preset = PLATFORM_EXPORT_PRESETS.get(preset_key)
    if not preset:
        raise ValueError(f"Unknown platform export preset: {preset_key}")
    if not out_mp4.exists():
        raise FileNotFoundError(f"Exported file missing: {out_mp4}")

    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration,size:stream=codec_type,codec_name,profile,pix_fmt,width,height,r_frame_rate,bit_rate",
            "-of", "json",
            str(out_mp4),
        ],
        text=True,
    )
    data = json.loads(raw)
    fmt = data.get("format", {})
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v_stream:
        raise ValueError(f"[{preset_key}] Missing video stream in {out_mp4.name}")
    if not a_stream:
        raise ValueError(f"[{preset_key}] Missing audio stream in {out_mp4.name}")

    duration_s = float(fmt.get("duration") or 0.0)
    size_mb = float(fmt.get("size") or out_mp4.stat().st_size) / (1024.0 * 1024.0)
    w = int(v_stream.get("width") or 0)
    h = int(v_stream.get("height") or 0)
    v_codec = str(v_stream.get("codec_name", ""))
    pix_fmt = str(v_stream.get("pix_fmt", ""))
    a_codec = str(a_stream.get("codec_name", ""))

    fps_str = str(v_stream.get("r_frame_rate", "0/1"))
    num, _, den = fps_str.partition("/")
    fps = round(float(num) / max(1.0, float(den or 1.0)), 2)

    if duration_s > preset["max_duration_s"]:
        raise ValueError(f"[{preset_key}] duration {duration_s:.1f}s exceeds limit {preset['max_duration_s']:.1f}s")
    if size_mb > preset["max_size_mb"]:
        raise ValueError(f"[{preset_key}] size {size_mb:.2f} MB exceeds limit {preset['max_size_mb']:.2f} MB")
    if (w, h) != (preset["width"], preset["height"]):
        raise ValueError(f"[{preset_key}] resolution {w}x{h} != expected {preset['width']}x{preset['height']}")
    if v_codec != "h264" or pix_fmt != "yuv420p" or a_codec != "aac":
        raise ValueError(f"[{preset_key}] invalid codecs/pix_fmt: v={v_codec} ({pix_fmt}), a={a_codec}")

    return {
        "preset": preset_key,
        "width": w,
        "height": h,
        "video_codec": v_codec,
        "profile": str(v_stream.get("profile", "")),
        "pix_fmt": pix_fmt,
        "fps": fps,
        "audio_codec": a_codec,
        "duration_s": round(duration_s, 2),
        "size_mb": round(size_mb, 3),
        "lufs": round(measure_ebur128_lufs(out_mp4), 2),
    }


def export_for_platform(
    video_path: Path,
    audio_path: Path,
    out_mp4: Path,
    preset_key: str,
    ass_path: Path | None = None,
    auto_reframe: bool = True,
    blur_bg: bool = False,
) -> dict[str, Any]:
    """Export video+audio using a platform preset (H.264 High, yuv420p, AAC 160k, 30fps, +faststart, -14 LUFS) + ffprobe validation."""
    import tempfile

    preset = PLATFORM_EXPORT_PRESETS.get(preset_key)
    if not preset:
        raise ValueError(f"Unknown platform export preset: {preset_key}")

    tw, th = int(preset["width"]), int(preset["height"])
    fps = int(preset["fps"])
    crf = int(preset["crf"])
    lufs = float(preset["lufs"])

    # Avoid double loudness processing: skip loudnorm if input audio is already within +/- 1.0 LU of target
    skip_loudnorm = False
    try:
        in_lufs = measure_ebur128_lufs(audio_path)
        if abs(in_lufs - lufs) <= 1.0:
            skip_loudnorm = True
    except Exception:
        skip_loudnorm = False

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        src_vid = video_path
        if auto_reframe and tw < th:
            reframed = Path(td) / "reframed.mp4"
            reframe_to_9_16(video_path, reframed, blur_bg=blur_bg, target_w=1080, target_h=1920)
            src_vid = reframed

        vf_parts = [
            f"scale={tw}:{th}:force_original_aspect_ratio=decrease",
            f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:black",
        ]
        if ass_path is not None and ass_path.exists():
            ass_escaped = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")
            vf_parts.append(f"ass='{ass_escaped}'")

        cmd = [
            "ffmpeg", "-y",
            "-i", str(src_vid),
            "-i", str(audio_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", ",".join(vf_parts),
            "-r", str(fps),
            "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-preset", "veryfast", "-crf", str(crf),
        ]
        if preset.get("max_video_kbps"):
            max_kbps = int(preset["max_video_kbps"])
            buf_kbps = int(preset.get("bufsize_kbps", max_kbps * 2))
            cmd.extend(["-maxrate", f"{max_kbps}k", "-bufsize", f"{buf_kbps}k"])
        if not skip_loudnorm:
            cmd.extend(["-af", f"loudnorm=I={lufs}:TP=-1.0:LRA=11"])
        cmd.extend([
            "-c:a", "aac", "-b:a", "160k",
            "-shortest", "-movflags", "+faststart",
            str(out_mp4),
        ])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg platform export ({preset_key}) failed: {proc.stderr.strip()}")

    return validate_export_ffprobe(out_mp4, preset_key)
