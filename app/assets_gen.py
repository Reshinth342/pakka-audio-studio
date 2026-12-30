"""Procedural synthesizer for built-in BGM beds and SFX assets.

Generates stereo 44.1kHz WAV files into assets/bgm/ and assets/sfx/ if missing.
Users can also drop their own .wav or .mp3 files into those folders at any time.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from app.config import BGM_DIR, SFX_DIR, SAMPLE_RATE


def _lowpass(signal: np.ndarray, cutoff_hz: float, sr: int = SAMPLE_RATE, order: int = 4) -> np.ndarray:
    sos = butter(order, min(cutoff_hz, sr * 0.45), btype="low", fs=sr, output="sos")
    return sosfilt(sos, signal, axis=0)


def _bandpass(signal: np.ndarray, low_hz: float, high_hz: float, sr: int = SAMPLE_RATE, order: int = 3) -> np.ndarray:
    sos = butter(order, [max(20.0, low_hz), min(high_hz, sr * 0.45)], btype="band", fs=sr, output="sos")
    return sosfilt(sos, signal, axis=0)


def _fade_edges(stereo: np.ndarray, fade_in_s: float = 0.05, fade_out_s: float = 0.1, sr: int = SAMPLE_RATE) -> np.ndarray:
    out = stereo.copy()
    n_in = min(int(fade_in_s * sr), len(out) // 2)
    n_out = min(int(fade_out_s * sr), len(out) // 2)
    if n_in > 0:
        out[:n_in] *= np.linspace(0.0, 1.0, n_in)[:, None]
    if n_out > 0:
        out[-n_out:] *= np.linspace(1.0, 0.0, n_out)[:, None]
    return out


def _normalize(stereo: np.ndarray, peak: float = 0.85) -> np.ndarray:
    mx = float(np.max(np.abs(stereo)))
    if mx > 1e-8:
        stereo = stereo * (peak / mx)
    return stereo.astype(np.float32)


def _synth_pad_loop(freqs_seq: list[list[float]], chord_dur: float = 4.0, cutoff: float = 1200.0) -> np.ndarray:
    """Synthesize a lush, seamless stereo chord-pad loop."""
    sr = SAMPLE_RATE
    total_samples = int(len(freqs_seq) * chord_dur * sr)
    t = np.arange(total_samples, dtype=np.float64) / sr
    left = np.zeros(total_samples, dtype=np.float64)
    right = np.zeros(total_samples, dtype=np.float64)

    chord_samples = int(chord_dur * sr)
    env = np.ones(chord_samples, dtype=np.float64)
    fade = min(int(0.6 * sr), chord_samples // 3)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)

    for idx, chord in enumerate(freqs_seq):
        start = idx * chord_samples
        end = min(start + chord_samples, total_samples)
        seg_len = end - start
        tc = t[start:end] - t[start]
        seg_l = np.zeros(seg_len, dtype=np.float64)
        seg_r = np.zeros(seg_len, dtype=np.float64)
        for f in chord:
            # Detuned warm voices
            seg_l += 0.45 * np.sin(2 * np.pi * (f * 0.997) * tc)
            seg_l += 0.25 * np.sin(2 * np.pi * (f * 2.0) * tc) * 0.35
            seg_r += 0.45 * np.sin(2 * np.pi * (f * 1.003) * tc)
            seg_r += 0.25 * np.sin(2 * np.pi * (f * 2.0) * tc) * 0.35
        left[start:end] += seg_l * env[:seg_len]
        right[start:end] += seg_r * env[:seg_len]

    stereo = np.stack([left, right], axis=1)
    stereo = _lowpass(stereo, cutoff, sr=sr, order=4)
    return _normalize(_fade_edges(stereo, 0.25, 0.25, sr), peak=0.7)


def _synth_upbeat_groove(dur: float = 16.0) -> np.ndarray:
    """Synthesize a clean, rhythmic Lo-Fi/upbeat pulse bed."""
    sr = SAMPLE_RATE
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    bpm = 100.0
    beat_dur = 60.0 / bpm
    beat_phase = (t % beat_dur) / beat_dur

    # Soft kick on each beat
    kick_env = np.exp(-beat_phase * 14.0)
    kick_freq = 55.0 + 70.0 * np.exp(-beat_phase * 22.0)
    kick = 0.55 * np.sin(2 * np.pi * kick_freq * t) * kick_env

    # Warm bassline & chord stab
    pad = _synth_pad_loop(
        [[261.63, 329.63, 392.00], [220.00, 261.63, 329.63], [174.61, 220.00, 261.63], [196.00, 246.94, 293.66]],
        chord_dur=4.0,
        cutoff=1400.0,
    )
    stereo = pad[:n].astype(np.float64)
    stereo[:, 0] += kick * 0.5
    stereo[:, 1] += kick * 0.5
    return _normalize(_fade_edges(stereo, 0.1, 0.1, sr), peak=0.75)


def _synth_whoosh(dur: float = 0.9) -> np.ndarray:
    sr = SAMPLE_RATE
    n = int(dur * sr)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, (n, 2))
    t = np.linspace(0.0, 1.0, n)
    env = np.sin(np.pi * t) ** 1.6
    filtered = _bandpass(noise, 350.0, 2600.0, sr=sr)
    # Subtle stereo pan sweep
    pan = np.linspace(0.25, 0.75, n)
    filtered[:, 0] *= env * (1.0 - pan) * 2.0
    filtered[:, 1] *= env * pan * 2.0
    return _normalize(_fade_edges(filtered, 0.02, 0.05, sr), peak=0.85)


def _synth_riser(dur: float = 2.0) -> np.ndarray:
    sr = SAMPLE_RATE
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    progress = t / dur
    freq = 110.0 * (2.0 ** (3.2 * progress))
    phase = 2 * np.pi * np.cumsum(freq) / sr
    tone = 0.6 * np.sin(phase) + 0.3 * np.sin(2.0 * phase)
    rng = np.random.default_rng(7)
    shimmer = _bandpass(rng.normal(0.0, 0.35, (n, 2)), 800.0, 5000.0, sr=sr)
    env = progress ** 1.8
    stereo = np.stack([tone, tone], axis=1) * 0.6 + shimmer * 0.4
    stereo *= env[:, None]
    return _normalize(_fade_edges(stereo, 0.05, 0.03, sr), peak=0.85)


def _synth_boom(dur: float = 1.6) -> np.ndarray:
    sr = SAMPLE_RATE
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    freq = 38.0 + 95.0 * np.exp(-t * 14.0)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    sub = np.sin(phase) * np.exp(-t * 2.6)
    rng = np.random.default_rng(11)
    punch = _lowpass(rng.normal(0.0, 0.5, (n, 2)), 450.0, sr=sr) * np.exp(-t * 18.0)[:, None]
    stereo = np.stack([sub, sub], axis=1) + punch * 0.5
    return _normalize(_fade_edges(stereo, 0.005, 0.15, sr), peak=0.9)


def _synth_chime(dur: float = 1.4) -> np.ndarray:
    sr = SAMPLE_RATE
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    notes = [523.25, 659.25, 783.99, 1046.50]
    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate(notes):
        offset = int(idx * 0.07 * sr)
        if offset >= n:
            continue
        tn = t[: n - offset]
        bell = (np.sin(2 * np.pi * f * tn) + 0.35 * np.sin(2 * np.pi * f * 2.0 * tn)) * np.exp(-tn * 3.8)
        sig_l[offset:] += bell * (1.0 - idx * 0.1)
        sig_r[offset:] += bell * (0.7 + idx * 0.1)
    return _normalize(_fade_edges(np.stack([sig_l, sig_r], axis=1), 0.005, 0.1, sr), peak=0.85)


def _synth_ding(dur: float = 0.8) -> np.ndarray:
    sr = SAMPLE_RATE
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    bell = (np.sin(2 * np.pi * 880.0 * t) + 0.4 * np.sin(2 * np.pi * 1760.0 * t)) * np.exp(-t * 6.5)
    return _normalize(_fade_edges(np.stack([bell, bell], axis=1), 0.002, 0.05, sr), peak=0.85)


def _synth_vinyl_stop(dur: float = 0.7) -> np.ndarray:
    sr = SAMPLE_RATE
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    freq = 440.0 * np.exp(-t * 5.0)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    tone = np.sin(phase) * np.exp(-t * 3.2)
    return _normalize(_fade_edges(np.stack([tone, tone], axis=1), 0.005, 0.05, sr), peak=0.85)


def _synth_heartbeat(dur: float = 1.6) -> np.ndarray:
    sr = SAMPLE_RATE
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    for beat_t in (0.05, 0.28, 0.85, 1.08):
        idx = int(beat_t * sr)
        if idx >= n:
            continue
        tb = t[: n - idx]
        thump = np.sin(2 * np.pi * 55.0 * tb) * np.exp(-tb * 22.0)
        sig[idx:] += thump
    return _normalize(_fade_edges(np.stack([sig, sig], axis=1), 0.005, 0.08, sr), peak=0.88)


def _synth_applause_swell(dur: float = 2.4) -> np.ndarray:
    sr = SAMPLE_RATE
    n = int(dur * sr)
    rng = np.random.default_rng(99)
    raw = rng.normal(0.0, 1.0, (n, 2))
    # Modulate noise to resemble soft crowd swell
    t = np.linspace(0.0, 1.0, n)
    env = (np.sin(np.pi * t) ** 1.3)[:, None]
    filtered = _bandpass(raw, 600.0, 3800.0, sr=sr) * env
    return _normalize(_fade_edges(filtered, 0.1, 0.2, sr), peak=0.75)


def ensure_builtin_assets() -> None:
    """Create built-in BGM beds and SFX WAVs if they do not already exist."""
    bgm_specs: dict[str, callable] = {
        "warm_story": lambda: _synth_pad_loop(
            [[220.0, 277.18, 329.63], [196.0, 246.94, 293.66], [174.61, 220.0, 261.63], [196.0, 246.94, 329.63]],
            chord_dur=4.0,
            cutoff=1100.0,
        ),
        "cinematic_pad": lambda: _synth_pad_loop(
            [[130.81, 196.0, 233.08], [116.54, 174.61, 207.65], [103.83, 155.56, 196.0], [116.54, 174.61, 233.08]],
            chord_dur=4.0,
            cutoff=900.0,
        ),
        "upbeat_groove": lambda: _synth_upbeat_groove(16.0),
        "inspiring_pulse": lambda: _synth_pad_loop(
            [[261.63, 329.63, 392.0], [293.66, 369.99, 440.0], [220.0, 261.63, 329.63], [246.94, 293.66, 392.0]],
            chord_dur=4.0,
            cutoff=1500.0,
        ),
        "chill_ambient": lambda: _synth_pad_loop(
            [[174.61, 220.0, 261.63, 329.63], [164.81, 196.0, 246.94, 293.66]],
            chord_dur=6.0,
            cutoff=850.0,
        ),
        "warm_drone": lambda: _synth_pad_loop(
            [[146.83, 220.0, 293.66], [146.83, 220.0, 329.63]],
            chord_dur=6.0,
            cutoff=750.0,
        ),
    }

    sfx_specs: dict[str, callable] = {
        "whoosh": _synth_whoosh,
        "riser": _synth_riser,
        "boom": _synth_boom,
        "chime": _synth_chime,
        "ding": _synth_ding,
        "vinyl_stop": _synth_vinyl_stop,
        "heartbeat": _synth_heartbeat,
        "applause_swell": _synth_applause_swell,
    }

    for name, builder in bgm_specs.items():
        target = BGM_DIR / f"{name}.wav"
        if not target.exists():
            sf.write(str(target), builder(), SAMPLE_RATE)

    for name, builder in sfx_specs.items():
        target = SFX_DIR / f"{name}.wav"
        if not target.exists():
            sf.write(str(target), builder(), SAMPLE_RATE)


def list_available_assets() -> dict[str, list[str]]:
    """Return sorted stems of available BGM and SFX files."""
    audio_exts = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
    bgm = sorted({p.stem for p in BGM_DIR.iterdir() if p.is_file() and p.suffix.lower() in audio_exts})
    sfx = sorted({p.stem for p in SFX_DIR.iterdir() if p.is_file() and p.suffix.lower() in audio_exts})
    return {"bgm": bgm, "sfx": sfx}


def resolve_asset_path(folder: Path, stem: str) -> Path | None:
    """Find an audio file by stem in the given asset directory."""
    if not stem or stem == "none":
        return None
    for ext in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
        candidate = folder / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


if __name__ == "__main__":
    ensure_builtin_assets()
    print("Generated built-in assets:", list_available_assets())
