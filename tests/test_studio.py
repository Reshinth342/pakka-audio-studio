"""End-to-end pytest suite using tiny synthetic fixtures and mocked Gemini."""

from __future__ import annotations

import io
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image

from app.analyzer import AudioPlan, SegmentPlan
from app.server import app


@pytest.fixture(autouse=True)
def _isolate_test_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep pytest synthetic jobs out of real outputs/, uploads/, and transfers/."""
    up = tmp_path / "uploads"
    out = tmp_path / "outputs"
    tr = tmp_path / "transfers"
    wm = out / "_watermark"
    for d in (up, out, tr, wm):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("app.pipeline.UPLOADS_DIR", up)
    monkeypatch.setattr("app.pipeline.OUTPUTS_DIR", out)
    monkeypatch.setattr("app.server.OUTPUTS_DIR", out)
    monkeypatch.setattr("app.server.TRANSFERS_DIR", tr)
    monkeypatch.setattr("app.server.WATERMARK_DIR", wm)
    from app.pipeline import JOBS
    from app.server import WM_JOBS

    JOBS.clear()
    WM_JOBS.clear()


def _make_tiny_wav_bytes(duration_s: float = 1.2, sr: int = 44100) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), dtype=np.float32)
    rng = np.random.default_rng(7)
    sig = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.02 * rng.normal(0, 1, len(t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, np.stack([sig, sig], axis=1), sr, format="WAV")
    buf.seek(0)
    return buf.getvalue()


def _make_tiny_mp4_bytes(tmp_path: Path, duration_s: float = 1.2) -> bytes:
    out = tmp_path / "tiny.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:s=320x240:d={duration_s}",
            "-c:v",
            "libx264",
            str(out),
        ],
        capture_output=True,
        check=True,
    )
    return out.read_bytes()


def test_pure_voice_enhance_default() -> None:
    wav_bytes = _make_tiny_wav_bytes()
    with TestClient(app) as client:
        r = client.post("/api/upload", files={"file": ("voice.wav", wav_bytes, "audio/wav")})
        assert r.status_code == 200
        jid = r.json()["job_id"]
        for _ in range(40):
            st = client.get(f"/api/jobs/{jid}").json()
            if st["status"] in ("done", "error"):
                break
            time.sleep(0.2)
        assert st["status"] == "done"
        assert st["plan"]["planner_backend"] == "pure-voice-enhance"
        assert st["plan"]["mix_settings"]["add_bgm"] is False
        assert st["plan"]["mix_settings"]["add_ai_effects"] is False
        assert client.get(f"/api/jobs/{jid}/download/mp3").status_code == 200


def test_ai_fx_with_mocked_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    def _mock_gemini(*args, **kwargs) -> AudioPlan:
        return AudioPlan(
            detected_language="ta",
            script_style="motivational",
            bgm_track="inspiring_pulse",
            bgm_volume_db=-18.0,
            summary="Mocked Tamil motivational clip.",
            planner_backend="mocked-gemini-3.5-flash-lite",
            segments=[
                SegmentPlan(
                    index=0,
                    start=0.0,
                    end=1.2,
                    text="வணக்கம் நண்பா!",
                    language="ta",
                    emotion="excited",
                    energy=0.8,
                    voice_effect="warm_reverb",
                    sfx_before="whoosh",
                    sfx_after="chime",
                )
            ],
        )

    monkeypatch.setattr("app.analyzer._analyze_direct_with_gemini", _mock_gemini)
    wav_bytes = _make_tiny_wav_bytes()
    with TestClient(app) as client:
        r = client.post(
            "/api/upload",
            files={"file": ("tamil.wav", wav_bytes, "audio/wav")},
            data={"enable_ai_fx": "true", "language_skill": "ta"},
        )
        assert r.status_code == 200
        jid = r.json()["job_id"]
        for _ in range(40):
            st = client.get(f"/api/jobs/{jid}").json()
            if st["status"] in ("done", "error"):
                break
            time.sleep(0.2)
        assert st["status"] == "done"
        assert st["plan"]["planner_backend"] == "mocked-gemini-3.5-flash-lite"
        assert st["plan"]["mix_settings"]["add_bgm"] is True
        assert st["plan"]["mix_settings"]["add_ai_effects"] is True


def test_watermark_and_muxer(tmp_path: Path) -> None:
    wav_bytes = _make_tiny_wav_bytes()
    mp4_bytes = _make_tiny_mp4_bytes(tmp_path)
    img_buf = io.BytesIO()
    Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8)).save(img_buf, format="PNG")

    with TestClient(app) as client:
        # 1. Create an enhanced audio job
        ar = client.post("/api/upload", files={"file": ("a.wav", wav_bytes, "audio/wav")})
        ajid = ar.json()["job_id"]
        for _ in range(40):
            ast = client.get(f"/api/jobs/{ajid}").json()
            if ast["status"] in ("done", "error"):
                break
            time.sleep(0.2)
        assert ast["status"] == "done"

        # 2. Process tiny MP4 through watermark remover
        wr = client.post(
            "/api/watermark/process",
            files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
            data={"generate_captions": "false"},
        )
        assert wr.status_code == 200
        wm_id = wr.json()["wm_id"]
        for _ in range(50):
            wst = client.get(f"/api/watermark/jobs/{wm_id}").json()
            if wst["status"] in ("done", "error"):
                break
            time.sleep(0.25)
        assert wst["status"] == "done"

        # 3. Merge cleaned video + enhanced audio
        mr = client.post(
            "/api/mux/merge",
            data={"wm_id": wm_id, "audio_job_id": ajid, "send_to_mobile": "true"},
        )
        assert mr.status_code == 200, mr.text
        mdata = mr.json()
        assert client.get(mdata["download_url"]).status_code == 200
        assert client.get("/api/transfer/latest").json()["transfer"]["transfer_id"] == mdata["transfer_id"]


def test_ass_subtitles_noto_fonts(tmp_path: Path) -> None:
    import os
    from app.dsp_engine import generate_ass_subtitles, get_noto_font_for_language

    expected_ta = "Nirmala UI" if os.name == "nt" else "Noto Sans Tamil"
    assert get_noto_font_for_language("ta") == expected_ta
    assert get_noto_font_for_language("en") == "Noto Sans"

    ass_out = tmp_path / "tamil.ass"
    segs = [SegmentPlan(index=0, start=0.0, end=1.5, text="வணக்கம்", language="ta")]
    generate_ass_subtitles(segs, "ta", ass_out)
    content = ass_out.read_text(encoding="utf-8")
    assert expected_ta in content
    assert "வணக்கம்" in content


def test_silence_trimmer_150ms_padding() -> None:
    from app.dsp_engine import trim_silence

    sr = 44100
    # 0.5s tone + 1.5s silence + 0.5s tone => trimmed should remove ~1.2s while keeping 150ms pad on each side
    t_tone = np.linspace(0, 0.5, int(0.5 * sr), dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 220 * t_tone))[:, None]
    tone = np.repeat(tone, 2, axis=1)
    silence = np.zeros((int(1.5 * sr), 2), dtype=np.float32)
    clip = np.concatenate([tone, silence, tone], axis=0)

    trimmed = trim_silence(clip, sr=sr, pad_ms=150, min_silence_ms=450)
    # Original = 2.5s; kept = 0.5s + 0.15s + 0.15s + 0.5s = ~1.3s
    assert 1.15 * sr <= len(trimmed) <= 1.45 * sr


def test_loudnorm_lufs_presets() -> None:
    from app.config import LOUDNORM_PRESETS
    from app.dsp_engine import get_loudnorm_filter

    assert "reels_youtube" in LOUDNORM_PRESETS
    assert "podcast" in LOUDNORM_PRESETS
    assert "loud_punch" in LOUDNORM_PRESETS
    assert "broadcast" in LOUDNORM_PRESETS
    assert get_loudnorm_filter("podcast") == "loudnorm=I=-16:TP=-1.5:LRA=11"
    assert get_loudnorm_filter("unknown_fallback") == "loudnorm=I=-14:TP=-1.0:LRA=11"


def test_loudnorm_ebur128_within_1_lu(tmp_path: Path) -> None:
    from app.dsp_engine import _apply_two_pass_loudnorm, measure_ebur128_lufs

    sr = 44100
    t = np.linspace(0, 6.0, sr * 6, dtype=np.float32)
    # Speech-like modulated tone at ~-24 dBFS
    sig = 0.08 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t))
    in_wav = tmp_path / "in.wav"
    out_mp3 = tmp_path / "out_podcast.mp3"
    sf.write(str(in_wav), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")

    _apply_two_pass_loudnorm(in_wav, out_mp3, preset_key="podcast")
    measured = measure_ebur128_lufs(out_mp3)
    assert abs(measured - (-16.0)) <= 1.0, f"Expected -16.0 ±1 LU, got {measured} LUFS"


def test_auto_ducking_drops_bgm_at_least_8db(tmp_path: Path) -> None:
    from app.dsp_engine import duck_bgm_with_ffmpeg

    sr = 44100
    n_total = sr * 4
    t = np.linspace(0, 4.0, n_total, dtype=np.float32)
    bgm = 0.25 * np.sin(2 * np.pi * 150 * t)

    voice = np.zeros(n_total, dtype=np.float32)
    # Active voice from 1.5s to 3.0s
    voice[int(1.5 * sr) : int(3.0 * sr)] = 0.55 * np.sin(2 * np.pi * 300 * t[int(1.5 * sr) : int(3.0 * sr)])

    bgm_wav = tmp_path / "bgm.wav"
    voice_wav = tmp_path / "voice.wav"
    ducked_wav = tmp_path / "ducked.wav"
    sf.write(str(bgm_wav), np.stack([bgm, bgm], axis=1), sr, subtype="PCM_16")
    sf.write(str(voice_wav), np.stack([voice, voice], axis=1), sr, subtype="PCM_16")

    duck_bgm_with_ffmpeg(
        bgm_wav, voice_wav, ducked_wav, threshold=0.015, ratio=10.0, attack_ms=20.0, release_ms=500.0, target_duck_db=12.0
    )
    ducked, _ = sf.read(str(ducked_wav), dtype="float32")
    mono = np.mean(ducked, axis=1)

    rms_idle = float(np.sqrt(np.mean(mono[int(0.2 * sr) : int(1.2 * sr)] ** 2)))
    rms_active = float(np.sqrt(np.mean(mono[int(1.7 * sr) : int(2.8 * sr)] ** 2)))
    drop_db = 20.0 * np.log10(max(rms_idle, 1e-8) / max(rms_active, 1e-8))
    assert 8.0 <= drop_db <= 16.0, f"Expected 8-16 dB BGM ducking, got {drop_db:.2f} dB"


def test_auto_ducking_real_music_mix(tmp_path: Path) -> None:
    from app.dsp_engine import duck_bgm_with_ffmpeg

    real_bgm = Path("assets/bgm/chill_ambient.wav")
    assert real_bgm.exists(), "Expected real BGM asset assets/bgm/chill_ambient.wav"
    bgm_arr, bgm_sr = sf.read(str(real_bgm), dtype="float32")
    if bgm_arr.ndim == 1:
        bgm_arr = np.stack([bgm_arr, bgm_arr], axis=1)
    n_total = bgm_sr * 4
    bgm_clip = bgm_arr[:n_total]

    t = np.linspace(0, 4.0, n_total, dtype=np.float32)
    voice = np.zeros(n_total, dtype=np.float32)
    voice[int(1.5 * bgm_sr) : int(3.0 * bgm_sr)] = 0.55 * np.sin(
        2 * np.pi * 260 * t[int(1.5 * bgm_sr) : int(3.0 * bgm_sr)]
    )

    bgm_wav = tmp_path / "real_bgm.wav"
    voice_wav = tmp_path / "voice.wav"
    ducked_wav = tmp_path / "real_ducked.wav"
    sf.write(str(bgm_wav), bgm_clip, bgm_sr, subtype="PCM_16")
    sf.write(str(voice_wav), np.stack([voice, voice], axis=1), bgm_sr, subtype="PCM_16")

    duck_bgm_with_ffmpeg(
        bgm_wav, voice_wav, ducked_wav, threshold=0.015, ratio=10.0, attack_ms=20.0, release_ms=500.0, target_duck_db=12.0
    )
    ducked, _ = sf.read(str(ducked_wav), dtype="float32")
    mono = np.mean(ducked, axis=1)
    rms_idle = float(np.sqrt(np.mean(mono[int(0.2 * bgm_sr) : int(1.2 * bgm_sr)] ** 2)))
    rms_active = float(np.sqrt(np.mean(mono[int(1.7 * bgm_sr) : int(2.8 * bgm_sr)] ** 2)))
    drop_db = 20.0 * np.log10(max(rms_idle, 1e-8) / max(rms_active, 1e-8))
    assert 8.0 <= drop_db <= 16.0, f"Expected 8-16 dB real-music ducking, got {drop_db:.2f} dB"


def test_word_highlight_ass_captions_and_burn(tmp_path: Path) -> None:
    import re
    from app.dsp_engine import generate_word_highlight_ass, mux_video_and_audio

    segs = [
        {
            "start": 0.0,
            "end": 3.0,
            "text": "5 வருஷம் முன்னாடி இருந்த எனக்காக ஒரு சின்ன நோட்டு இது.",
        },
        {
            "start": 3.0,
            "end": 6.0,
            "text": "நீ நல்லாதான் பண்ணிருக்க.",
        },
    ]
    ass_path = tmp_path / "karaoke.ass"
    generate_word_highlight_ass(segs, language="ta", out_ass=ass_path)
    content = ass_path.read_text(encoding="utf-8")

    assert "PlayResX: 1080" in content
    assert "PlayResY: 1920" in content
    assert ("Nirmala UI" in content) or ("Noto Sans Tamil" in content)
    assert re.search(r"\{\\kf\d+\}", content), "Expected \\kf karaoke highlight tags"
    assert re.search(r"Dialogue: 0,\d+:\d{2}:\d{2}\.\d{2},\d+:\d{2}:\d{2}\.\d{2},", content)

    # Burn onto real clip if present (otherwise synthetic 9:16 clip)
    real_vid = Path("outputs/_watermark/d02ddf8185/clean_17th full.mp4")
    if real_vid.exists():
        vid_in = real_vid
    else:
        vid_in = tmp_path / "vert.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=540x960:d=2", "-c:v", "libx264", str(vid_in)],
            capture_output=True,
            check=True,
        )

    audio_in = tmp_path / "a.wav"
    sf.write(str(audio_in), np.zeros((44100 * 2, 2), dtype=np.float32), 44100, subtype="PCM_16")
    out_mp4 = tmp_path / "burned.mp4"
    mux_video_and_audio(vid_in, audio_in, out_mp4, ass_path=ass_path)
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000


def _ffprobe_stream_info(path: Path) -> dict:
    import json

    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,sample_rate,channels",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    return json.loads(out)


def test_reframe_skips_if_already_9_16(tmp_path: Path) -> None:
    from app.dsp_engine import reframe_to_9_16

    vid_in = tmp_path / "already_9_16.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=navy:s=540x960:d=1", "-c:v", "libx264", str(vid_in)],
        capture_output=True,
        check=True,
    )
    out_mp4 = tmp_path / "out.mp4"
    info = reframe_to_9_16(vid_in, out_mp4)
    assert info["reframed"] is False
    assert out_mp4.exists()


def test_reframe_crop_path_smoothness() -> None:
    from app.dsp_engine import smooth_crop_centers

    raw = [200.0] * 10 + [900.0] * 10 + [300.0] * 10
    smoothed = smooth_crop_centers(raw, max_step_px=12.0, ema_alpha=0.18)
    assert len(smoothed) == len(raw)
    diffs = [abs(smoothed[i] - smoothed[i - 1]) for i in range(1, len(smoothed))]
    assert max(diffs) <= 12.01, f"Jitter too high: max frame-to-frame shift={max(diffs):.2f}px"


def test_reframe_16_9_no_face_fallback_and_audio_unchanged(tmp_path: Path) -> None:
    from app.dsp_engine import reframe_to_9_16

    vid_in = tmp_path / "wide_16_9.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=1280x720:r=24:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(vid_in),
        ],
        capture_output=True,
        check=True,
    )
    out_mp4 = tmp_path / "reframed.mp4"
    info = reframe_to_9_16(vid_in, out_mp4, detect_every_n=6)
    assert info["reframed"] is True
    assert info["used_face_tracking"] is False

    probe = _ffprobe_stream_info(out_mp4)
    v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
    a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
    assert v_streams and v_streams[0]["width"] == 1080 and v_streams[0]["height"] == 1920
    assert a_streams and int(a_streams[0]["sample_rate"]) == 44100


def test_reframe_blur_bg_wide_shot(tmp_path: Path) -> None:
    from app.dsp_engine import reframe_to_9_16

    vid_in = tmp_path / "wide_blur.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=24:duration=1.5",
            "-c:v",
            "libx264",
            str(vid_in),
        ],
        capture_output=True,
        check=True,
    )
    out_mp4 = tmp_path / "reframed_blur.mp4"
    info = reframe_to_9_16(vid_in, out_mp4, blur_bg=True)
    assert info["reframed"] is True
    probe = _ffprobe_stream_info(out_mp4)
    v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
    assert v_streams and v_streams[0]["width"] == 1080 and v_streams[0]["height"] == 1920


def test_reframe_before_caption_burn(tmp_path: Path) -> None:
    from app.dsp_engine import generate_word_highlight_ass, mux_video_and_audio

    vid_in = tmp_path / "wide_cap.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=1280x720:d=2", "-c:v", "libx264", str(vid_in)],
        capture_output=True,
        check=True,
    )
    audio_in = tmp_path / "a.wav"
    sf.write(str(audio_in), np.zeros((44100 * 2, 2), dtype=np.float32), 44100, subtype="PCM_16")
    ass_path = tmp_path / "cap.ass"
    generate_word_highlight_ass([{"start": 0.0, "end": 2.0, "text": "வணக்கம் நண்பா"}], "ta", ass_path)

    out_mp4 = tmp_path / "reframed_burned.mp4"
    mux_video_and_audio(vid_in, audio_in, out_mp4, ass_path=ass_path, auto_reframe=True)
    probe = _ffprobe_stream_info(out_mp4)
    v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
    assert v_streams and v_streams[0]["width"] == 1080 and v_streams[0]["height"] == 1920


def test_platform_export_presets_and_ffprobe_validation(tmp_path: Path) -> None:
    from app.dsp_engine import PLATFORM_EXPORT_PRESETS, export_for_platform, validate_export_ffprobe

    for key in ("youtube_shorts", "instagram_reels", "youtube_long", "whatsapp_status"):
        assert key in PLATFORM_EXPORT_PRESETS

    vid_in = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=2", "-c:v", "libx264", str(vid_in)],
        capture_output=True,
        check=True,
    )
    audio_in = tmp_path / "a.wav"
    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, dtype=np.float32)
    sig = 0.2 * np.sin(2 * np.pi * 220 * t)
    sf.write(str(audio_in), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")

    for preset in ("youtube_shorts", "instagram_reels", "youtube_long", "whatsapp_status"):
        out_mp4 = tmp_path / f"out_{preset}.mp4"
        probe = export_for_platform(vid_in, audio_in, out_mp4, preset_key=preset)
        assert out_mp4.exists()
        assert probe["video_codec"] == "h264"
        assert probe["pix_fmt"] == "yuv420p"
        assert probe["audio_codec"] == "aac"
        assert probe["fps"] == 30.0
        validate_export_ffprobe(out_mp4, preset)


def test_platform_export_fails_loudly_when_limit_exceeded(tmp_path: Path) -> None:
    from app.dsp_engine import validate_export_ffprobe

    # Create a 95s video and validate against whatsapp_status (90s limit) -> must fail loudly
    long_vid = tmp_path / "too_long_wa.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=720x1280:r=30:d=95",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo:d=95",
            "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-shortest",
            str(long_vid),
        ],
        capture_output=True,
        check=True,
    )
    with pytest.raises(ValueError, match="duration"):
        validate_export_ffprobe(long_vid, "whatsapp_status")


def test_whatsapp_90s_stays_under_16mb(tmp_path: Path) -> None:
    from app.dsp_engine import export_for_platform

    vid_in = tmp_path / "src_90s.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=720x1280:rate=30:duration=90",
            "-c:v", "libx264", "-preset", "ultrafast",
            str(vid_in),
        ],
        capture_output=True,
        check=True,
    )
    audio_in = tmp_path / "a_90s.wav"
    sr = 16000
    t = np.linspace(0, 90.0, sr * 90, dtype=np.float32)
    sig = 0.2 * np.sin(2 * np.pi * 220 * t)
    sf.write(str(audio_in), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")

    out_mp4 = tmp_path / "wa_90s.mp4"
    probe = export_for_platform(vid_in, audio_in, out_mp4, preset_key="whatsapp_status", auto_reframe=False)
    assert probe["size_mb"] <= 16.0, f"90s WhatsApp Status exceeded 16 MB: {probe['size_mb']} MB"


def test_optional_pin_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    from app import server

    wav_path = tmp_path / "pin_test.wav"
    sf.write(str(wav_path), np.zeros((16000, 1), dtype=np.float32), 16000, subtype="PCM_16")
    client = TestClient(server.app)

    server._PIN_FAILURES.clear()
    monkeypatch.setenv("PAKKA_PIN", "secret12")

    # /health stays open without PIN
    assert client.get("/health").status_code == 200

    # All /api/* route groups require X-Pakka-Pin header (not query param)
    for method, url in [
        ("GET", "/api/info"),
        ("GET", "/api/jobs"),
        ("GET", "/api/jobs/missing/subtitles.ass"),
        ("POST", "/api/watermark/jobs/missing/caption-seo"),
        ("GET", "/api/batch/missing"),
        ("GET", "/api/transfer/latest"),
    ]:
        server._PIN_FAILURES.clear()
        r = client.request(method, url)
        assert r.status_code == 401, f"Expected 401 on {method} {url}, got {r.status_code}"

    # ?pin= query param must NOT be accepted
    assert client.get("/api/info?pin=secret12").status_code == 401

    # After 5 failed attempts from same IP, rate limit returns 429
    server._PIN_FAILURES.clear()
    for _ in range(5):
        assert client.get("/api/info", headers={"X-Pakka-Pin": "wrong123"}).status_code == 401
    assert client.get("/api/info", headers={"X-Pakka-Pin": "wrong123"}).status_code == 429

    # Valid X-Pakka-Pin succeeds
    server._PIN_FAILURES.clear()
    assert client.get("/api/info", headers={"X-Pakka-Pin": "secret12"}).status_code == 200
    with wav_path.open("rb") as f:
        r_ok = client.post(
            "/api/upload",
            files={"file": ("pin_test.wav", f, "audio/wav")},
            headers={"X-Pakka-Pin": "secret12"},
        )
    assert r_ok.status_code == 200


def test_batch_upload_sequential_and_per_file_results(tmp_path: Path) -> None:
    import time
    from fastapi.testclient import TestClient
    from app.server import app

    sr = 16000
    t = np.linspace(0, 0.8, int(0.8 * sr), dtype=np.float32)
    w1 = tmp_path / "clip1.wav"
    w2 = tmp_path / "clip2.wav"
    sf.write(str(w1), 0.2 * np.sin(2 * np.pi * 220 * t), sr, subtype="PCM_16")
    sf.write(str(w2), 0.2 * np.sin(2 * np.pi * 330 * t), sr, subtype="PCM_16")

    with TestClient(app) as client:
        with w1.open("rb") as f1, w2.open("rb") as f2:
            r = client.post(
                "/api/batch/upload",
                files=[
                    ("files", ("clip1.wav", f1, "audio/wav")),
                    ("files", ("clip2.wav", f2, "audio/wav")),
                ],
                data={"language_skill": "en", "preferred_style": "storytelling"},
            )
        assert r.status_code == 200, r.text
        batch_id = r.json()["batch_id"]
        assert len(r.json()["items"]) == 2

        state = {}
        for _ in range(60):
            sr_res = client.get(f"/api/batch/{batch_id}")
            assert sr_res.status_code == 200
            state = sr_res.json()
            if state["status"] in ("done", "error"):
                break
            time.sleep(0.25)

        assert state["status"] == "done"
        assert all(it["status"] == "done" and it["progress_pct"] == 100 for it in state["items"])
        for it in state["items"]:
            assert client.get(it["download_wav_url"]).status_code == 200
        assert client.get(state["zip_url"]).status_code == 200


def test_batch_full_video_and_zip_download(tmp_path: Path) -> None:
    import io
    import time
    import zipfile
    from fastapi.testclient import TestClient
    from app.server import app

    v1 = tmp_path / "v1.mp4"
    v2 = tmp_path / "v2.mp4"
    for vp in (v1, v2):
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=540x960:d=1",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:d=1",
                "-c:v", "libx264", "-c:a", "aac",
                str(vp),
            ],
            capture_output=True,
            check=True,
        )

    with TestClient(app) as client:
        with v1.open("rb") as f1, v2.open("rb") as f2:
            r = client.post(
                "/api/batch/upload",
                files=[
                    ("files", ("v1.mp4", f1, "video/mp4")),
                    ("files", ("v2.mp4", f2, "video/mp4")),
                ],
                data={
                    "language_skill": "en",
                    "preferred_style": "storytelling",
                    "pipeline_mode": "full_video",
                    "platform_preset": "youtube_shorts",
                    "burn_captions": "false",
                    "auto_reframe": "false",
                },
            )
        assert r.status_code == 200, r.text
        batch_id = r.json()["batch_id"]

        state = {}
        for _ in range(90):
            state = client.get(f"/api/batch/{batch_id}").json()
            if state["status"] in ("done", "error"):
                break
            time.sleep(0.3)

        assert state["status"] == "done", state
        for it in state["items"]:
            assert it["download_video_url"]
            assert client.get(it["download_video_url"]).status_code == 200

        z_resp = client.get(state["zip_url"])
        assert z_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(z_resp.content)) as zf:
            names = zf.namelist()
            assert len(names) == 2 and all(n.endswith(".mp4") for n in names)


def test_signed_download_urls_with_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from fastapi.testclient import TestClient
    from app import server

    wav_path = tmp_path / "signed_test.wav"
    sr = 16000
    t = np.linspace(0, 0.8, int(0.8 * sr), dtype=np.float32)
    sf.write(str(wav_path), 0.2 * np.sin(2 * np.pi * 220 * t), sr, subtype="PCM_16")

    server._PIN_FAILURES.clear()
    monkeypatch.setenv("PAKKA_PIN", "secret12")

    with TestClient(server.app) as client:
        with wav_path.open("rb") as f:
            r = client.post(
                "/api/upload",
                files={"file": ("signed_test.wav", f, "audio/wav")},
                headers={"X-Pakka-Pin": "secret12"},
            )
        assert r.status_code == 200
        jid = r.json()["job_id"]

        job = {}
        for _ in range(40):
            job = client.get(f"/api/jobs/{jid}", headers={"X-Pakka-Pin": "secret12"}).json()
            if job["status"] in ("done", "error"):
                break
            time.sleep(0.25)
        assert job["status"] == "done"

        # Valid signed URLs work WITHOUT X-Pakka-Pin header
        for key in ("download_wav_url", "download_mp3_url", "subtitles_url"):
            url = job[key]
            assert "exp=" in url and "sig=" in url
            assert client.get(url).status_code == 200

        # Tampered sig fails with 401
        bad_sig = job["download_wav_url"][:-4] + "0000"
        assert client.get(bad_sig).status_code == 401

        # Expired exp fails with 401
        expired = server.sign_api_url(f"/api/jobs/{jid}/download/wav", ttl_s=-60)
        assert client.get(expired).status_code == 401

        # Refresh endpoint requires PIN and returns a fresh working signed URL
        assert client.get(f"/api/sign-url?path=/api/jobs/{jid}/download/wav").status_code == 401
        ref_r = client.get(
            f"/api/sign-url?path=/api/jobs/{jid}/download/wav",
            headers={"X-Pakka-Pin": "secret12"},
        )
        assert ref_r.status_code == 200
        fresh_url = ref_r.json()["url"]
        assert client.get(fresh_url).status_code == 200

        # Signing key must not equal PAKKA_PIN
        assert server.ensure_signing_key() != "secret12"

        # UI contains expired-link fallback message
        html = Path("static/index.html").read_text(encoding="utf-8")
        assert "Link expired, refresh" in html


def test_persistent_signing_key_generated_in_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import server

    monkeypatch.delenv("PAKKA_SIGNING_KEY", raising=False)
    monkeypatch.setenv("PAKKA_PIN", "secret12")
    fake_env = tmp_path / ".env"
    key1 = server.ensure_signing_key(env_path=fake_env)
    assert len(key1) == 64
    assert key1 != "secret12"
    assert f"PAKKA_SIGNING_KEY={key1}" in fake_env.read_text(encoding="utf-8")
    # Calling again returns the same persisted key
    assert server.ensure_signing_key(env_path=fake_env) == key1


def test_compute_audio_quality_metrics(tmp_path: Path) -> None:
    import soundfile as sf
    from app.dsp_engine import compute_audio_quality_metrics

    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    wav = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    p = tmp_path / "tone.wav"
    sf.write(str(p), wav, sr)

    metrics = compute_audio_quality_metrics(p)
    assert abs(metrics["duration_s"] - 1.5) < 0.05
    assert -13.0 < metrics["peak_dbfs"] < -11.0
    assert -16.0 < metrics["rms_dbfs"] < -14.0
    assert metrics["crest_factor_db"] > 2.5
    assert metrics["clipped_samples"] == 0
    assert metrics["integrated_lufs"] is not None


def test_health_and_safe_id_validation() -> None:
    from fastapi.testclient import TestClient
    from app.server import app

    with TestClient(app) as client:
        hr = client.get("/health")
        assert hr.status_code == 200
        data = hr.json()
        assert data["status"] == "ok"
        assert isinstance(data["ffmpeg"], bool)
        assert isinstance(data["jobs_count"], int)

        for bad in ("bad!id", "job..1", "job$x"):
            assert client.get(f"/api/jobs/{bad}/metrics").status_code == 400
            assert client.get(f"/api/jobs/{bad}/download/wav").status_code == 400
            assert client.get(f"/api/voice-clone/outputs/{bad}/download/wav").status_code == 400
            assert client.delete(f"/api/jobs/{bad}").status_code == 400


def test_job_metrics_delete_and_storage_cleanup(tmp_path: Path) -> None:
    import os
    import time
    import soundfile as sf
    from fastapi.testclient import TestClient
    from app.config import TRANSFERS_DIR
    from app.server import app

    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    wav = (0.2 * np.sin(2 * np.pi * 330.0 * t)).astype(np.float32)
    sample = tmp_path / "metrics_test.wav"
    sf.write(str(sample), wav, sr)

    stale_transfer = TRANSFERS_DIR / f"test_stale_{int(time.time())}"
    stale_transfer.mkdir(parents=True, exist_ok=True)
    stale_file = stale_transfer / "old.txt"
    stale_file.write_text("old", encoding="utf-8")
    old_ts = time.time() - 7200
    os.utime(stale_transfer, (old_ts, old_ts))
    os.utime(stale_file, (old_ts, old_ts))

    with TestClient(app) as client:
        with sample.open("rb") as fh:
            up = client.post(
                "/api/upload",
                files={"file": ("metrics_test.wav", fh, "audio/wav")},
                data={"add_bgm": "false", "add_ai_effects": "false"},
            )
        assert up.status_code == 200
        jid = up.json()["job_id"]

        for _ in range(30):
            jr = client.get(f"/api/jobs/{jid}")
            if jr.json()["status"] in ("done", "error"):
                break
            time.sleep(0.25)

        mr = client.get(f"/api/jobs/{jid}/metrics")
        assert mr.status_code == 200
        mdata = mr.json()
        assert mdata["job_id"] == jid
        assert "peak_dbfs" in mdata["audio_metrics"]

        sr_resp = client.get("/api/storage/summary")
        assert sr_resp.status_code == 200
        sdata = sr_resp.json()
        assert "total_mb" in sdata and "outputs_mb" in sdata

        dry = client.post("/api/maintenance/cleanup?max_age_hours=1&dry_run=true")
        assert dry.status_code == 200
        assert dry.json()["dry_run"] is True
        assert stale_transfer.exists()

        real = client.post("/api/maintenance/cleanup?max_age_hours=1&dry_run=false")
        assert real.status_code == 200
        assert not stale_transfer.exists()

        dr = client.delete(f"/api/jobs/{jid}")
        assert dr.status_code == 200
        assert dr.json()["deleted"] is True
        assert client.delete(f"/api/jobs/{jid}").status_code == 404


def test_caption_export(tmp_path, monkeypatch):
    from app import server
    from app.pipeline import JobRecord
    client = TestClient(app)
    job_id = "aa00112233"
    server.JOBS[job_id] = JobRecord(job_id, "test.wav")
    folder = server.OUTPUTS_DIR / job_id
    folder.mkdir()
    (folder / "pakka.wav").write_bytes(_make_tiny_wav_bytes())
    def fake(path, language_skill):
        assert language_skill == "ta" and path.name == "pakka.wav"
        return "ta", [{"text":"வணக்கம்", "start":0.015, "end":1.001}]
    monkeypatch.setattr("app.analyzer.transcribe_audio", fake)
    base = f"/api/jobs/{job_id}/captions/"
    assert client.post(base + "xx").status_code == 400
    assert "00:00:00,015 --> 00:00:01,001\nவணக்கம்" in client.post(base + "ta").text
    assert server.srt_time(3599.9999) == "01:00:00,000"


def test_single_echo_reduction():
    from app.dsp_engine import reduce_echo
    voice = np.random.default_rng(42).normal(0, .05, (3217, 2)).astype(np.float32)
    recorded = voice.copy()
    recorded[100:] += .3 * voice[:-100]
    assert reduce_echo(recorded, 1000, 100, 0) is recorded
    np.testing.assert_allclose(reduce_echo(recorded, 1000, 100, .3), voice, atol=1e-6)
