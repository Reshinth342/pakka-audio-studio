from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf


def _make_voice_wav(path: Path, f0_hz: float = 135.0, duration_s: float = 2.0, sr: int = 16000) -> Path:
    t = np.linspace(0, duration_s, int(sr * duration_s), dtype=np.float32)
    # Harmonic voice-like signal with fundamental f0_hz
    sig = 0.35 * np.sin(2 * np.pi * f0_hz * t) + 0.15 * np.sin(2 * np.pi * 2 * f0_hz * t)
    # Modulate amplitude like speech syllables
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
    sf.write(str(path), (sig * env).astype(np.float32), sr, subtype="PCM_16")
    return path


def test_create_voice_profile_extracts_f0_and_gender(tmp_path: Path) -> None:
    from app.voice_clone import create_voice_profile

    male_wav = _make_voice_wav(tmp_path / "male.wav", f0_hz=125.0)
    prof = create_voice_profile(male_wav, name="My Tamil Voice", profiles_dir=tmp_path / "profiles")
    assert prof["name"] == "My Tamil Voice"
    assert 95.0 <= prof["median_f0_hz"] <= 160.0
    assert prof["gender_hint"] == "male"
    assert Path(prof["reference_wav"]).exists()


def test_emotion_detection_and_content_creation_with_mocked_gemini(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.voice_clone import analyze_emotion_and_create_content, create_voice_profile

    wav = _make_voice_wav(tmp_path / "sample.wav", f0_hz=130.0)
    prof = create_voice_profile(wav, name="Creator", profiles_dir=tmp_path / "profiles")

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_resp = MagicMock(
        text=json.dumps(
            {
                "detected_emotion": "heartfelt",
                "emotion_reason": "Warm, steady cadence suitable for reflective storytelling.",
                "language": "ta",
                "script": "5 வருஷம் முன்னாடி இருந்த எனக்கு ஒரு சின்ன வார்த்தை. நீ நல்லாதான் பண்ணிருக்க.",
                "hook_line": "5 வருஷம் முன்னாடி இருந்த எனக்கு ஒரு சின்ன வார்த்தை.",
                "rate_pct": -4,
            },
            ensure_ascii=False,
        )
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_resp

    with patch("google.genai.Client", return_value=mock_client):
        res = analyze_emotion_and_create_content(
            prof,
            topic="Note to past self",
            language="ta",
            emotion_override="auto",
        )

    assert res["detected_emotion"] == "heartfelt"
    assert res["language"] == "ta"
    assert "5 வருஷம்" in res["script"]
    assert res["backend"] == "gemini-3.5-flash-lite"


def test_voice_clone_api_endpoints_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    from app import server

    monkeypatch.setattr(server, "VOICE_PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(server, "VOICE_CLONES_DIR", tmp_path / "clones")
    wav = _make_voice_wav(tmp_path / "my_voice.wav", f0_hz=130.0)

    # Mock edge-tts synthesis to write a valid MP3/WAV quickly without internet
    async def fake_synth(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
        raw = tmp_path / "tts_raw.wav"
        _make_voice_wav(raw, f0_hz=120.0, duration_s=1.5)
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-i", str(raw), str(out_mp3)], capture_output=True, check=True)

    with TestClient(server.app) as client, patch("app.voice_clone._run_edge_tts", side_effect=fake_synth):
        with wav.open("rb") as f:
            r_prof = client.post(
                "/api/voice-clone/profiles",
                files={"file": ("my_voice.wav", f, "audio/wav")},
                data={"name": "Reshi Voice"},
            )
        assert r_prof.status_code == 200, r_prof.text
        prof_id = r_prof.json()["profile_id"]

        r_gen = client.post(
            "/api/voice-clone/generate-script",
            data={"profile_id": prof_id, "topic": "Never give up", "language": "en", "emotion": "motivational"},
        )
        assert r_gen.status_code == 200, r_gen.text
        script_txt = r_gen.json()["script"]
        assert len(script_txt) > 10

        r_syn = client.post(
            "/api/voice-clone/synthesize",
            data={
                "profile_id": prof_id,
                "script": script_txt,
                "language": "en",
                "emotion": "motivational",
            },
        )
        assert r_syn.status_code == 200, r_syn.text
        sdata = r_syn.json()
        assert client.get(sdata["download_mp3_url"]).status_code == 200
        assert client.get(sdata["download_wav_url"]).status_code == 200


def test_voice_clone_from_old_recording_and_angry_tone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    from app import server

    monkeypatch.setattr(server, "VOICE_PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(server, "VOICE_CLONES_DIR", tmp_path / "clones")
    old_job_dir = tmp_path / "outputs" / "old123"
    old_job_dir.mkdir(parents=True, exist_ok=True)
    # High-energy recording -> offline tone_hint detects angry/intense
    t = np.linspace(0, 1.5, int(16000 * 1.5), dtype=np.float32)
    loud_sig = 0.5 * np.sin(2 * np.pi * 140.0 * t)
    sf.write(str(old_job_dir / "pakka.wav"), loud_sig, 16000, subtype="PCM_16")
    monkeypatch.setattr(server, "OUTPUTS_DIR", tmp_path / "outputs")

    with TestClient(server.app) as client:
        r_prof = client.post(
            "/api/voice-clone/profiles",
            data={"name": "Old Angry Rec", "audio_job_id": "old123"},
        )
        assert r_prof.status_code == 200, r_prof.text
        prof = r_prof.json()
        assert "angry" in prof["tone_hint"]

        r_gen = client.post(
            "/api/voice-clone/generate-script",
            data={"profile_id": prof["profile_id"], "language": "ta", "emotion": "auto"},
        )
        assert r_gen.status_code == 200
        assert r_gen.json()["detected_emotion"] == "intense_angry"


def test_style_bank_ingestion_and_speaking_dna(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.voice_clone import EMOTION_BUCKETS, analyze_emotion_and_create_content, ingest_voice_bank

    monkeypatch.setenv("PAKKA_SKIP_WHISPER_IN_BANK", "1")
    w1 = _make_voice_wav(tmp_path / "rec1.wav", f0_hz=125.0, duration_s=2.0)
    w2 = _make_voice_wav(tmp_path / "rec2.wav", f0_hz=140.0, duration_s=2.0)

    bank = ingest_voice_bank(
        profile_name="Reshi Reels",
        job_ids_or_paths=[w1, w2],
        profiles_dir=tmp_path / "profiles",
    )
    bank_json = tmp_path / "profiles" / "reshi_reels" / "bank_index.json"
    assert bank_json.exists()
    assert len(bank["clips"]) >= 2
    for clip in bank["clips"]:
        assert clip["emotion"] in EMOTION_BUCKETS
        for key in ("median_f0_hz", "f0_range_hz", "acoustic_rms", "words_per_minute", "avg_pause_ms"):
            assert key in clip

    # Inject transcript into clip & verify Speaking DNA is injected into Gemini prompt
    bank["clips"][0]["transcript"] = "நான் சொல்ல வந்தது புரிஞ்சிருக்கும்னு நினைக்கிறேன்."
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    captured_prompts: list[str] = []

    def fake_gen(**kwargs):
        c = kwargs["contents"]
        assert isinstance(c, str)
        captured_prompts.append(c)
        return MagicMock(
            text=json.dumps(
                {
                    "detected_emotion": "calm_reflective",
                    "emotion_reason": "Calm evening tone",
                    "language": "ta",
                    "hook_line": "நான் சொல்ல வந்தது இதுதான்.",
                    "script": "நான் சொல்ல வந்தது இதுதான். நீ நல்லாதான் பண்ணிருக்க.",
                    "rate_pct": -3,
                },
                ensure_ascii=False,
            )
        )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_gen
    with patch("google.genai.Client", return_value=mock_client):
        res = analyze_emotion_and_create_content(bank, topic="Evening reflection", language="ta")
    assert res["used_speaking_dna"] is True
    assert "நான் சொல்ல வந்தது புரிஞ்சிருக்கும்னு நினைக்கிறேன்." in captured_prompts[0]


def test_plan_monologue_delivery_json_and_offline_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.voice_clone import EMOTION_BUCKETS, plan_monologue_delivery

    script = "First sentence here. Second angry line! Third calm closing thought."

    # Offline fallback (no GEMINI_API_KEY)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    off = plan_monologue_delivery(script, profile_name="reshi_reels", language="en")
    assert off["backend"] == "offline-punctuation"
    assert len(off["beats"]) == 3
    for b in off["beats"]:
        assert b["emotion"] in EMOTION_BUCKETS
        assert b["rate"].endswith("%")
        assert isinstance(b["pause_after_ms"], int)

    # Mocked Gemini JSON
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = MagicMock(
        text=json.dumps(
            [
                {"text": "First sentence here.", "emotion": "storytelling", "rate": "+0%", "pause_after_ms": 350},
                {"text": "Second angry line!", "emotion": "intense_angry", "rate": "+5%", "pause_after_ms": 500},
                {"text": "Third calm closing thought.", "emotion": "calm_reflective", "rate": "-5%", "pause_after_ms": 300},
            ]
        )
    )
    with patch("google.genai.Client", return_value=mock_client):
        onl = plan_monologue_delivery(script, profile_name="reshi_reels", language="en")
    assert len(onl["beats"]) == 3
    assert onl["beats"][1]["emotion"] == "intense_angry"


def test_synthesize_monologue_beats_stitching_and_14_lufs(tmp_path: Path) -> None:
    import subprocess
    from app.dsp_engine import measure_ebur128_lufs
    from app.voice_clone import ingest_voice_bank, synthesize_monologue_beats

    # Build a small bank (skip Whisper for fast unit test)
    w1 = _make_voice_wav(tmp_path / "ref.wav", f0_hz=130.0, duration_s=1.5)
    with patch.dict("os.environ", {"PAKKA_SKIP_WHISPER_IN_BANK": "1"}):
        bank = ingest_voice_bank("Reshi", [w1], profiles_dir=tmp_path / "profiles")

    async def fake_synth(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
        raw = tmp_path / f"raw_{abs(hash(text)) % 9999}.wav"
        _make_voice_wav(raw, f0_hz=125.0, duration_s=1.2)
        subprocess.run(["ffmpeg", "-y", "-i", str(raw), str(out_mp3)], capture_output=True, check=True)

    beats = [
        {"text": "Beat one.", "emotion": "storytelling", "rate": "+0%", "pause_after_ms": 300},
        {"text": "Beat two.", "emotion": "motivational", "rate": "+5%", "pause_after_ms": 250},
    ]

    out_dir = tmp_path / "monologue_out"
    with patch("app.voice_clone._run_edge_tts", side_effect=fake_synth):
        res = synthesize_monologue_beats(
            beats=beats,
            profile=bank,
            language="en",
            out_dir=out_dir,
            backend="draft_edge_tts",
            add_ambient=True,
        )

    master_wav = Path(res["master_wav"])
    master_mp3 = Path(res["master_mp3"])
    assert master_wav.exists() and master_mp3.exists()
    lufs = measure_ebur128_lufs(master_mp3)
    assert abs(lufs - (-14.0)) <= 1.5, f"Expected ~-14 LUFS, got {lufs}"

    # Master Mode (OpenVoice v2 Hook) fails cleanly if weights or openvoice package not installed
    with pytest.raises(RuntimeError, match="not installed"):
        synthesize_monologue_beats(beats=beats, profile=bank, language="en", out_dir=out_dir, backend="openvoice_v2")


def test_openvoice_v2_converter_hook_mocked(tmp_path: Path) -> None:
    import subprocess
    from app.dsp_engine import measure_ebur128_lufs
    from app.voice_clone import ingest_voice_bank, synthesize_monologue_beats

    w1 = _make_voice_wav(tmp_path / "ref.wav", f0_hz=130.0, duration_s=1.5)
    with patch.dict("os.environ", {"PAKKA_SKIP_WHISPER_IN_BANK": "1"}):
        bank = ingest_voice_bank("ReshiOV2", [w1], profiles_dir=tmp_path / "profiles")

    ckpt_dir = tmp_path / "ov2" / "converter"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")
    (ckpt_dir / "checkpoint.pth").write_bytes(b"fake-ckpt")

    convert_calls: list[dict] = []

    class FakeConverter:
        def extract_se(self, paths):
            return [0.1, 0.2]

        def convert(self, audio_src_path: str, src_se, tgt_se, output_path: str):
            convert_calls.append({"src": audio_src_path, "out": output_path})
            _make_voice_wav(Path(output_path), f0_hz=130.0, duration_s=1.2)

    async def fake_synth(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
        raw = tmp_path / f"ov2_raw_{abs(hash(text)) % 9999}.wav"
        _make_voice_wav(raw, f0_hz=120.0, duration_s=1.2)
        subprocess.run(["ffmpeg", "-y", "-i", str(raw), str(out_mp3)], capture_output=True, check=True)

    beats = [
        {"text": "First beat.", "emotion": "storytelling", "rate": "+0%", "pause_after_ms": 250},
        {"text": "Second beat.", "emotion": "motivational", "rate": "+5%", "pause_after_ms": 250},
    ]
    out_dir = tmp_path / "ov2_out"
    with (
        patch("app.voice_clone._run_edge_tts", side_effect=fake_synth),
        patch("app.voice_clone._load_openvoice_converter", return_value=(FakeConverter(), "cpu")),
    ):
        res = synthesize_monologue_beats(
            beats=beats,
            profile=bank,
            language="en",
            out_dir=out_dir,
            backend="openvoice_v2",
            openvoice_weights_dir=tmp_path / "ov2",
        )

    assert len(convert_calls) == 2
    assert Path(res["master_wav"]).exists()
    lufs = measure_ebur128_lufs(Path(res["master_mp3"]))
    assert abs(lufs - (-14.0)) <= 1.5


def test_mux_instagram_word_highlight_captions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    from fastapi.testclient import TestClient
    from app import server

    monkeypatch.setattr(server, "VOICE_PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(server, "VOICE_CLONES_DIR", tmp_path / "clones")
    monkeypatch.setattr(server, "TRANSFERS_DIR", tmp_path / "transfers")
    monkeypatch.setenv("PAKKA_SKIP_WHISPER_IN_MUX", "1")

    wav = _make_voice_wav(tmp_path / "my_voice.wav", f0_hz=130.0, duration_s=1.5)

    async def fake_synth(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
        raw = tmp_path / "tts_ig.wav"
        _make_voice_wav(raw, f0_hz=125.0, duration_s=1.5)
        subprocess.run(["ffmpeg", "-y", "-i", str(raw), str(out_mp3)], capture_output=True, check=True)

    with TestClient(server.app) as client, patch("app.voice_clone._run_edge_tts", side_effect=fake_synth):
        with wav.open("rb") as f:
            r_prof = client.post("/api/voice-clone/profiles", files={"file": ("v.wav", f, "audio/wav")}, data={"name": "IG"})
        pid = r_prof.json()["profile_id"]

        beats = [{"text": "வணக்கம் நண்பா இது ஒரு சின்ன பதிவு.", "emotion": "storytelling", "rate": "+0%", "pause_after_ms": 200}]
        r_ren = client.post(
            "/api/voice-clone/render-monologue",
            data={"profile_id": pid, "beats_json": json.dumps(beats, ensure_ascii=False), "language": "ta"},
        )
        assert r_ren.status_code == 200, r_ren.text
        ajid = r_ren.json()["audio_job_id"]

        r_ig = client.post(
            "/api/voice-clone/mux-instagram",
            data={"audio_job_id": ajid, "language": "ta", "platform_preset": "instagram_reels"},
        )
        assert r_ig.status_code == 200, r_ig.text
        ig_data = r_ig.json()
        assert ig_data["width"] == 1080 and ig_data["height"] == 1920
        assert client.get(ig_data["download_url"]).status_code == 200
        ass_file = server.OUTPUTS_DIR / ajid / "monologue_captions.ass"
        assert ass_file.exists() and "\\kf" in ass_file.read_text(encoding="utf-8")


def test_style_bank_api_live_logs_polling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from fastapi.testclient import TestClient
    from app import server

    monkeypatch.setattr(server, "VOICE_PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setenv("PAKKA_SKIP_WHISPER_IN_BANK", "1")
    wav = _make_voice_wav(tmp_path / "sample.wav", f0_hz=130.0, duration_s=1.5)

    with TestClient(server.app) as client:
        with wav.open("rb") as f:
            r = client.post(
                "/api/voice-clone/style-bank",
                files=[("files", ("sample.wav", f, "audio/wav"))],
                data={"profile_name": "LogTest"},
            )
        assert r.status_code == 200, r.text
        bjid = r.json()["bank_job_id"]

        st = {}
        for _ in range(40):
            st = client.get(f"/api/voice-clone/style-bank/jobs/{bjid}").json()
            if st["status"] in ("done", "error"):
                break
            time.sleep(0.2)

        assert st["status"] == "done", st
        assert len(st["logs"]) >= 3
        assert any("[DONE]" in ln for ln in st["logs"])


def test_openvoice_status_preview_and_skip_ai(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    from fastapi.testclient import TestClient
    from app import server
    from app.voice_clone import analyze_emotion_and_create_content, create_voice_profile

    wav = _make_voice_wav(tmp_path / "v.wav", f0_hz=130.0, duration_s=1.5)
    prof = create_voice_profile(wav, name="SkipAI", profiles_dir=tmp_path / "profiles")

    # Skip AI preserves exact user script
    res = analyze_emotion_and_create_content(
        prof, language="ta", emotion_override="storytelling", skip_ai=True, custom_script="என் சொந்த வரிகள் இது."
    )
    assert res["backend"] == "user-script"
    assert res["script"] == "என் சொந்த வரிகள் இது."

    monkeypatch.setattr(server, "VOICE_PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(server, "VOICE_CLONES_DIR", tmp_path / "clones")

    async def fake_synth(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
        raw = tmp_path / "prev_raw.wav"
        _make_voice_wav(raw, f0_hz=125.0, duration_s=1.2)
        subprocess.run(["ffmpeg", "-y", "-i", str(raw), str(out_mp3)], capture_output=True, check=True)

    with TestClient(server.app) as client, patch("app.voice_clone._run_edge_tts", side_effect=fake_synth):
        ov_r = client.get("/api/voice-clone/openvoice-status")
        assert ov_r.status_code == 200
        assert "weights_ready" in ov_r.json()

        sb_r = client.get("/api/voice-clone/style-bank/status")
        assert sb_r.status_code == 200

        pr_r = client.post(
            "/api/voice-clone/preview",
            data={"profile_id": prof["profile_id"], "language": "en", "emotion": "calm_reflective", "backend": "auto"},
        )
        assert pr_r.status_code == 200, pr_r.text
        assert client.get(pr_r.json()["download_mp3_url"]).status_code == 200


def test_speaker_recognition_and_voice_only_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    from app import server
    from app.voice_clone import (
        extract_speaker_signature,
        ingest_voice_bank,
        speaker_similarity,
        verify_speaker_match,
    )

    monkeypatch.setenv("PAKKA_SKIP_WHISPER_IN_BANK", "1")
    monkeypatch.setattr(server, "VOICE_PROFILES_DIR", tmp_path / "profiles")

    own_a = _make_voice_wav(tmp_path / "own_a.wav", f0_hz=135.0, duration_s=1.5)
    own_b = _make_voice_wav(tmp_path / "own_b.wav", f0_hz=138.0, duration_s=1.5)
    other_voice = _make_voice_wav(tmp_path / "other.wav", f0_hz=260.0, duration_s=1.5)

    sig_a = extract_speaker_signature(own_a)
    sig_b = extract_speaker_signature(own_b)
    sig_o = extract_speaker_signature(other_voice)
    assert len(sig_a) == 28
    assert speaker_similarity(sig_a, sig_b) > 0.85
    assert speaker_similarity(sig_a, sig_o) < speaker_similarity(sig_a, sig_b)

    bank = ingest_voice_bank(
        profile_name="OwnerOnly",
        job_ids_or_paths=[own_a, own_b, other_voice],
        profiles_dir=tmp_path / "profiles",
        enforce_speaker_match=True,
        min_similarity=0.80,
    )
    assert bank["rejected_non_matching_chunks"] >= 1
    assert len(bank["clips"]) >= 2

    m_own = verify_speaker_match(own_b, bank, threshold=0.80)
    m_other = verify_speaker_match(other_voice, bank, threshold=0.80)
    assert m_own["matched"] is True
    assert m_other["matched"] is False

    with TestClient(server.app) as client:
        with own_b.open("rb") as f:
            r1 = client.post("/api/voice-clone/verify-speaker", data={"profile_id": bank["profile_id"]}, files={"file": ("own.wav", f, "audio/wav")})
        assert r1.status_code == 200 and r1.json()["matched"] is True

        with other_voice.open("rb") as f:
            r2 = client.post("/api/voice-clone/verify-speaker", data={"profile_id": bank["profile_id"]}, files={"file": ("other.wav", f, "audio/wav")})
        assert r2.status_code == 200 and r2.json()["matched"] is False


def test_whisper_bank_model_is_cached_across_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import voice_clone

    monkeypatch.delenv("PAKKA_SKIP_WHISPER_IN_BANK", raising=False)
    monkeypatch.setenv("WHISPER_MODEL", "base")
    voice_clone._WHISPER_BANK_CACHE.clear()

    w1 = _make_voice_wav(tmp_path / "c1.wav", f0_hz=135.0, duration_s=1.0)
    w2 = _make_voice_wav(tmp_path / "c2.wav", f0_hz=140.0, duration_s=1.0)

    init_calls = 0

    class FakeModel:
        def transcribe(self, *args, **kwargs):
            return [MagicMock(text="hello world test")], None

    def fake_whisper_ctor(*args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return FakeModel()

    with patch("faster_whisper.WhisperModel", side_effect=fake_whisper_ctor):
        t1, wpm1 = voice_clone._transcribe_clip_whisper(w1)
        t2, wpm2 = voice_clone._transcribe_clip_whisper(w2)

    assert init_calls == 1
    assert t1 == "hello world test" and t2 == "hello world test"
    assert wpm1 > 0 and wpm2 > 0
