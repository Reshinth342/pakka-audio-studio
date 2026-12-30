"""TDD tests for the multimodal Whisper + FFmpeg frames + Gemini 3.5 Flash Lite SEO pipeline."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
import io


def _make_scene_mp4(tmp_path: Path) -> Path:
    """Create a tiny 2.5s MP4 with a sharp color scene change and silent audio."""
    out = tmp_path / "scene_clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=1280x720:d=1.2",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=1280x720:d=1.3",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-t",
            "2.5",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(out),
        ],
        capture_output=True,
        check=True,
    )
    return out


def test_whisper_transcript_cached_per_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import get_or_create_transcript

    clip = _make_scene_mp4(tmp_path)
    calls = {"n": 0}

    def _fake_whisper(wav_path: Path, **kw):
        calls["n"] += 1
        return "ta", [
            {"start": 0.0, "end": 1.2, "text": "வணக்கம் நண்பா"},
            {"start": 1.2, "end": 2.5, "text": "இன்று புதிய வீடியோ"},
        ], "whisper-cuda", {}

    monkeypatch.setattr("watermark_agent.caption_seo._transcribe_with_whisper", _fake_whisper)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    lang1, segs1, src1, inc1, _, _ = get_or_create_transcript(clip, cache_dir=cache_dir)
    lang2, segs2, src2, inc2, _, _ = get_or_create_transcript(clip, cache_dir=cache_dir)

    assert calls["n"] == 1
    assert lang1 == "ta" and lang2 == "ta"
    assert src1 == "whisper-cuda" and inc1 is False
    assert len(segs1) == 2 and segs1 == segs2
    assert (cache_dir / "transcript_cache.json").exists()


def test_extract_frames_evenly_and_scene_change(tmp_path: Path) -> None:
    from watermark_agent.caption_seo import extract_video_frames

    clip = _make_scene_mp4(tmp_path)
    frames = extract_video_frames(clip, min_frames=8, max_frames=12, max_size=768)
    assert 8 <= len(frames) <= 12
    for jb in frames:
        im = Image.open(io.BytesIO(jb))
        assert max(im.size) <= 768


def test_gemini_multimodal_seo_strict_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import CaptionSeoGenerator

    clip = _make_scene_mp4(tmp_path)
    monkeypatch.setattr(
        "watermark_agent.caption_seo.get_or_create_transcript",
        lambda *a, **kw: (
            "ta",
            [
                {"start": 0.0, "end": 1.2, "text": "வணக்கம் நண்பா"},
                {"start": 1.2, "end": 2.5, "text": "சென்னை மெரினா பீச்"},
            ],
            "whisper-cuda",
            False,
            100.0,
            {},
        ),
    )

    captured: dict = {}

    class _FakeModels:
        def generate_content(self, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            payload = {
                "topic_summary": "A morning walk vlog at Marina Beach in Chennai.",
                "visual_summary": "Blue sky and red-to-blue color transition frames.",
                "title_options": [
                    "சென்னை மெரினா பீச் | நண்பா Vlog",
                    "Marina Beach Chennai Morning Walk | Tamil Vlog",
                    "Chennai Marina Beach Vlog Vibes",
                ],
                "description": (
                    "Marina Beach Chennai morning walk experience in Tamil.\n"
                    "Sharing peaceful morning views and thoughts from the beach.\n"
                    "Like, comment, and subscribe for more Tamil vlogs!\n"
                    "#Chennai #MarinaBeach #TamilVlog #Shorts"
                ),
                "hashtags": ["#Chennai", "#MarinaBeach", "#TamilVlog", "#Shorts"],
                "tags": ["Chennai", "Marina Beach", "Tamil Vlog", "மெரினா பீச்"],
                "chapters": [],
                "thumbnail_text": "மெரினா பீச்!",
                "hook_line": "வணக்கம் நண்பா! சென்னை மெரினா பீச்",
                "language": "ta",
            }
            return SimpleNamespace(text=json.dumps(payload, ensure_ascii=False))

    class _FakeClient:
        def __init__(self, api_key: str):
            self.models = _FakeModels()

    monkeypatch.setattr("google.genai.Client", _FakeClient)
    monkeypatch.setenv("GEMINI_SEO_MODEL", "gemini-3.5-flash-lite")

    res = CaptionSeoGenerator().generate(clip, topic_hint="Reshi Tamil Vlogs", api_key="fake-key", cache_dir=tmp_path)
    assert captured["model"] == "gemini-3.5-flash-lite"
    assert getattr(captured["config"], "temperature", 1.0) <= 0.25
    assert getattr(captured["config"], "response_schema", None) is not None
    assert "Reshi Tamil Vlogs" in captured["contents"][0]
    # Prompt + 8-12 image parts
    assert len(captured["contents"]) >= 9

    d = res.to_dict()
    assert d["fallback_used"] is False
    assert d["topic_summary"]
    assert d["visual_summary"]
    assert len(d["title_options"]) == 3
    assert all(len(t) <= 60 for t in d["title_options"])
    assert 3 <= len(d["hashtags"]) <= 5
    # Short clip (< 60s) must return empty chapters
    assert d["chapters"] == []
    assert d["language"] == "ta"
    assert d["hook_line"]
    assert d["thumbnail_text"]


def test_long_video_transcript_chunking() -> None:
    from watermark_agent.caption_seo import chunk_transcript_segments

    # 80 segments (~6000 chars) -> should produce multiple bounded chunks, preserving start and end
    segs = [{"start": float(i * 5), "end": float(i * 5 + 4), "text": f"Segment number {i} talking about audio and video editing."} for i in range(80)]
    chunks = chunk_transcript_segments(segs, max_chars_per_chunk=1500)
    assert len(chunks) >= 3
    assert "Segment number 0" in chunks[0]
    assert "Segment number 79" in chunks[-1]


def test_validation_rules_and_retry_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import CaptionSeoGenerator, validate_seo_payload

    # Chapters validation: <60s rejects chapters; >=60s requires >=3 chapters >=10s apart
    errs_short = validate_seo_payload(
        {
            "topic_summary": "t",
            "visual_summary": "v",
            "title_options": ["Alpha First", "Beta Second", "Gamma Third"],
            "description": "d",
            "hashtags": ["#1", "#2", "#3"],
            "tags": ["x"],
            "chapters": [{"time": "0:00", "title": "Intro"}],
            "thumbnail_text": "hi",
            "hook_line": "hook",
            "language": "en",
        },
        duration_s=20.0,
        expected_language="en",
    )
    assert any("chapters" in e for e in errs_short)

    errs_long = validate_seo_payload(
        {
            "topic_summary": "t",
            "visual_summary": "v",
            "title_options": ["Alpha First", "Beta Second", "Gamma Third"],
            "description": "d",
            "hashtags": ["#1", "#2", "#3"],
            "tags": ["x"],
            "chapters": [
                {"time": "0:00", "title": "Intro"},
                {"time": "0:15", "title": "Body"},
                {"time": "0:30", "title": "Outro"},
            ],
            "thumbnail_text": "hi",
            "hook_line": "hook",
            "language": "en",
        },
        duration_s=75.0,
        expected_language="en",
    )
    assert errs_long == []

    # Distinct titles + Tamil script hook/thumbnail + language match post-check
    errs_dup = validate_seo_payload(
        {
            "topic_summary": "t",
            "visual_summary": "v",
            "title_options": ["Note To Self Tamil", "Tamil Note To Self", "Another Unique Title"],
            "description": "d",
            "hashtags": ["#1", "#2", "#3"],
            "tags": ["x"],
            "chapters": [],
            "thumbnail_text": "English Only",
            "hook_line": "English Hook",
            "language": "en",
        },
        duration_s=20.0,
        expected_language="ta",
    )
    assert any("distinct" in e for e in errs_dup)
    assert any("language" in e for e in errs_dup)
    assert any("hook_line" in e for e in errs_dup)
    assert any("thumbnail_text" in e for e in errs_dup)

    # Retry once when first Gemini response fails validation
    clip = _make_scene_mp4(tmp_path)
    monkeypatch.setattr("watermark_agent.caption_seo.get_or_create_transcript", lambda *a, **kw: ("en", [{"start": 0.0, "end": 2.0, "text": "Hello world"}], "whisper-cuda", False, 100.0, {}))
    calls = {"n": 0}

    class _RetryModels:
        def generate_content(self, model, contents, config):
            calls["n"] += 1
            if calls["n"] == 1:
                bad = {
                    "topic_summary": "Topic",
                    "visual_summary": "Visual",
                    "title_options": ["X" * 75, "Short 2", "Short 3"],
                    "description": "Desc",
                    "hashtags": ["#onlyone"],
                    "tags": ["tag1"],
                    "chapters": [],
                    "thumbnail_text": "Thumb",
                    "hook_line": "Hook",
                    "language": "en",
                }
                return SimpleNamespace(text=json.dumps(bad))
            good = {
                "topic_summary": "Topic",
                "visual_summary": "Visual",
                "title_options": ["Keyword First Valid Title", "Second Valid Title", "Third Valid Title"],
                "description": "Keyword sentence.\nSummary.\nLike & subscribe!\n#One #Two #Three",
                "hashtags": ["#One", "#Two", "#Three"],
                "tags": ["tag1", "tag2"],
                "chapters": [],
                "thumbnail_text": "Thumb",
                "hook_line": "Hook",
                "language": "en",
            }
            return SimpleNamespace(text=json.dumps(good))

    class _FakeClient:
        def __init__(self, api_key: str):
            self.models = _RetryModels()

    monkeypatch.setattr("google.genai.Client", _FakeClient)
    res = CaptionSeoGenerator().generate(clip, api_key="fake-key", cache_dir=tmp_path)
    assert calls["n"] == 2
    assert res.fallback_used is False
    assert res.title_options[0] == "Keyword First Valid Title"


def test_explicit_fallback_flag_when_gemini_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import CaptionSeoGenerator

    clip = _make_scene_mp4(tmp_path)
    monkeypatch.setattr("watermark_agent.caption_seo.get_or_create_transcript", lambda *a, **kw: ("en", [{"start": 0.0, "end": 2.0, "text": "Hello"}], "whisper-cuda", False, 100.0, {}))

    class _FailClient:
        def __init__(self, api_key: str):
            raise RuntimeError("Simulated API outage")

    monkeypatch.setattr("google.genai.Client", _FailClient)
    res = CaptionSeoGenerator().generate(clip, api_key="fake-key", cache_dir=tmp_path)
    assert res.fallback_used is True
    assert "Simulated API outage" in res.fallback_reason


def test_unknown_language_blocks_title_generation_until_confirmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import CaptionSeoGenerator

    clip = _make_scene_mp4(tmp_path)
    monkeypatch.setattr("watermark_agent.caption_seo.get_or_create_transcript", lambda *a, **kw: ("unknown", [], "none", True, 0.0, ""))

    res = CaptionSeoGenerator().generate(clip, api_key="fake-key", cache_dir=tmp_path)
    assert res.language == "unknown"
    assert res.needs_language_selection is True
    assert res.title_options == []


def test_gemini_503_backoff_and_secondary_model_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import _call_gemini_with_backoff

    monkeypatch.setattr("watermark_agent.caption_seo.time.sleep", lambda *_: None)
    seen_models: list[str] = []

    class _MockModels:
        def generate_content(self, model, contents, config):
            seen_models.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("503 UNAVAILABLE")
            return SimpleNamespace(text='{"ok": true}')

    client = SimpleNamespace(models=_MockModels())
    resp, used = _call_gemini_with_backoff(client, "gemini-3.5-flash-lite", ["hi"], None)
    assert used == "gemini-2.5-flash-lite"
    assert seen_models.count("gemini-3.5-flash-lite") == 3
    assert "gemini-2.5-flash-lite" in seen_models


def test_transcript_completeness_and_conditional_caching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import check_transcript_completeness, get_or_create_transcript

    # Late start (>1.5s) -> incomplete
    ok1, cov1, r1 = check_transcript_completeness([{"start": 4.0, "end": 19.0, "text": "hi"}], 19.0)
    assert ok1 is False and "1.5s" in r1

    # Low coverage (<80%) -> incomplete
    ok2, cov2, r2 = check_transcript_completeness([{"start": 0.0, "end": 5.0, "text": "hi"}], 19.0)
    assert ok2 is False and cov2 < 80.0

    # Complete
    ok3, cov3, _ = check_transcript_completeness([{"start": 0.0, "end": 18.0, "text": "hi"}], 19.0)
    assert ok3 is True and cov3 >= 80.0

    # Fallback (gemini-audio) must NOT cache unless confirm_save=True
    clip = _make_scene_mp4(tmp_path)
    monkeypatch.setattr(
        "watermark_agent.caption_seo._transcribe_with_whisper",
        lambda *a, **kw: ("ta", [{"start": 0.0, "end": 2.4, "text": "வணக்கம்"}], "gemini-audio", {}),
    )
    cache_dir = tmp_path / "fb_cache"
    get_or_create_transcript(clip, cache_dir=cache_dir, confirm_save=False)
    assert not (cache_dir / "transcript_cache.json").exists()

    get_or_create_transcript(clip, cache_dir=cache_dir, confirm_save=True)
    assert (cache_dir / "transcript_cache.json").exists()


def test_edited_transcript_saves_cache_and_runs_seo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import CaptionSeoGenerator

    clip = _make_scene_mp4(tmp_path)
    captured = {}

    class _FakeModels:
        def generate_content(self, model, contents, config):
            captured["prompt"] = contents[0]
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "topic_summary": "Note to self reflection",
                        "visual_summary": "Color frames",
                        "title_options": ["அஞ்சு வருஷம் முன்னாடி | Note To Self", "Note To Self | Letter To Past Self", "Past Self-ku Oru Note"],
                        "description": "Note to self.\nSummary.\nLike & follow!\n#NoteToSelf #Tamil #Shorts",
                        "hashtags": ["#NoteToSelf", "#Tamil", "#Shorts"],
                        "tags": ["அஞ்சு வருஷம்", "note to self"],
                        "chapters": [],
                        "thumbnail_text": "அஞ்சு வருஷம் முன்னாடி",
                        "hook_line": "அஞ்சு வருஷம் முன்னாடி இருந்த எனக்காக.",
                        "language": "ta",
                    },
                    ensure_ascii=False,
                )
            )

    monkeypatch.setattr("google.genai.Client", lambda api_key: SimpleNamespace(models=_FakeModels()))
    res = CaptionSeoGenerator().generate(
        clip,
        api_key="fake-key",
        cache_dir=tmp_path,
        language_override="ta",
        edited_transcript="[0:00 - 0:02] அஞ்சு வருஷம் முன்னாடி இருந்த எனக்காக.",
        confirm_transcript=True,
    )
    assert res.transcript_source == "user-edited"
    assert res.fallback_used is False
    assert "அஞ்சு வருஷம் முன்னாடி" in captured["prompt"]
    assert (tmp_path / "transcript_cache.json").exists()


def test_text_quality_gate_flags_latin_logprob_compression_nospeech(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import check_transcript_quality, get_or_create_transcript

    # 1. Latin ratio > 10% in Tamil
    ok1, r1 = check_transcript_quality([{"start": 0.0, "end": 2.0, "text": "அப்ப memoriesJessus random English"}], "ta")
    assert ok1 is False and any("Latin-letter ratio" in x for x in r1)

    # 2. avg_logprob < -1.0
    ok2, r2 = check_transcript_quality([{"start": 0.0, "end": 2.0, "text": "வணக்கம்", "avg_logprob": -1.31}], "ta")
    assert ok2 is False and any("avg_logprob" in x for x in r2)

    # 3. compression_ratio > 2.4
    ok3, r3 = check_transcript_quality([{"start": 0.0, "end": 2.0, "text": "வணக்கம்", "compression_ratio": 2.6}], "ta")
    assert ok3 is False and any("compression_ratio" in x for x in r3)

    # 4. no_speech_prob > 0.6
    ok4, r4 = check_transcript_quality([{"start": 0.0, "end": 2.0, "text": "வணக்கம்", "no_speech_prob": 0.75}], "ta")
    assert ok4 is False and any("no_speech_prob" in x for x in r4)

    # 5. Clean Tamil passes
    ok5, r5 = check_transcript_quality([{"start": 0.0, "end": 2.0, "text": "வணக்கம் நண்பா", "avg_logprob": -0.4, "compression_ratio": 1.5, "no_speech_prob": 0.1}], "ta")
    assert ok5 is True and r5 == []

    # 6. Low-quality transcript is NOT auto-cached
    clip = _make_scene_mp4(tmp_path)
    monkeypatch.setattr(
        "watermark_agent.caption_seo._transcribe_with_whisper",
        lambda *a, **kw: ("ta", [{"start": 0.0, "end": 2.4, "text": "அப்ப memoriesJessus", "avg_logprob": -1.4}], "whisper-cuda", {"quality_ok": False}),
    )
    cdir = tmp_path / "lq"
    get_or_create_transcript(clip, cache_dir=cdir, confirm_save=False)
    assert not (cdir / "transcript_cache.json").exists()


def test_gemini_audio_primary_for_indic_no_fallback_and_hashtag_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import CaptionSeoGenerator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    clip = _make_scene_mp4(tmp_path)
    monkeypatch.setattr(
        "watermark_agent.caption_seo._transcribe_with_gemini_audio",
        lambda *a, **kw: (
            "ta",
            [{"start": 0.0, "end": 2.4, "text": "5 வருஷம் முன்னாடி இருந்த எனக்காக."}],
            "gemini-audio (gemini-3.5-flash-lite)",
        ),
    )

    class _FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "topic_summary": "Note to past self",
                        "visual_summary": "Color frames",
                        "title_options": ["5 வருஷம் முன்னாடி | Note To Self", "Note To Self | Letter To Past Self", "Note To Self-ku Oru Letter"],
                        "description": "Note to self.\nSummary.\nLike & follow!\n#OldTag #WrongTag",
                        "hashtags": ["NoteToSelf", "#TamilMotivation", "Shorts"],
                        "tags": ["5 வருஷம்", "note to self"],
                        "chapters": [],
                        "thumbnail_text": "5 வருஷம் முன்னாடி",
                        "hook_line": "5 வருஷம் முன்னாடி இருந்த எனக்காக.",
                        "language": "ta",
                    },
                    ensure_ascii=False,
                )
            )

    monkeypatch.setattr("google.genai.Client", lambda api_key: SimpleNamespace(models=_FakeModels()))
    res = CaptionSeoGenerator().generate(clip, api_key="fake-key", cache_dir=tmp_path, local_only=False)
    assert res.transcript_source == "gemini-audio"
    assert res.fallback_used is False
    assert res.hashtags == ["#NoteToSelf", "#TamilMotivation", "#Shorts"]
    assert res.description.splitlines()[-1] == "#NoteToSelf #TamilMotivation #Shorts"


def test_local_only_skips_gemini_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import get_or_create_transcript

    clip = _make_scene_mp4(tmp_path)
    called = {"gemini": False}

    def _boom(*a, **kw):
        called["gemini"] = True
        raise AssertionError("Gemini audio must not be called in local_only mode")

    monkeypatch.setattr("watermark_agent.caption_seo._transcribe_with_gemini_audio", _boom)
    monkeypatch.setattr(
        "watermark_agent.caption_seo.subprocess.run",
        lambda cmd, *a, **kw: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"language": "ta", "segments": [{"start": 0.0, "end": 2.4, "text": "வணக்கம் நண்பா"}]}),
            stderr="",
        )
        if "-c" in cmd
        else subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    # Write a dummy wav check bypass: test _transcribe_with_whisper directly with local_only=True
    from watermark_agent.caption_seo import _transcribe_with_whisper

    lang, segs, src, _ = _transcribe_with_whisper(clip, audio_duration_s=2.5, forced_language="ta", local_only=True)
    assert called["gemini"] is False
    assert src == "whisper-cuda"
    assert lang == "ta"


def test_tamil_grounding_check_rejects_invented_words() -> None:
    from watermark_agent.caption_seo import validate_seo_payload

    errs = validate_seo_payload(
        {
            "topic_summary": "Letter to past self",
            "visual_summary": "Rainy night window and rooftop",
            "title_options": ["கவலைப்படாதே தமிழ் வரிகள்", "Letter To Past Self", "Past Self-ku Oru Note"],
            "description": "Letter to past self.\n#NoteToSelf #Tamil #Shorts",
            "hashtags": ["#NoteToSelf", "#Tamil", "#Shorts"],
            "tags": ["கவலைப்படாதே", "note to self"],
            "chapters": [],
            "thumbnail_text": "பழைய விஷயம்",
            "hook_line": "5 வருஷம் முன்னாடி இருந்த எனக்காக.",
            "language": "ta",
        },
        duration_s=19.0,
        expected_language="ta",
        transcript_text="[0:00 - 0:03] 5 வருஷம் முன்னாடி இருந்த எனக்காக ஒரு சின்ன நோட்டு.\n[0:09 - 0:12] பழைய விஷயத்தை நினைச்சு இப்ப வருத்தப்படாத.",
    )
    assert any("ungrounded" in e and "கவலைப்படாதே" in e for e in errs)


def test_confirmed_transcript_locked_against_retranscribe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from watermark_agent.caption_seo import CaptionSeoGenerator, get_or_create_transcript

    clip = _make_scene_mp4(tmp_path)
    monkeypatch.setattr("google.genai.Client", lambda api_key: SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text=json.dumps({
        "topic_summary": "Letter to past self", "visual_summary": "Color", "title_options": ["நினைவுகள்", "Past Self", "Past Self Note"],
        "description": "Past self.\n#One #Two #Three", "hashtags": ["#One", "#Two", "#Three"], "tags": ["நினைவுகள்", "past self"],
        "chapters": [], "thumbnail_text": "நினைவுகள்", "hook_line": "நினைவுகள்", "language": "ta"
    }, ensure_ascii=False)))))

    # Confirm/edit transcript once -> locks cache
    CaptionSeoGenerator().generate(clip, api_key="fake-key", cache_dir=tmp_path, language_override="ta", edited_transcript="[0:00 - 0:02] நினைவுகள்", confirm_transcript=True)

    # Subsequent calls must NOT call _transcribe_with_whisper even if local_only=True
    monkeypatch.setattr("watermark_agent.caption_seo._transcribe_with_whisper", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Must not re-transcribe confirmed cache!")))
    lang, segs, _, _, _, _ = get_or_create_transcript(clip, cache_dir=tmp_path, local_only=True)
    assert lang == "ta" and segs[0]["text"] == "நினைவுகள்"


@pytest.mark.integration
@pytest.mark.skipif(
    not Path("outputs/_watermark/d02ddf8185/clean_17th full.mp4").exists()
    or not os.getenv("GEMINI_API_KEY", "").strip()
    or os.getenv("GEMINI_API_KEY", "").strip() == "your_gemini_api_key_here",
    reason="Real clip or GEMINI_API_KEY not available",
)
def test_golden_clean_17th_full() -> None:
    from watermark_agent.caption_seo import CaptionSeoGenerator

    vid = Path("outputs/_watermark/d02ddf8185/clean_17th full.mp4")
    res = CaptionSeoGenerator().generate(vid, cache_dir=vid.parent, local_only=False)
    assert ("5 வருஷம்" in res.transcript_full) or ("அஞ்சு வருஷம்" in res.transcript_full)
    assert "good night" in res.transcript_full.lower() or "குட் நைட்" in res.transcript_full
    combined = (res.topic_summary + " " + " ".join(res.title_options)).lower()
    assert "past self" in combined


def test_golden_clean_17th_full_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from unittest.mock import MagicMock, patch
    from watermark_agent.caption_seo import CaptionSeoGenerator

    fixture = json.loads(Path("tests/fixtures/clean_17th_full_seo.json").read_text(encoding="utf-8"))
    segs = fixture["transcript"]["segments"]
    assert len(segs) >= 5
    assert all((s["end"] - s["start"]) <= 6.5 for s in segs), "No segment should exceed ~6s"

    vid = tmp_path / "clean_17th_mock.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=360x640:d=19",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=19",
            "-c:v", "libx264", "-c:a", "aac",
            str(vid),
        ],
        capture_output=True,
        check=True,
    )
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = MagicMock(text=json.dumps(fixture["seo"], ensure_ascii=False))

    with (
        patch("watermark_agent.caption_seo._transcribe_with_gemini_audio", return_value=("ta", segs, "gemini-audio (mock)")),
        patch("google.genai.Client", return_value=mock_client),
    ):
        res = CaptionSeoGenerator().generate(vid, cache_dir=tmp_path, local_only=False)

    assert ("5 வருஷம்" in res.transcript_full) or ("அஞ்சு வருஷம்" in res.transcript_full)
    assert "good night" in res.transcript_full.lower() or "குட் நைட்" in res.transcript_full
    combined = (res.topic_summary + " " + " ".join(res.title_options)).lower()
    assert "past self" in combined
    assert not res.transcript_full.strip().startswith(res.thumbnail_text)


def test_segment_times_never_exceed_audio_duration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import patch
    from watermark_agent.caption_seo import get_or_create_transcript

    vid = tmp_path / "eng_7s.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=navy:s=360x640:d=7",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:d=7",
            "-c:v", "libx264", "-c:a", "aac",
            str(vid),
        ],
        capture_output=True,
        check=True,
    )
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    # Simulate Gemini returning end=8.5s on a 7.0s clip
    raw_segs = [
        {"start": 0.0, "end": 3.0, "text": "Morning habits for deep focus."},
        {"start": 3.0, "end": 8.5, "text": "Start your day without checking your phone."},
    ]
    with patch("watermark_agent.caption_seo._transcribe_with_gemini_audio", return_value=("en", raw_segs, "gemini-audio (mock)")):
        lang, segs, _, _, _, _ = get_or_create_transcript(vid, cache_dir=tmp_path, local_only=False)

    assert lang == "en"
    assert len(segs) >= 2
    assert all(float(s["end"]) <= 7.05 for s in segs), f"Segment exceeded audio duration: {segs}"
    assert abs(float(segs[-1]["end"]) - 7.0) <= 1.0
