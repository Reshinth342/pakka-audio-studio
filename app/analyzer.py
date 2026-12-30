"""Multilingual speech transcription (faster-whisper) and emotion/script/cue planning (Gemini + offline fallback)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from app.config import (
    GEMINI_API_KEY,
    LANGUAGE_SKILLS,
    SCRIPT_PRESETS,
    SFX_TYPES,
    VOICE_EFFECTS,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_MODEL,
)

logger = logging.getLogger(__name__)

_whisper_model = None


@dataclass
class SegmentPlan:
    index: int
    start: float
    end: float
    text: str
    language: str = "en"
    emotion: str = "neutral"
    energy: float = 0.5
    voice_effect: str = "clean"
    sfx_before: str = "none"
    sfx_after: str = "none"
    dramatic_pause_after: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AudioPlan:
    detected_language: str
    script_style: str
    bgm_track: str
    bgm_volume_db: float
    summary: str
    planner_backend: str
    segments: list[SegmentPlan] = field(default_factory=list)
    mix_settings: dict[str, Any] = field(
        default_factory=lambda: {
            "voice_enhance": True,
            "noise_reduction": "strong",
            "voice_clarity": "crisp",
            "voice_grace": "dry",
            "smooth_time_s": 0.30,
            "add_bgm": False,
            "bgm_percent": 0,
            "bgm_ducking": "strong",
            "add_ai_effects": False,
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected_language": self.detected_language,
            "script_style": self.script_style,
            "bgm_track": self.bgm_track,
            "bgm_volume_db": self.bgm_volume_db,
            "summary": self.summary,
            "planner_backend": self.planner_backend,
            "segments": [s.to_dict() for s in self.segments],
            "mix_settings": self.mix_settings,
        }


def _get_whisper_model():
    """Lazy-load faster-whisper with GPU + CPU fallback."""
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model

    from faster_whisper import WhisperModel

    device = WHISPER_DEVICE
    compute_type = WHISPER_COMPUTE_TYPE

    if device == "auto":
        try:
            import ctranslate2
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"

    if device == "cpu" and compute_type == "int8_float16":
        compute_type = "int8"

    try:
        logger.info("Loading Whisper model %s on %s (%s)...", WHISPER_MODEL, device, compute_type)
        _whisper_model = WhisperModel(WHISPER_MODEL, device=device, compute_type=compute_type)
    except Exception as exc:
        logger.warning("CUDA Whisper load failed (%s); falling back to CPU int8 small.", exc)
        _whisper_model = WhisperModel("small", device="cpu", compute_type="int8")

    return _whisper_model


def _compute_segment_energy(audio: np.ndarray, sr: int, start: float, end: float) -> float:
    """Compute normalized RMS energy (0..1) for a segment."""
    s_idx = max(0, int(start * sr))
    e_idx = min(len(audio), int(end * sr))
    if e_idx <= s_idx:
        return 0.5
    chunk = audio[s_idx:e_idx]
    rms = float(np.sqrt(np.mean(chunk ** 2)))
    # Typical speech RMS ~ 0.02..0.25
    return float(np.clip((rms - 0.01) / 0.20, 0.05, 1.0))


def transcribe_audio(wav_path: Path, language_skill: str = "auto") -> tuple[str, list[dict[str, Any]]]:
    """Transcribe speech using faster-whisper with multilingual support (en, te, ml, ta, hi, kn, etc.)."""
    global _whisper_model
    model = _get_whisper_model()
    skill = LANGUAGE_SKILLS.get(language_skill, LANGUAGE_SKILLS["auto"])
    lang_code = skill["whisper_code"] or None

    def _run_transcribe(m):
        segs, inf = m.transcribe(
            str(wav_path),
            language=lang_code,
            task="transcribe",
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350},
            beam_size=5,
        )
        # Materialize generator inside try block so CUDA DLL errors are caught here
        return list(segs), inf

    try:
        segments_list, info = _run_transcribe(model)
    except RuntimeError as exc:
        if any(k in str(exc).lower() for k in ("cublas", "cudnn", "cuda", "ctranslate")):
            logger.warning("CUDA runtime failed (%s); switching Whisper to CPU int8.", exc)
            from faster_whisper import WhisperModel
            _whisper_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
            segments_list, info = _run_transcribe(_whisper_model)
        else:
            raise

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    raw_segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments_list):
        text = seg.text.strip()
        if not text:
            continue
        energy = _compute_segment_energy(audio, sr, seg.start, seg.end)
        raw_segments.append(
            {
                "index": idx,
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": text,
                "energy": round(energy, 3),
            }
        )

    detected_lang = getattr(info, "language", None) or (lang_code or "en")
    return detected_lang, raw_segments


def _plan_with_gemini(
    detected_lang: str,
    raw_segments: list[dict[str, Any]],
    available_bgm: list[str],
    available_sfx: list[str],
    preferred_style: str = "auto",
) -> AudioPlan | None:
    """Use Gemini to analyze multilingual transcript, emotion, script style, and design effect cues."""
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
        return None
    if not raw_segments:
        return None

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=GEMINI_API_KEY)

        prompt = f"""You are an expert multilingual audio producer and sound designer fluent in English, Telugu (including Tenglish), Malayalam (including Manglish), Tamil, Hindi, and Kannada.

Analyze these speech segments (detected primary language: `{detected_lang}`, requested style: `{preferred_style}`):
{json.dumps(raw_segments, ensure_ascii=False, indent=2)}

Available script styles: {list(SCRIPT_PRESETS.keys())}
Available voice_effect options: {VOICE_EFFECTS}
Available BGM tracks: {available_bgm}
Available SFX cues: {["none"] + available_sfx}

Tasks:
1. Identify the overall `script_style` (unless preferred_style != "auto", in which case respect it).
2. Choose the best `bgm_track` from the available BGM tracks and `bgm_volume_db` (between -26.0 and -14.0).
3. Write a concise 1-2 sentence `summary` of what the speaker is saying and the emotional arc.
4. For EVERY segment, determine:
   - `language`: language code or mix (e.g., "en", "te", "ml", "te+en", "ml+en")
   - `emotion`: one-word emotion (e.g., "excited", "warm", "suspense", "sad", "funny", "intense", "calm", "inspiring", "neutral")
   - `voice_effect`: best effect from {VOICE_EFFECTS} (use "clean" for normal lines, "warm_reverb" / "dramatic_echo" / "cinematic_deep" / "telephone" / "whisper_air" / "spatial_8d" / "stadium" strategically so it sounds pro, not muddy!)
   - `sfx_before`: SFX cue from {["none"] + available_sfx} (use sparingly at key transitions/hooks/reveals)
   - `sfx_after`: SFX cue from {["none"] + available_sfx} (use on punchlines, impacts, or endings)
   - `dramatic_pause_after`: float seconds (0.0 to 0.8) if a dramatic beat helps
   - `notes`: brief reason for the production choice

Return ONLY valid JSON matching this schema:
{{
  "detected_language": "string",
  "script_style": "string",
  "bgm_track": "string",
  "bgm_volume_db": -18.0,
  "summary": "string",
  "segments": [
    {{
      "index": 0,
      "language": "string",
      "emotion": "string",
      "voice_effect": "string",
      "sfx_before": "string",
      "sfx_after": "string",
      "dramatic_pause_after": 0.0,
      "notes": "string"
    }}
  ]
}}"""

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.4,
            ),
        )
        data = json.loads(response.text)

        style = data.get("script_style", "storytelling")
        if style not in SCRIPT_PRESETS:
            style = "storytelling"
        bgm = data.get("bgm_track", SCRIPT_PRESETS[style]["default_bgm"])
        if bgm not in available_bgm and available_bgm:
            bgm = available_bgm[0]

        seg_by_idx = {int(s["index"]): s for s in data.get("segments", []) if "index" in s}
        planned_segments: list[SegmentPlan] = []
        for raw in raw_segments:
            idx = raw["index"]
            ai = seg_by_idx.get(idx, {})
            v_fx = ai.get("voice_effect", "clean")
            if v_fx not in VOICE_EFFECTS:
                v_fx = "clean"
            sfx_b = ai.get("sfx_before", "none")
            if sfx_b not in available_sfx:
                sfx_b = "none"
            sfx_a = ai.get("sfx_after", "none")
            if sfx_a not in available_sfx:
                sfx_a = "none"

            planned_segments.append(
                SegmentPlan(
                    index=idx,
                    start=raw["start"],
                    end=raw["end"],
                    text=raw["text"],
                    language=str(ai.get("language", detected_lang)),
                    emotion=str(ai.get("emotion", "neutral")),
                    energy=raw["energy"],
                    voice_effect=v_fx,
                    sfx_before=sfx_b,
                    sfx_after=sfx_a,
                    dramatic_pause_after=float(np.clip(float(ai.get("dramatic_pause_after", 0.0)), 0.0, 1.0)),
                    notes=str(ai.get("notes", "")),
                )
            )

        return AudioPlan(
            detected_language=str(data.get("detected_language", detected_lang)),
            script_style=style,
            bgm_track=bgm,
            bgm_volume_db=float(np.clip(float(data.get("bgm_volume_db", -18.0)), -28.0, -10.0)),
            summary=str(data.get("summary", "Multilingual AI-enhanced production.")),
            planner_backend="gemini-3.5-flash-lite",
            segments=planned_segments,
        )
    except Exception as exc:
        logger.warning("Gemini planning failed (%s); using offline heuristic planner.", exc)
        return None


def _plan_offline_heuristic(
    detected_lang: str,
    raw_segments: list[dict[str, Any]],
    available_bgm: list[str],
    available_sfx: list[str],
    preferred_style: str = "auto",
) -> AudioPlan:
    """Deterministic offline emotion + effect planner when Gemini API key is not configured."""
    style = preferred_style if preferred_style in SCRIPT_PRESETS else "storytelling"
    preset = SCRIPT_PRESETS[style]
    bgm = str(preset["default_bgm"])
    if bgm not in available_bgm and available_bgm:
        bgm = available_bgm[0]

    planned: list[SegmentPlan] = []
    n = len(raw_segments)
    for i, raw in enumerate(raw_segments):
        text_lower = raw["text"].lower()
        energy = raw["energy"]

        emotion = "neutral"
        v_fx = "clean"
        sfx_b = "whoosh" if (i == 0 and "whoosh" in available_sfx) else "none"
        sfx_a = "none"
        pause = 0.0

        if any(w in text_lower for w in ("!", "wow", "amazing", "mass", "super", "pakka", "adhirindi", "pwoli", "adipoli")):
            emotion = "excited"
            v_fx = "warm_reverb"
            if "chime" in available_sfx:
                sfx_a = "chime"
        elif "?" in text_lower or any(w in text_lower for w in ("why", "what", "secret", "wait", "listen", "enti", "entha")):
            emotion = "curious"
            v_fx = "whisper_air" if energy < 0.35 else "clean"
            if "riser" in available_sfx and i < n - 1:
                sfx_a = "riser"
        elif energy > 0.72:
            emotion = "intense"
            v_fx = "dramatic_echo"
            if "boom" in available_sfx:
                sfx_b = "boom"
            pause = 0.25
        elif energy < 0.25:
            emotion = "calm"
            v_fx = "warm_reverb"
        else:
            emotion = "warm"

        if i == n - 1 and n > 1 and "boom" in available_sfx and sfx_a == "none":
            v_fx = "dramatic_echo"
            sfx_a = "ding" if "ding" in available_sfx else "none"

        planned.append(
            SegmentPlan(
                index=raw["index"],
                start=raw["start"],
                end=raw["end"],
                text=raw["text"],
                language=detected_lang,
                emotion=emotion,
                energy=energy,
                voice_effect=v_fx,
                sfx_before=sfx_b,
                sfx_after=sfx_a,
                dramatic_pause_after=pause,
                notes="Offline energy & punctuation cue",
            )
        )

    return AudioPlan(
        detected_language=detected_lang,
        script_style=style,
        bgm_track=bgm,
        bgm_volume_db=float(preset["bgm_volume_db"]),
        summary=f"Detected {detected_lang} speech across {n} segment(s) with {style} production.",
        planner_backend="offline-heuristic",
        segments=planned,
    )


def _analyze_direct_with_gemini(
    wav_path: Path,
    available_bgm: list[str],
    available_sfx: list[str],
    language_skill: str = "auto",
    preferred_style: str = "auto",
) -> AudioPlan | None:
    """Send lightweight MP3 of the audio directly to Gemini Multimodal for one-pass transcription + emotion + FX plan."""
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
        return None

    import subprocess
    import tempfile
    from google import genai
    from google.genai import types

    info = sf.info(str(wav_path))
    duration = float(info.duration)
    skill = LANGUAGE_SKILLS.get(language_skill, LANGUAGE_SKILLS["auto"])

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp_mp3 = Path(tmp.name)

    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(wav_path), "-ac", "1", "-ar", "16000", "-b:a", "64k", str(tmp_mp3)],
            capture_output=True,
            check=True,
        )
        audio_bytes = tmp_mp3.read_bytes()
    finally:
        tmp_mp3.unlink(missing_ok=True)

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""You are an expert multilingual audio producer fluent in Tamil (and Tanglish), Telugu (and Tenglish), Malayalam (and Manglish), Hindi, Kannada, and English.

Listen to this {duration:.2f}-second audio recording.
Language hint: {skill['name']} ({skill['hint']})
Requested style: {preferred_style}

Available script styles: {list(SCRIPT_PRESETS.keys())}
Available voice_effect options: {VOICE_EFFECTS}
Available BGM tracks: {available_bgm}
Available SFX cues: {["none"] + available_sfx}

Tasks:
1. Transcribe every spoken phrase/sentence accurately with `start` and `end` timestamps in seconds (0.0 to {duration:.2f}).
2. Detect the overall `detected_language`, `script_style` (respect `{preferred_style}` if not "auto"), `bgm_track`, `bgm_volume_db` (-26.0 to -14.0), and a 1-2 sentence `summary`.
3. For each segment, set `language`, `emotion`, `voice_effect`, `sfx_before`, `sfx_after`, `dramatic_pause_after` (0.0 to 0.6), and `notes`.

Return ONLY valid JSON:
{{
  "detected_language": "string",
  "script_style": "string",
  "bgm_track": "string",
  "bgm_volume_db": -18.0,
  "summary": "string",
  "segments": [
    {{
      "index": 0,
      "start": 0.0,
      "end": 2.5,
      "text": "transcribed words",
      "language": "ta",
      "emotion": "excited",
      "voice_effect": "clean",
      "sfx_before": "whoosh",
      "sfx_after": "none",
      "dramatic_pause_after": 0.0,
      "notes": "reason"
    }}
  ]
}}"""

    for model_name in ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite"):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3,
                ),
            )
            data = json.loads(response.text)
            style = data.get("script_style", "storytelling")
            if style not in SCRIPT_PRESETS:
                style = "storytelling"
            bgm = data.get("bgm_track", SCRIPT_PRESETS[style]["default_bgm"])
            if bgm not in available_bgm and available_bgm:
                bgm = available_bgm[0]

            audio_arr, sr = sf.read(str(wav_path), dtype="float32")
            if audio_arr.ndim > 1:
                audio_arr = np.mean(audio_arr, axis=1)

            planned: list[SegmentPlan] = []
            for idx, s in enumerate(data.get("segments", [])):
                st = float(np.clip(float(s.get("start", 0.0)), 0.0, duration))
                en = float(np.clip(float(s.get("end", duration)), st + 0.05, duration))
                v_fx = s.get("voice_effect", "clean")
                if v_fx not in VOICE_EFFECTS:
                    v_fx = "clean"
                sfx_b = s.get("sfx_before", "none")
                if sfx_b not in available_sfx:
                    sfx_b = "none"
                sfx_a = s.get("sfx_after", "none")
                if sfx_a not in available_sfx:
                    sfx_a = "none"
                planned.append(
                    SegmentPlan(
                        index=idx,
                        start=round(st, 3),
                        end=round(en, 3),
                        text=str(s.get("text", "")).strip() or "[Speech]",
                        language=str(s.get("language", data.get("detected_language", "ta"))),
                        emotion=str(s.get("emotion", "neutral")),
                        energy=round(_compute_segment_energy(audio_arr, sr, st, en), 3),
                        voice_effect=v_fx,
                        sfx_before=sfx_b,
                        sfx_after=sfx_a,
                        dramatic_pause_after=float(np.clip(float(s.get("dramatic_pause_after", 0.0)), 0.0, 1.0)),
                        notes=str(s.get("notes", "")),
                    )
                )

            if planned:
                return AudioPlan(
                    detected_language=str(data.get("detected_language", "ta")),
                    script_style=style,
                    bgm_track=bgm,
                    bgm_volume_db=float(np.clip(float(data.get("bgm_volume_db", -18.0)), -28.0, -10.0)),
                    summary=str(data.get("summary", "Gemini multimodal audio production.")),
                    planner_backend=f"{model_name}-audio",
                    segments=planned,
                )
        except Exception as exc:
            logger.warning("Gemini direct audio failed on %s (%s)", model_name, exc)

    return None


def analyze_and_plan(
    wav_path: Path,
    available_bgm: list[str],
    available_sfx: list[str],
    language_skill: str = "auto",
    preferred_style: str = "auto",
    on_stage: callable | None = None,
    enable_ai_fx: bool = False,
) -> AudioPlan:
    """Run speech analysis; by default returns a clean Pure Voice Enhance plan unless enable_ai_fx=True."""
    if not enable_ai_fx:
        if on_stage:
            on_stage(55, "Preparing Pure Voice Enhance (no BGM/effects)...")
        info = sf.info(str(wav_path))
        lang_code = LANGUAGE_SKILLS.get(language_skill, LANGUAGE_SKILLS["auto"])["whisper_code"] or "auto"
        return AudioPlan(
            detected_language=lang_code,
            script_style="podcast",
            bgm_track=available_bgm[0] if available_bgm else "warm_story",
            bgm_volume_db=-90.0,
            summary="Pure Voice Enhance mode: background noise removed & voice enhanced (BGM & semantic FX disabled).",
            planner_backend="pure-voice-enhance",
            segments=[
                SegmentPlan(
                    index=0,
                    start=0.0,
                    end=round(float(info.duration), 3),
                    text="[Full recording — Pure Voice Enhance]",
                    language=lang_code,
                    emotion="clean",
                    energy=0.5,
                    voice_effect="clean",
                    sfx_before="none",
                    sfx_after="none",
                    dramatic_pause_after=0.0,
                    notes="Pure voice enhance only",
                )
            ],
        )

    if on_stage:
        on_stage(35, "Listening & analyzing speech, emotion & script (Gemini AI)...")

    direct_plan = _analyze_direct_with_gemini(
        wav_path=wav_path,
        available_bgm=available_bgm,
        available_sfx=available_sfx,
        language_skill=language_skill,
        preferred_style=preferred_style,
    )
    if direct_plan is not None:
        if on_stage:
            on_stage(65, "Emotion & effect cue sheet ready!")
        return direct_plan

    if on_stage:
        on_stage(40, "Transcribing multilingual speech (local Whisper)...")
    detected_lang, raw_segments = transcribe_audio(wav_path, language_skill=language_skill)

    # Fallback if audio was purely non-speech or silent
    if not raw_segments:
        info = sf.info(str(wav_path))
        raw_segments = [
            {
                "index": 0,
                "start": 0.0,
                "end": round(float(info.duration), 3),
                "text": "[Instrumental / Non-speech audio]",
                "energy": 0.5,
            }
        ]

    if on_stage:
        on_stage(60, "Analyzing emotion, script style & effect cues...")
    plan = _plan_with_gemini(
        detected_lang=detected_lang,
        raw_segments=raw_segments,
        available_bgm=available_bgm,
        available_sfx=available_sfx,
        preferred_style=preferred_style,
    )
    if plan is not None:
        return plan

    return _plan_offline_heuristic(
        detected_lang=detected_lang,
        raw_segments=raw_segments,
        available_bgm=available_bgm,
        available_sfx=available_sfx,
        preferred_style=preferred_style,
    )
