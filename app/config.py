"""Configuration, paths, language skill profiles, and production presets."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

ASSETS_DIR = BASE_DIR / "assets"
BGM_DIR = ASSETS_DIR / "bgm"
SFX_DIR = ASSETS_DIR / "sfx"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
TRANSFERS_DIR = BASE_DIR / "transfers"
WATERMARK_DIR = OUTPUTS_DIR / "_watermark"
STATIC_DIR = BASE_DIR / "static"

for _d in (BGM_DIR, SFX_DIR, UPLOADS_DIR, OUTPUTS_DIR, TRANSFERS_DIR, WATERMARK_DIR, STATIC_DIR):
    _d.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_SEO_MODEL = os.getenv("GEMINI_SEO_MODEL", "gemini-3.5-flash-lite").strip()
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small").strip()
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto").strip()
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip()
HOST = os.getenv("HOST", "127.0.0.1").strip()
PORT = int(os.getenv("PORT", "8050"))

SAMPLE_RATE = 44100

# Supported language skills & Whisper/Gemini hints for Indian + global languages
LANGUAGE_SKILLS: dict[str, dict[str, str]] = {
    "auto": {
        "name": "Auto-Detect (Multilingual)",
        "whisper_code": "",
        "hint": "Automatically detect English, Telugu, Malayalam, Tamil, Hindi, Kannada, or code-switched speech (Tenglish/Manglish/Tanglish).",
    },
    "en": {
        "name": "English",
        "whisper_code": "en",
        "hint": "English speech, including Indian English accents and colloquialisms.",
    },
    "te": {
        "name": "Telugu (తెలుగు)",
        "whisper_code": "te",
        "hint": "Telugu speech, including Tenglish (Telugu + English code-switching).",
    },
    "ml": {
        "name": "Malayalam (മലയാളം)",
        "whisper_code": "ml",
        "hint": "Malayalam speech, including Manglish (Malayalam + English code-switching).",
    },
    "ta": {
        "name": "Tamil (தமிழ்)",
        "whisper_code": "ta",
        "hint": "Tamil speech, including Tanglish (Tamil + English code-switching).",
    },
    "hi": {
        "name": "Hindi (हिन्दी)",
        "whisper_code": "hi",
        "hint": "Hindi speech, including Hinglish (Hindi + English code-switching).",
    },
    "kn": {
        "name": "Kannada (ಕನ್ನಡ)",
        "whisper_code": "kn",
        "hint": "Kannada speech, including Kanglish.",
    },
}

# Script / production style presets
SCRIPT_PRESETS: dict[str, dict[str, object]] = {
    "storytelling": {
        "label": "Storytelling / Reels",
        "default_bgm": "warm_story",
        "bgm_volume_db": -18.0,
        "voice_presence_db": 2.5,
        "compression_ratio": 3.5,
    },
    "cinematic": {
        "label": "Cinematic / Drama",
        "default_bgm": "cinematic_pad",
        "bgm_volume_db": -16.0,
        "voice_presence_db": 3.0,
        "compression_ratio": 4.0,
    },
    "comedy": {
        "label": "Comedy / Punchy",
        "default_bgm": "upbeat_groove",
        "bgm_volume_db": -20.0,
        "voice_presence_db": 3.0,
        "compression_ratio": 4.0,
    },
    "motivational": {
        "label": "Motivational / High Energy",
        "default_bgm": "inspiring_pulse",
        "bgm_volume_db": -16.5,
        "voice_presence_db": 3.5,
        "compression_ratio": 4.5,
    },
    "podcast": {
        "label": "Podcast / Explainer",
        "default_bgm": "chill_ambient",
        "bgm_volume_db": -24.0,
        "voice_presence_db": 2.0,
        "compression_ratio": 3.0,
    },
    "devotional": {
        "label": "Devotional / Calm",
        "default_bgm": "warm_drone",
        "bgm_volume_db": -19.0,
        "voice_presence_db": 2.0,
        "compression_ratio": 2.5,
    },
}

# Available per-segment voice effects
VOICE_EFFECTS = [
    "clean",          # Studio-enhanced voice only
    "warm_reverb",    # Lush room/hall reverb tail for emotional emphasis
    "dramatic_echo",  # Tempo-synced stereo delay tail on key lines
    "cinematic_deep", # Subtle low-end boost + wide reverb for gravitas
    "telephone",      # Bandpass radio/phone filter for flashbacks/asides
    "whisper_air",    # Intimate airy stereo width + gentle high-shelf
    "spatial_8d",     # Smooth stereo panning sweep
    "stadium",        # Large arena reverb + slight slapback
]

# Available SFX cues
SFX_TYPES = [
    "none",
    "whoosh",         # Transition swoosh
    "riser",          # Tension build-up before a punchline or reveal
    "boom",           # Cinematic sub-bass impact drop
    "chime",          # Bright positive/aha sparkle
    "ding",           # Crisp notification/point-made bell
    "vinyl_stop",     # Record scratch / comedic pause
    "heartbeat",      # Suspenseful low pulse
    "applause_swell", # Subtle crowd/energy lift
]

# Loudness normalization presets (EBU R128 / FFmpeg loudnorm)
LOUDNORM_PRESETS: dict[str, dict[str, object]] = {
    "reels_youtube": {"label": "Reels / YouTube (-14 LUFS)", "i": -14, "tp": -1.0, "lra": 11},
    "podcast": {"label": "Podcast (-16 LUFS)", "i": -16, "tp": -1.5, "lra": 11},
    "loud_punch": {"label": "Loud Punch (-11 LUFS)", "i": -11, "tp": -1.0, "lra": 9},
    "broadcast": {"label": "Broadcast (-23 LUFS)", "i": -23, "tp": -2.0, "lra": 7},
}

# Platform export presets (editable single source of truth)
PLATFORM_EXPORT_PRESETS: dict[str, dict[str, object]] = {
    "youtube_shorts": {
        "label": "YouTube Shorts (9:16, 1080x1920, <=180s)",
        "width": 1080,
        "height": 1920,
        "aspect_ratio": "9:16",
        "max_duration_s": 180.0,
        "max_size_mb": 256 * 1024.0,
        "crf": 20,
        "fps": 30,
        "lufs": -14.0,
        "source_url": "https://support.google.com/youtube/answer/10059070",
        "last_verified": "2026-12-17",
        "verified": True,
        "verification_note": "3 min (180s) & 9:16 verified on support.google.com/youtube",
    },
    "instagram_reels": {
        "label": "Instagram Reels (9:16, 1080x1920, <=20m) [unverified]",
        "width": 1080,
        "height": 1920,
        "aspect_ratio": "9:16",
        "max_duration_s": 1200.0,
        "max_size_mb": 4096.0,
        "crf": 20,
        "fps": 30,
        "lufs": -14.0,
        "source_url": "https://help.instagram.com/1038071743007909",
        "last_verified": "2026-12-17",
        "verified": False,
        "verification_note": "unverified (max duration/size not explicitly listed on help.instagram.com)",
    },
    "youtube_long": {
        "label": "YouTube Long-Form (16:9, 1920x1080, <=12h / 256GB)",
        "width": 1920,
        "height": 1080,
        "aspect_ratio": "16:9",
        "max_duration_s": 43200.0,
        "max_size_mb": 256 * 1024.0,
        "crf": 19,
        "fps": 30,
        "lufs": -14.0,
        "source_url": "https://support.google.com/youtube/answer/71673",
        "last_verified": "2026-12-17",
        "verified": True,
        "verification_note": "256 GB / 12 hours verified on support.google.com/youtube",
    },
    "whatsapp_status": {
        "label": "WhatsApp Status (9:16, 720x1280, <=90s, <=16MB) [16MB cap unverified]",
        "width": 720,
        "height": 1280,
        "aspect_ratio": "9:16",
        "max_duration_s": 90.0,
        "max_size_mb": 16.0,
        "crf": 24,
        "max_video_kbps": 1100,
        "bufsize_kbps": 2200,
        "fps": 30,
        "lufs": -14.0,
        "source_url": "https://faq.whatsapp.com/496574892602926",
        "last_verified": "2026-12-17",
        "verified": False,
        "verification_note": "90s duration verified on faq.whatsapp.com; 16 MB size cap unverified on official status FAQ",
    },
}
