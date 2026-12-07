"""Core configuration for Cloud-Automated Kids YouTube Shorts (True AI Video + Synced TTS)."""

from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
HISTORY_FILE = BASE_DIR / "topic_history.json"

# Video & speech providers
# VIDEO_PROVIDER: "auto" (tries veo -> replicate -> fal -> pollinations), or force "veo" | "replicate" | "fal" | "pollinations"
VIDEO_PROVIDER = os.getenv("VIDEO_PROVIDER", "auto").strip().lower()
SPEECH_LANGUAGE = os.getenv("SPEECH_LANGUAGE", "hindi").strip().lower()

# Gemini script & TTS fallback chains (verified on AI Studio v1beta)
SCRIPT_MODEL = os.getenv("SCRIPT_MODEL", "gemini-3.5-flash-lite")
SCRIPT_FALLBACK_MODELS = [SCRIPT_MODEL, "gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-3.8-flash"]
TTS_MODEL = os.getenv("TTS_MODEL", "gemini-3.8-flash-tts")
TTS_FALLBACK_MODELS = [TTS_MODEL, "gemini-2.5-flash-preview-tts"]

# Cloud AI video models
VEO_FALLBACK_MODELS = [
    os.getenv("VEO_MODEL", "veo-3.1-lite-generate-preview"),
    "veo-3.1-fast-generate-preview",
    "veo-3.1-generate-preview",
]
REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN", "").strip()
REPLICATE_VIDEO_MODEL = os.getenv("REPLICATE_VIDEO_MODEL", "wavespeedai/wan-2.1-t2v-480p")
FAL_KEY = os.getenv("FAL_KEY", "").strip()
FAL_VIDEO_MODEL = os.getenv("FAL_VIDEO_MODEL", "fal-ai/wan-t2v")
PEXELS_API_KEY = os.getenv("PEXELS_API_KEY", "").strip()

# Video output specifications (9:16 YouTube Shorts, 4 scenes x ~8s = 30-38s)
SCENE_COUNT = 4
ASPECT_RATIO = "9:16"
TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920

# YouTube upload defaults
YOUTUBE_CLIENT_SECRET_PATH = os.getenv("YOUTUBE_CLIENT_SECRET_PATH", "client_secret.json")
YOUTUBE_TOKEN_PATH = os.getenv("YOUTUBE_TOKEN_PATH", "token.json")
YOUTUBE_PRIVACY_STATUS = os.getenv("YOUTUBE_PRIVACY_STATUS", "public")

# Instagram Reels upload defaults (optional)
INSTAGRAM_ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN", "").strip()
INSTAGRAM_ACCOUNT_ID = os.getenv("INSTAGRAM_ACCOUNT_ID", "").strip()
INSTAGRAM_GRAPH_VERSION = os.getenv("INSTAGRAM_GRAPH_VERSION", "v21.0").strip()


@dataclass(frozen=True)
class SlotConfig:
    """Configuration for a scheduled daily upload slot."""

    slot_name: str
    theme: str
    made_for_kids: bool
    schedule_hour_24: int
    schedule_minute: int
    tone: str


SLOTS = {
    "noon": SlotConfig(
        slot_name="noon",
        theme="kids_facts",
        made_for_kids=True,
        schedule_hour_24=12,
        schedule_minute=0,
        tone="energetic, curious, bright 3D animated fun facts about animals, space, dinosaurs, and nature for kids",
    ),
    "evening": SlotConfig(
        slot_name="evening",
        theme="kids_stories",
        made_for_kids=True,
        schedule_hour_24=17,
        schedule_minute=0,
        tone="warm, magical, joyful 3D storybook mini-adventure with a kind lesson for kids",
    ),
}
