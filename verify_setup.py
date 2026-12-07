"""Verify Gemini/Vertex API key access and available models without exposing secrets."""

import os
from dotenv import load_dotenv
from google import genai
import imageio_ffmpeg

load_dotenv()


def test_client(vertexai: bool) -> list[str]:
    """Attempt to list models using either AI Studio or Vertex Express mode."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")

    client = genai.Client(api_key=api_key, vertexai=vertexai) if vertexai else genai.Client(api_key=api_key)
    models = []
    for m in client.models.list():
        name = getattr(m, "name", str(m))
        if any(k in name.lower() for k in ("gemini", "veo", "tts", "flash")):
            models.append(name)
    return models[:25]


def main() -> None:
    print("FFmpeg binary:", imageio_ffmpeg.get_ffmpeg_exe())
    for mode_name, use_vertex in [("AI Studio (standard)", False), ("Vertex AI Express", True)]:
        try:
            models = test_client(use_vertex)
            print(f"[OK] {mode_name} succeeded. Sample models ({len(models)} shown):")
            for name in models:
                print("  -", name)
            return
        except Exception as exc:
            print(f"[FAIL] {mode_name}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
