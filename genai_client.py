"""Shared Google GenAI client factory and resilient fallback helpers."""

import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()


def get_genai_client(api_version: str | None = None) -> genai.Client:
    """Create an authenticated Google GenAI client from environment configuration."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Set it in .env or GitHub Secrets.")

    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in {"1", "true", "yes"}
    kwargs: dict = {"api_key": api_key}
    if use_vertex:
        kwargs["vertexai"] = True
    if api_version:
        kwargs["http_options"] = {"api_version": api_version}
    return genai.Client(**kwargs)


def generate_with_fallback(client: genai.Client, models: list[str], contents, config):
    """Try each model in order, retrying transient 5xx/429 errors before falling back."""
    last_error: Exception | None = None
    for model_name in models:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except (errors.ServerError, errors.APIError) as exc:
                last_error = exc
                status = getattr(exc, "code", None)
                if status in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(3)
                    continue
                print(f"Model {model_name} unavailable ({exc}); trying fallback...")
                break
    raise RuntimeError(f"All models failed ({models}): {last_error}") from last_error
