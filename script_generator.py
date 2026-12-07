"""Generate unique 30-40 second Kids Shorts scripts, AI video prompts, and SEO metadata."""

import json
from pathlib import Path
from google.genai import types
from config import HISTORY_FILE, SCENE_COUNT, SCRIPT_FALLBACK_MODELS, SPEECH_LANGUAGE, SlotConfig
from genai_client import generate_with_fallback, get_genai_client


def load_history(history_path: Path = HISTORY_FILE) -> dict[str, list[str]]:
    """Load previously generated topics per slot to avoid duplicates."""
    if not history_path.exists():
        return {"noon": [], "evening": []}
    return json.loads(history_path.read_text(encoding="utf-8"))


def save_topic_to_history(slot_name: str, topic: str, history_path: Path = HISTORY_FILE) -> None:
    """Append a newly used topic to the persistent history file."""
    history = load_history(history_path)
    slot_topics = history.setdefault(slot_name, [])
    slot_topics.append(topic)
    history[slot_name] = slot_topics[-100:]
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def generate_short_plan(slot: SlotConfig) -> dict:
    """Create a 4-scene 30-38s Kids Short script with motion-rich AI video prompts."""
    history = load_history()
    recent_topics = history.get(slot.slot_name, [])[-20:]
    avoid_text = ", ".join(recent_topics) if recent_topics else "None yet"

    if slot.theme == "kids_facts":
        theme_guidance = (
            "Write a joyful, safe, mind-blowing fun fact Short for kids aged 5-10 "
            "(animals, space, oceans, dinosaurs, or everyday science)."
        )
    else:
        theme_guidance = (
            "Write a magical, heartwarming 3D storybook mini-adventure for kids aged 4-9 "
            "with cute characters, wonder, and a sweet positive ending."
        )

    language_rule = (
        "Write narration_segment, title, and description in natural, simple, cheerful conversational Hindi "
        "(Devanagari script) that Indian kids love, while keeping video_prompt in vivid descriptive English."
        if SPEECH_LANGUAGE == "hindi"
        else "Write narration_segment, title, description, and video_prompt in natural, energetic English."
    )

    prompt = f"""
You are a top YouTube Kids Shorts producer.
Create ONE original 30 to 38 second YouTube Short for the '{slot.theme}' category.
Tone: {slot.tone}
Guidance: {theme_guidance}
Language rule: {language_rule}
Previously used topics to strictly avoid: {avoid_text}

Return strict JSON matching this schema:
{{
  "topic": "Short unique topic identifier in English (5-8 words)",
  "title": "High-CTR, kid-friendly curiosity title <= 75 chars ending with #shorts",
  "description": "2 engaging kid-friendly sentences + 6 high-discovery Kids Shorts hashtags (#Shorts #KidsShorts #KidsLearning #AnimationForKids #FunFactsForKids #KidsStories)",
  "tags": ["shorts", "kidsshorts", "kidslearning", "animationforkids", "kidsstories", "funfacts", "kidsvideo", "familyfriendly"],
  "narration_voice_style": "Cheerful, warm, expressive storyteller voice for kids",
  "scenes": [
    {{
      "scene_number": 1,
      "narration_segment": "14-18 spoken words for this ~7-9 second scene",
      "video_prompt": "Vertical 9:16 Pixar-style 3D animated motion shot with clear character movement and gentle camera motion, vibrant colors, expressive cute characters, kid-friendly, NO on-screen text, NO letters, NO watermarks."
    }}
  ]
}}

Rules:
- Exactly {SCENE_COUNT} scenes.
- Each scene's narration_segment MUST be 14-18 spoken words so the total Short runs 30-38 seconds across {SCENE_COUNT} scenes.
- Scene 1 must hook kids immediately in the first 2 seconds.
- Scene {SCENE_COUNT} must wrap up with a cheerful payoff and a quick subscribe callout.
- Every video_prompt MUST describe visible character motion (waving, jumping, swimming, blinking, flying) for AI video generation.
- Keep everything 100% family-friendly and safe for children.
""".strip()

    client = get_genai_client(api_version="v1beta")
    response = generate_with_fallback(
        client=client,
        models=list(dict.fromkeys(SCRIPT_FALLBACK_MODELS)),
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.9,
        ),
    )

    plan = json.loads(response.text)
    if len(plan.get("scenes", [])) != SCENE_COUNT:
        raise ValueError(f"Expected {SCENE_COUNT} scenes from script generator, got {len(plan.get('scenes', []))}")
    plan["full_narration"] = " ".join(s["narration_segment"].strip() for s in plan["scenes"])
    return plan
