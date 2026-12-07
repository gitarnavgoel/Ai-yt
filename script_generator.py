"""Generate unique 30-38s clickbait-style Hindi/English Kids Shorts scripts."""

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
    """Create a 4-scene, 8-beat Kids Short script with clickbait hook and motion prompts."""
    history = load_history()
    recent_topics = history.get(slot.slot_name, [])[-20:]
    avoid_text = ", ".join(recent_topics) if recent_topics else "None yet"

    if slot.theme == "kids_facts":
        theme_guidance = (
            "Create an exciting, mind-blowing, kid-safe fun fact Short (animals, space, dinosaurs, "
            "or ocean mysteries) with a strong curiosity-gap clickbait hook."
        )
    else:
        theme_guidance = (
            "Create a thrilling, heartwarming 3D storybook mini-adventure for kids with a surprise "
            "curiosity hook and an unforgettable happy twist ending."
        )

    if SPEECH_LANGUAGE == "hindi":
        language_rule = (
            "Write every narration_beats line, title, and description in natural, lively, simple Hindi "
            "(Devanagari script only—NO English words, NO emojis, and NO instructions inside narration_beats). "
            "Write video_prompt and stock_search_query in English."
        )
    else:
        language_rule = (
            "Write narration_beats, title, description, video_prompt, and stock_search_query in energetic English "
            "(NO emojis or instructions inside narration_beats)."
        )

    prompt = f"""
You are a viral YouTube Kids Shorts producer.
Create ONE original 30 to 36 second YouTube Short for the '{slot.theme}' category.
Tone: {slot.tone}
Guidance: {theme_guidance}
Language rule: {language_rule}
Previously used topics to strictly avoid: {avoid_text}

Return strict JSON matching this schema:
{{
  "topic": "Short unique topic identifier in English (5-8 words)",
  "title": "Irresistible kid-safe clickbait curiosity title <= 75 chars ending with #shorts",
  "description": "2 engaging curiosity sentences + 6 discovery hashtags (#Shorts #KidsShorts #HindiKids #KidsStories #KidsLearning #AnimationForKids)",
  "tags": ["shorts", "kidsshorts", "hindikids", "kidslearning", "kidsstories", "animationforkids", "funfacts", "familyfriendly"],
  "scenes": [
    {{
      "scene_number": 1,
      "narration_beats": [
        "First punchy 10-13 word spoken hook sentence.",
        "Second punchy 10-13 word spoken reveal sentence."
      ],
      "video_prompt": "Vertical 9:16 Pixar-style 3D animated character in dynamic motion, single cute clear subject, expressive eyes, vibrant colors, clean background, NO text, NO buttons, NO letters, NO watermarks.",
      "stock_search_query": "2-3 word real video search query matching this scene (e.g., cute baby panda)"
    }}
  ]
}}

Rules:
- Exactly {SCENE_COUNT} scenes.
- Each scene MUST have exactly 2 spoken sentences in narration_beats (10-13 words per beat, ~80-100 words total so the video runs 30-36 seconds).
- NEVER put instructions like 'Read this' or tone descriptions inside narration_beats.
- Scene 1 beat 1 must be a shocking/curious kid-friendly hook (e.g., '99% बच्चे ये अनोखी बात नहीं जानते!').
- Scene {SCENE_COUNT} beat 2 must end with an exciting reveal and a quick subscribe callout.
""".strip()

    client = get_genai_client(api_version="v1beta")
    response = generate_with_fallback(
        client=client,
        models=list(dict.fromkeys(SCRIPT_FALLBACK_MODELS)),
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.85,
        ),
    )

    plan = json.loads(response.text)
    scenes = plan.get("scenes", [])
    if len(scenes) != SCENE_COUNT:
        raise ValueError(f"Expected {SCENE_COUNT} scenes from script generator, got {len(scenes)}")

    for scene in scenes:
        beats = [b.strip() for b in scene.get("narration_beats", []) if b.strip()]
        if not beats:
            raise ValueError(f"Scene {scene.get('scene_number')} has empty narration_beats")
        scene["narration_beats"] = beats
        scene["narration_segment"] = " ".join(beats)

    plan["full_narration"] = " ".join(s["narration_segment"] for s in scenes)
    return plan
