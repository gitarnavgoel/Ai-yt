"""Generate per-beat trimmed Gemini TTS audio and AI/real 9:16 video clips."""

from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.parse
import wave
import imageio_ffmpeg
import requests
from google.genai import types
from config import (
    ASPECT_RATIO,
    FAL_KEY,
    FAL_VIDEO_MODEL,
    PEXELS_API_KEY,
    REPLICATE_API_TOKEN,
    REPLICATE_VIDEO_MODEL,
    TTS_FALLBACK_MODELS,
    VEO_FALLBACK_MODELS,
    VIDEO_PROVIDER,
)
from genai_client import generate_with_fallback, get_genai_client

POLLINATIONS_IMAGE_URL = "https://image.pollinations.ai/prompt/{prompt}"


def _ffmpeg_exe() -> str:
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def _save_audio_as_wav(audio_bytes: bytes, mime_type: str | None, raw_wav: Path) -> Path:
    """Persist WAV or raw PCM16 audio bytes to a standard PCM WAV file."""
    if audio_bytes[:4] == b"RIFF":
        raw_wav.write_bytes(audio_bytes)
        return raw_wav

    sample_rate = 24000
    if mime_type and "rate=" in mime_type:
        try:
            sample_rate = int(mime_type.split("rate=")[1].split(";")[0].strip())
        except ValueError:
            pass

    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_bytes)
    return raw_wav


def _trim_silence(raw_wav: Path, clean_wav: Path) -> Path:
    """Trim leading and trailing silence so captions match speech start/end exactly."""
    ffmpeg = _ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(raw_wav),
            "-af",
            "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB,"
            "areverse,silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB,areverse",
            str(clean_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return clean_wav


def get_wav_duration(wav_path: Path) -> float:
    """Return exact duration in seconds of a PCM WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def generate_beat_audio_clips(scenes: list[dict], audio_dir: Path) -> list[list[dict]]:
    """Synthesize one clean, trimmed WAV per caption beat (zero prompt text spoken aloud)."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    client = get_genai_client(api_version="v1beta")
    scene_beats: list[list[dict]] = []
    call_idx = 0

    for scene in scenes:
        s_num = scene["scene_number"]
        beats_info: list[dict] = []
        for b_idx, beat_text in enumerate(scene["narration_beats"], start=1):
            if call_idx > 0:
                time.sleep(2.5)
            call_idx += 1

            raw_wav = audio_dir / f"s{s_num}_b{b_idx}_raw.wav"
            clean_wav = audio_dir / f"s{s_num}_b{b_idx}.wav"
            print(f"Synthesizing speech s{s_num} beat {b_idx}...")

            # Pass ONLY the exact spoken sentence—never wrap with instructions like "Read this aloud".
            response = generate_with_fallback(
                client=client,
                models=list(dict.fromkeys(TTS_FALLBACK_MODELS)),
                contents=beat_text,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Puck")
                        )
                    ),
                ),
            )

            saved = False
            for candidate in response.candidates or []:
                for part in candidate.content.parts or []:
                    inline = getattr(part, "inline_data", None)
                    if inline and inline.data:
                        _save_audio_as_wav(inline.data, getattr(inline, "mime_type", None), raw_wav)
                        saved = True
                        break
                if saved:
                    break

            if not saved:
                raise RuntimeError(f"Gemini TTS returned no audio payload for s{s_num}_b{b_idx}.")

            _trim_silence(raw_wav, clean_wav)
            duration = max(0.8, get_wav_duration(clean_wav))
            beats_info.append({"text": beat_text, "wav_path": clean_wav, "duration": duration})
            print(f"Saved s{s_num}_b{b_idx} ({duration:.2f}s)")

        scene_beats.append(beats_info)

    return scene_beats


def _generate_veo_clip(prompt: str, out_mp4: Path) -> Path:
    """Generate a 9:16 AI video clip via Google Veo."""
    client = get_genai_client(api_version="v1beta")
    last_err: Exception | None = None
    for model_name in list(dict.fromkeys(VEO_FALLBACK_MODELS)):
        try:
            operation = client.models.generate_videos(
                model=model_name,
                prompt=prompt,
                config=types.GenerateVideosConfig(
                    aspect_ratio=ASPECT_RATIO,
                    person_generation="allow_all",
                ),
            )
            while not operation.done:
                time.sleep(10)
                operation = client.operations.get(operation)

            if not getattr(operation, "response", None) or not operation.response.generated_videos:
                raise RuntimeError(f"Veo returned no video: {getattr(operation, 'error', None)}")

            video_asset = operation.response.generated_videos[0]
            client.files.download(file=video_asset.video)
            video_asset.video.save(str(out_mp4))
            return out_mp4
        except Exception as exc:
            last_err = exc
            print(f"Veo model {model_name} unavailable ({exc}); checking next...")
    raise RuntimeError(f"All Veo models failed: {last_err}") from last_err


def _generate_replicate_clip(prompt: str, out_mp4: Path) -> Path:
    """Generate a 9:16 AI video clip via Replicate (Wan 2.1)."""
    if not REPLICATE_API_TOKEN:
        raise RuntimeError("REPLICATE_API_TOKEN is not set.")

    headers = {
        "Authorization": f"Bearer {REPLICATE_API_TOKEN}",
        "Content-Type": "application/json",
        "Prefer": "wait=60",
    }
    url = f"https://api.replicate.com/v1/models/{REPLICATE_VIDEO_MODEL}/predictions"
    payload = {
        "input": {
            "prompt": prompt,
            "aspect_ratio": ASPECT_RATIO,
            "num_frames": 81,
            "sample_steps": 30,
        }
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=90)
    resp.raise_for_status()
    pred = resp.json()

    poll_url = pred.get("urls", {}).get("get")
    while pred.get("status") not in ("succeeded", "failed", "canceled"):
        time.sleep(5)
        pred = requests.get(poll_url, headers={"Authorization": f"Bearer {REPLICATE_API_TOKEN}"}, timeout=60).json()

    if pred.get("status") != "succeeded":
        raise RuntimeError(f"Replicate generation failed: {pred.get('error')}")

    output = pred.get("output")
    video_url = output[0] if isinstance(output, list) else output
    dl = requests.get(video_url, timeout=120)
    dl.raise_for_status()
    out_mp4.write_bytes(dl.content)
    return out_mp4


def _generate_fal_clip(prompt: str, out_mp4: Path) -> Path:
    """Generate a 9:16 AI video clip via fal.ai Queue API."""
    if not FAL_KEY:
        raise RuntimeError("FAL_KEY is not set.")

    headers = {"Authorization": f"Key {FAL_KEY}", "Content-Type": "application/json"}
    submit = requests.post(
        f"https://queue.fal.run/{FAL_VIDEO_MODEL}",
        headers=headers,
        json={"prompt": prompt, "aspect_ratio": ASPECT_RATIO},
        timeout=60,
    )
    submit.raise_for_status()
    data = submit.json()
    status_url = data["status_url"]
    response_url = data["response_url"]

    while True:
        st = requests.get(status_url, headers=headers, timeout=30).json()
        if st.get("status") == "COMPLETED":
            break
        if st.get("status") in ("FAILED", "ERROR"):
            raise RuntimeError(f"fal.ai generation failed: {st}")
        time.sleep(5)

    res = requests.get(response_url, headers=headers, timeout=60).json()
    video_url = res["video"]["url"]
    dl = requests.get(video_url, timeout=120)
    dl.raise_for_status()
    out_mp4.write_bytes(dl.content)
    return out_mp4


def _fetch_pexels_clip(query: str, out_mp4: Path) -> Path:
    """Fetch a real HD vertical moving video from Pexels (free API key)."""
    if not PEXELS_API_KEY:
        raise RuntimeError("PEXELS_API_KEY is not set.")

    resp = requests.get(
        "https://api.pexels.com/videos/search",
        headers={"Authorization": PEXELS_API_KEY},
        params={"query": query, "orientation": "portrait", "per_page": 5, "size": "medium"},
        timeout=30,
    )
    resp.raise_for_status()
    videos = resp.json().get("videos", [])
    if not videos:
        raise RuntimeError(f"No Pexels video found for query '{query}'")

    video_files = sorted(
        videos[0].get("video_files", []),
        key=lambda vf: abs((vf.get("width") or 0) - 720),
    )
    if not video_files:
        raise RuntimeError("Pexels returned empty video_files")

    dl = requests.get(video_files[0]["link"], timeout=90)
    dl.raise_for_status()
    out_mp4.write_bytes(dl.content)
    return out_mp4


def _generate_pollinations_image(prompt: str, out_jpg: Path, seed: int) -> Path:
    """$0 fallback illustration via Pollinations.ai when no video provider key is configured."""
    encoded_prompt = urllib.parse.quote(prompt, safe="")
    url = f"{POLLINATIONS_IMAGE_URL.format(prompt=encoded_prompt)}?width=720&height=1280&nologo=true&seed={seed}"

    for attempt in range(5):
        resp = requests.get(url, timeout=90)
        ctype = resp.headers.get("content-type", "")
        if resp.status_code == 200 and ctype.startswith("image/") and len(resp.content) > 1000:
            out_jpg.write_bytes(resp.content)
            return out_jpg

        wait_seconds = 46
        match = re.search(r"Retry after (\d+)s", resp.text)
        if match:
            wait_seconds = int(match.group(1)) + 2
        elif resp.status_code in (500, 502, 503, 504):
            wait_seconds = 15 * (attempt + 1)

        print(f"Pollinations rate-limit/busy ({resp.status_code}); waiting {wait_seconds}s...")
        time.sleep(wait_seconds)

    raise RuntimeError("Pollinations free image endpoint failed after retries.")


def _resolve_provider_order() -> list[str]:
    """Return ordered list of visual providers based on VIDEO_PROVIDER and available keys."""
    if VIDEO_PROVIDER != "auto":
        return [VIDEO_PROVIDER]

    order: list[str] = ["veo"]
    if REPLICATE_API_TOKEN:
        order.append("replicate")
    if FAL_KEY:
        order.append("fal")
    if PEXELS_API_KEY:
        order.append("pexels")
    order.append("pollinations")
    return order


def generate_scene_visuals(scenes: list[dict], visuals_dir: Path) -> list[Path]:
    """Generate 9:16 AI video clips, real Pexels clips, or fallback AI character scenes."""
    visuals_dir.mkdir(parents=True, exist_ok=True)
    provider_order = _resolve_provider_order()
    active_provider = provider_order[0]
    saved_paths: list[Path] = []

    for pos, scene in enumerate(scenes):
        idx = scene["scene_number"]
        prompt = scene.get("video_prompt") or scene.get("image_prompt", "")
        stock_query = scene.get("stock_search_query", "cute animals nature")

        for candidate_provider in provider_order[provider_order.index(active_provider) :]:
            try:
                if candidate_provider == "veo":
                    print(f"Generating Veo AI video for scene {idx}/{len(scenes)}...")
                    saved_paths.append(_generate_veo_clip(prompt, visuals_dir / f"scene_{idx}.mp4"))
                    active_provider = "veo"
                    break
                if candidate_provider == "replicate":
                    print(f"Generating Replicate AI video for scene {idx}/{len(scenes)}...")
                    saved_paths.append(_generate_replicate_clip(prompt, visuals_dir / f"scene_{idx}.mp4"))
                    active_provider = "replicate"
                    break
                if candidate_provider == "fal":
                    print(f"Generating fal.ai AI video for scene {idx}/{len(scenes)}...")
                    saved_paths.append(_generate_fal_clip(prompt, visuals_dir / f"scene_{idx}.mp4"))
                    active_provider = "fal"
                    break
                if candidate_provider == "pexels":
                    print(f"Fetching real 9:16 HD video for scene {idx}/{len(scenes)} ({stock_query})...")
                    saved_paths.append(_fetch_pexels_clip(stock_query, visuals_dir / f"scene_{idx}.mp4"))
                    active_provider = "pexels"
                    break
                if candidate_provider == "pollinations":
                    if pos > 0 and active_provider == "pollinations":
                        time.sleep(46)
                    print(f"Generating $0 AI 3D figure scene {idx}/{len(scenes)}...")
                    saved_paths.append(
                        _generate_pollinations_image(prompt, visuals_dir / f"scene_{idx}.jpg", seed=300 + idx)
                    )
                    active_provider = "pollinations"
                    break
            except Exception as exc:
                print(f"Provider '{candidate_provider}' unavailable ({exc}); falling back...")
                if candidate_provider == provider_order[-1]:
                    raise

    return saved_paths
