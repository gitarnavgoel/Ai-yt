"""Assemble 9:16 vertical Shorts with per-scene exact audio-video-caption sync."""

from pathlib import Path
import shutil
import subprocess
import imageio_ffmpeg
from config import TARGET_HEIGHT, TARGET_WIDTH


def get_ffmpeg_binary() -> str:
    """Return system ffmpeg if available, otherwise bundled imageio-ffmpeg binary."""
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def format_srt_time(seconds: float) -> str:
    """Format seconds into SRT timestamp HH:MM:SS,mmm."""
    millis = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(millis, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def build_synced_srt(
    scenes: list[dict],
    audio_clips: list[tuple[Path, float]],
    srt_path: Path,
) -> Path:
    """Lock every caption line strictly inside its scene's exact measured WAV window."""
    entries: list[str] = []
    cursor = 0.0
    sub_index = 1

    for scene, (_, scene_duration) in zip(scenes, audio_clips):
        words = scene["narration_segment"].strip().split()
        chunks = [" ".join(words[i : i + 4]) for i in range(0, len(words), 4)] or [scene["narration_segment"]]
        chunk_duration = scene_duration / len(chunks)

        for chunk in chunks:
            start_t = cursor
            end_t = cursor + chunk_duration
            entries.append(
                f"{sub_index}\n{format_srt_time(start_t)} --> {format_srt_time(end_t)}\n{chunk}\n"
            )
            cursor = end_t
            sub_index += 1

    srt_path.write_text("\n".join(entries), encoding="utf-8")
    return srt_path


def _render_scene_segment(
    ffmpeg: str,
    visual_path: Path,
    audio_wav: Path,
    duration: float,
    idx: int,
    out_segment: Path,
) -> None:
    """Normalize one scene's visual (.mp4 or fallback image) and mux its exact WAV track."""
    is_video = visual_path.suffix.lower() in {".mp4", ".mov", ".webm"}
    fps = 30

    if is_video:
        vf = (
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},fps={fps},format=yuv420p"
        )
        input_args = ["-stream_loop", "-1", "-i", str(visual_path)]
    else:
        frames = max(30, int(round(duration * fps)))
        zoom_expr = (
            "min(zoom+0.0012,1.18)"
            if idx % 2 == 1
            else "if(lte(zoom,1.0),1.18,max(1.0,zoom-0.0012))"
        )
        vf = (
            f"scale=2160:3840:force_original_aspect_ratio=increase,"
            f"crop=2160:3840,"
            f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={frames}:s={TARGET_WIDTH}x{TARGET_HEIGHT}:fps={fps},"
            f"format=yuv420p"
        )
        input_args = ["-loop", "1", "-i", str(visual_path)]

    subprocess.run(
        [
            ffmpeg,
            "-y",
            *input_args,
            "-i",
            str(audio_wav),
            "-t",
            f"{duration:.3f}",
            "-vf",
            vf,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-b:a",
            "192k",
            str(out_segment),
        ],
        check=True,
    )


def render_final_short(
    visual_paths: list[Path],
    audio_clips: list[tuple[Path, float]],
    scenes: list[dict],
    output_mp4: Path,
) -> Path:
    """Concatenate exact-synced scene segments and burn centered Shorts captions."""
    ffmpeg = get_ffmpeg_binary()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output_mp4.parent

    segment_paths: list[Path] = []
    for idx, (visual_path, (audio_wav, duration)) in enumerate(zip(visual_paths, audio_clips), start=1):
        seg_path = work_dir / f"seg_{idx}.mp4"
        _render_scene_segment(ffmpeg, visual_path, audio_wav, duration, idx, seg_path)
        segment_paths.append(seg_path)

    concat_list = work_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in segment_paths),
        encoding="utf-8",
    )

    srt_path = build_synced_srt(scenes, audio_clips, work_dir / "captions.srt")
    escaped_srt = srt_path.resolve().as_posix().replace(":", r"\:")
    subtitle_style = (
        "FontName=Arial,FontSize=20,Bold=1,PrimaryColour=&H0000FFFF,"
        "OutlineColour=&H00000000,Outline=2,Shadow=1,Alignment=2,MarginV=85"
    )

    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-vf",
            f"subtitles='{escaped_srt}':force_style='{subtitle_style}'",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ],
        check=True,
    )
    return output_mp4
