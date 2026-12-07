"""Assemble 9:16 Shorts with exact beat-level audio sync, smooth motion, and Hindi/English ASS captions."""

from pathlib import Path
import platform
import shutil
import subprocess
import imageio_ffmpeg
from config import TARGET_HEIGHT, TARGET_WIDTH


def get_ffmpeg_binary() -> str:
    """Return system ffmpeg if available, otherwise bundled imageio-ffmpeg binary."""
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cs."""
    centis = max(0, int(round(seconds * 100)))
    hrs, rem = divmod(centis, 360_000)
    mins, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _caption_font_name() -> str:
    """Choose a font with full Devanagari + Latin glyph support per OS."""
    return "Nirmala UI" if platform.system() == "Windows" else "Noto Sans Devanagari"


def build_synced_ass(scene_beats: list[list[dict]], ass_path: Path) -> Path:
    """Generate an ASS subtitle file locked to each beat's exact trimmed WAV window."""
    font_name = _caption_font_name()
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {TARGET_WIDTH}\n"
        f"PlayResY: {TARGET_HEIGHT}\n"
        "WrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Shorts,{font_name},62,&H0000FFFF,&H00FFFFFF,&H00000000,&H96000000,"
        "-1,0,0,0,100,100,0,0,1,5,2,2,60,60,300,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    cursor = 0.0
    for beats in scene_beats:
        for beat in beats:
            start_t = cursor
            end_t = cursor + beat["duration"]
            clean_text = beat["text"].replace("\n", " ").strip()
            events.append(
                f"Dialogue: 0,{format_ass_time(start_t)},{format_ass_time(end_t)},Shorts,,0,0,0,,{clean_text}"
            )
            cursor = end_t

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def _concat_scene_audio(ffmpeg: str, beats: list[dict], out_wav: Path) -> float:
    """Concatenate a scene's beat WAVs seamlessly and return exact total duration."""
    concat_file = out_wav.with_suffix(".txt")
    concat_file.write_text(
        "\n".join(f"file '{b['wav_path'].resolve().as_posix()}'" for b in beats),
        encoding="utf-8",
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
            str(concat_file),
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return sum(b["duration"] for b in beats)


def _render_scene_segment(
    ffmpeg: str,
    visual_path: Path,
    scene_wav: Path,
    duration: float,
    idx: int,
    out_segment: Path,
) -> None:
    """Normalize scene visual (.mp4 or smooth-pan image) and mux its exact scene WAV."""
    is_video = visual_path.suffix.lower() in {".mp4", ".mov", ".webm"}
    fps = 30

    if is_video:
        vf = (
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},fps={fps},format=yuv420p"
        )
        input_args = ["-stream_loop", "-1", "-i", str(visual_path)]
    else:
        # Smooth continuous crop-pan (avoids zoompan integer rounding jitter).
        pan_expr = (
            f"(iw-{TARGET_WIDTH})*t/{duration:.3f}"
            if idx % 2 == 1
            else f"(iw-{TARGET_WIDTH})*(1-t/{duration:.3f})"
        )
        vf = (
            f"crop=iw:ih*0.92:0:0,"
            f"scale=1240:2204:force_original_aspect_ratio=increase,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT}:x='{pan_expr}':y='(ih-{TARGET_HEIGHT})/2',"
            f"fps={fps},format=yuv420p"
        )
        input_args = ["-loop", "1", "-i", str(visual_path)]

    subprocess.run(
        [
            ffmpeg,
            "-y",
            *input_args,
            "-i",
            str(scene_wav),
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
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def render_final_short(
    visual_paths: list[Path],
    scene_beats: list[list[dict]],
    output_mp4: Path,
) -> Path:
    """Concatenate beat-synced scene segments and burn exact ASS captions."""
    ffmpeg = get_ffmpeg_binary()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output_mp4.parent

    segment_paths: list[Path] = []
    for idx, (visual_path, beats) in enumerate(zip(visual_paths, scene_beats), start=1):
        scene_wav = work_dir / f"scene_{idx}_audio.wav"
        scene_duration = _concat_scene_audio(ffmpeg, beats, scene_wav)
        seg_path = work_dir / f"seg_{idx}.mp4"
        _render_scene_segment(ffmpeg, visual_path, scene_wav, scene_duration, idx, seg_path)
        segment_paths.append(seg_path)

    concat_list = work_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in segment_paths),
        encoding="utf-8",
    )

    ass_path = build_synced_ass(scene_beats, work_dir / "captions.ass")
    escaped_ass = ass_path.resolve().as_posix().replace(":", r"\:")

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
            f"ass='{escaped_ass}'",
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
