"""CLI entry point for cloud-automated daily Kids YouTube Shorts generation and upload."""

import argparse
from datetime import datetime
import json
from config import OUTPUT_DIR, SLOTS
from instagram_uploader import upload_reel
from media_generator import generate_beat_audio_clips, generate_scene_visuals
from script_generator import generate_short_plan, save_topic_to_history
from video_editor import render_final_short
from youtube_uploader import get_youtube_service, privatize_existing_videos, upload_short


def run_slot(slot_name: str, dry_run: bool = False) -> None:
    """Generate a complete beat-synced Kids Short for the requested slot and optionally upload it."""
    slot = SLOTS[slot_name]
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"{slot_name}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{slot_name}] Generating Kids Short script ({slot.theme})...")
    plan = generate_short_plan(slot)
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[{slot_name}] Synthesizing per-beat AI speech...")
    scene_beats = generate_beat_audio_clips(plan["scenes"], run_dir / "audio")

    print(f"[{slot_name}] Generating 9:16 scene visuals...")
    visual_paths = generate_scene_visuals(plan["scenes"], run_dir / "visuals")

    print(f"[{slot_name}] Rendering exact-synced 9:16 Short with ASS captions...")
    final_mp4 = render_final_short(
        visual_paths=visual_paths,
        scene_beats=scene_beats,
        output_mp4=run_dir / "final_short.mp4",
    )
    print(f"[{slot_name}] Ready: {final_mp4}")

    if dry_run:
        print(f"[{slot_name}] Dry-run enabled; skipping YouTube upload.")
        return

    upload_short(
        video_path=final_mp4,
        title=plan["title"],
        description=plan["description"],
        tags=plan["tags"],
        made_for_kids=slot.made_for_kids,
    )
    upload_reel(
        video_path=final_mp4,
        title=plan["title"],
        description=plan["description"],
    )
    save_topic_to_history(slot_name, plan["topic"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Kids YouTube Shorts AI Pipeline")
    parser.add_argument("--slot", choices=list(SLOTS.keys()), help="Upload slot to run (noon or evening)")
    parser.add_argument("--dry-run", action="store_true", help="Generate video locally without uploading")
    parser.add_argument("--auth-only", action="store_true", help="Run one-time YouTube OAuth login")
    parser.add_argument(
        "--privatize-existing",
        action="store_true",
        help="Set all existing channel videos to private",
    )
    args = parser.parse_args()

    if args.auth_only:
        get_youtube_service(interactive=True)
        print("YouTube OAuth succeeded! token.json has been saved.")
        return

    if args.privatize_existing:
        privatize_existing_videos()
        return

    if not args.slot:
        parser.error("Provide --slot noon|evening, --auth-only, or --privatize-existing.")

    run_slot(args.slot, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
