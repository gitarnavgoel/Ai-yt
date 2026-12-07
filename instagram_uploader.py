"""Upload generated 9:16 Shorts directly as Instagram Reels via Instagram Graph API."""

import os
from pathlib import Path
import time
import requests
from config import INSTAGRAM_ACCESS_TOKEN, INSTAGRAM_ACCOUNT_ID, INSTAGRAM_GRAPH_VERSION


def upload_reel(video_path: Path, title: str, description: str) -> str | None:
    """Publish the MP4 directly as an Instagram Reel if credentials are configured."""
    if not INSTAGRAM_ACCESS_TOKEN or not INSTAGRAM_ACCOUNT_ID:
        print("Instagram secrets not set; skipping Instagram Reel upload.")
        return None

    base_url = f"https://graph.facebook.com/{INSTAGRAM_GRAPH_VERSION}"
    clean_title = title.replace("#shorts", "").replace("#Shorts", "").strip()
    caption = f"{clean_title}\n\n{description}".strip()[:2200]

    # Step 1: Initialize resumable Reel media container
    init_resp = requests.post(
        f"{base_url}/{INSTAGRAM_ACCOUNT_ID}/media",
        data={
            "access_token": INSTAGRAM_ACCESS_TOKEN,
            "upload_type": "resumable",
            "media_type": "REELS",
            "caption": caption,
            "share_to_feed": "true",
        },
        timeout=60,
    )
    init_data = init_resp.json()
    if "id" not in init_data:
        raise RuntimeError(f"Instagram container creation failed: {init_data}")

    container_id = init_data["id"]
    upload_url = init_data.get("uri") or f"https://rupload.facebook.com/ig-api-upload/{INSTAGRAM_GRAPH_VERSION}/{container_id}"

    # Step 2: Upload binary MP4 directly to Meta's rupload host
    file_size = os.path.getsize(video_path)
    with open(video_path, "rb") as vf:
        up_resp = requests.post(
            upload_url,
            headers={
                "Authorization": f"OAuth {INSTAGRAM_ACCESS_TOKEN}",
                "offset": "0",
                "file_size": str(file_size),
            },
            data=vf,
            timeout=180,
        )
    up_data = up_resp.json()
    if not up_data.get("success"):
        raise RuntimeError(f"Instagram video binary upload failed: {up_data}")

    # Step 3: Poll until Meta finishes processing the Reel
    for _ in range(36):
        status_resp = requests.get(
            f"{base_url}/{container_id}",
            params={"fields": "status_code,status", "access_token": INSTAGRAM_ACCESS_TOKEN},
            timeout=30,
        ).json()
        code = status_resp.get("status_code")
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram container processing failed: {status_resp}")
        time.sleep(5)
    else:
        raise TimeoutError(f"Timed out waiting for Instagram Reel processing ({container_id})")

    # Step 4: Publish the Reel
    pub_resp = requests.post(
        f"{base_url}/{INSTAGRAM_ACCOUNT_ID}/media_publish",
        data={"creation_id": container_id, "access_token": INSTAGRAM_ACCESS_TOKEN},
        timeout=60,
    ).json()
    if "id" not in pub_resp:
        raise RuntimeError(f"Instagram Reel publish failed: {pub_resp}")

    media_id = pub_resp["id"]
    print(f"Uploaded Instagram Reel successfully: media_id={media_id}")
    return media_id
