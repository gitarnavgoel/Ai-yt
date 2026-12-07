"""Authenticate, manage existing channel videos, and upload YouTube Shorts via Data API v3."""

from pathlib import Path
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from config import YOUTUBE_CLIENT_SECRET_PATH, YOUTUBE_PRIVACY_STATUS, YOUTUBE_TOKEN_PATH

# Full youtube scope allows both uploading Shorts and setting existing videos to private.
YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube"]


def get_youtube_service(interactive: bool = False):
    """Load OAuth credentials, refreshing silently or running browser login if requested."""
    token_path = Path(YOUTUBE_TOKEN_PATH)
    secret_path = Path(YOUTUBE_CLIENT_SECRET_PATH)
    creds = None

    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            token_path.write_text(creds.to_json(), encoding="utf-8")
        elif interactive:
            if not secret_path.exists():
                raise FileNotFoundError(
                    f"Missing {secret_path}. Download OAuth Desktop credentials from Google Cloud Console."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), YOUTUBE_SCOPES)
            creds = flow.run_local_server(port=0)
            token_path.write_text(creds.to_json(), encoding="utf-8")
        else:
            raise RuntimeError(
                "YouTube OAuth token is missing or invalid. Run `python main.py --auth-only` locally first."
            )

    return build("youtube", "v3", credentials=creds)


def privatize_existing_videos() -> int:
    """Set all currently public or unlisted videos on the authenticated channel to private."""
    youtube = get_youtube_service(interactive=False)
    channels_resp = youtube.channels().list(part="contentDetails,snippet", mine=True).execute()
    items = channels_resp.get("items", [])
    if not items:
        print("No YouTube channel found on the authorized account.")
        return 0

    channel_title = items[0]["snippet"]["title"]
    uploads_playlist = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
    print(f"Scanning existing videos on channel: {channel_title}")

    video_ids: list[str] = []
    page_token = None
    while True:
        pl_resp = (
            youtube.playlistItems()
            .list(
                part="contentDetails",
                playlistId=uploads_playlist,
                maxResults=50,
                pageToken=page_token,
            )
            .execute()
        )
        for item in pl_resp.get("items", []):
            video_ids.append(item["contentDetails"]["videoId"])
        page_token = pl_resp.get("nextPageToken")
        if not page_token:
            break

    if not video_ids:
        print("Channel already has 0 videos.")
        return 0

    updated_count = 0
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        vids_resp = youtube.videos().list(part="status,snippet", id=",".join(batch)).execute()
        for vid in vids_resp.get("items", []):
            status = vid.get("status", {})
            if status.get("privacyStatus") != "private":
                new_status = {
                    "privacyStatus": "private",
                    "selfDeclaredMadeForKids": status.get("selfDeclaredMadeForKids", False),
                }
                youtube.videos().update(
                    part="status",
                    body={"id": vid["id"], "status": new_status},
                ).execute()
                updated_count += 1
                print(f"Set to private: {vid['snippet']['title']} ({vid['id']})")

    print(f"Done. Updated {updated_count} video(s) to private (total scanned: {len(video_ids)}).")
    return updated_count


def upload_short(
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    made_for_kids: bool,
    privacy_status: str = YOUTUBE_PRIVACY_STATUS,
) -> str:
    """Upload a vertical Short to YouTube with required Kids and AI disclosure flags."""
    youtube = get_youtube_service(interactive=False)

    body = {
        "snippet": {
            "title": title[:100],
            "description": description,
            "tags": tags[:15],
            "categoryId": "22" if not made_for_kids else "24",
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": made_for_kids,
            "containsSyntheticMedia": True,
        },
    }

    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _, response = request.next_chunk()

    video_id = response["id"]
    print(f"Uploaded Short ({privacy_status}): https://youtube.com/shorts/{video_id}")
    return video_id
