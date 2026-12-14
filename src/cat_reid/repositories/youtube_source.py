"""Downloads a source video with yt-dlp."""

from __future__ import annotations

from pathlib import Path

import yt_dlp
from yt_dlp.utils import DownloadError as YtDlpDownloadError

from cat_reid.models.errors import DownloadError

# Capped at 720p: the detector runs at 640 px, so more pixels only cost time.
FORMAT_SELECTOR = "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b"


def download_video(url: str, target_dir: Path, cookies_from_browser: str | None) -> Path:
    """Download ``url`` into ``target_dir`` and return the local file path.

    ``cookies_from_browser`` passes a browser name to yt-dlp. YouTube asks
    some networks to sign in, and the browser session is the only way through.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    options: dict[str, object] = {
        "format": FORMAT_SELECTOR,
        "outtmpl": str(target_dir / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
    }
    if cookies_from_browser is not None:
        options["cookiesfrombrowser"] = (cookies_from_browser,)
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=True)
            return Path(downloader.prepare_filename(info)).with_suffix(".mp4")
    except YtDlpDownloadError as error:
        raise DownloadError(f"yt-dlp failed for {url}: {error}") from error


def resolve_stream_url(url: str, max_height: int, cookies_from_browser: str | None) -> str:
    """Return the direct HLS URL of a YouTube live stream, video track only.

    The URL expires after a few hours, so it is resolved at the start of
    every live session rather than stored.
    """
    options: dict[str, object] = {
        "format": f"bv*[height<={max_height}]/b[height<={max_height}]",
        "noplaylist": True,
        "quiet": True,
    }
    if cookies_from_browser is not None:
        options["cookiesfrombrowser"] = (cookies_from_browser,)
    try:
        with yt_dlp.YoutubeDL(options) as resolver:
            info = resolver.extract_info(url, download=False)
    except YtDlpDownloadError as error:
        raise DownloadError(f"yt-dlp could not resolve {url}: {error}") from error
    stream_url = info.get("url") if info else None
    if not isinstance(stream_url, str):
        raise DownloadError(f"yt-dlp returned no direct stream URL for {url}")
    return stream_url
