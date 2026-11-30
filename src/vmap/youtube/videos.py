"""YouTube videos: links and IDs, statistics (videos.list) and the official-music-video filter.

The filter is shared by the top-down seed (sources/seed.py) and the video matching (youtube/match.py):
no "- Topic" channel, not made for kids, music categories, 1–10 min, no lyric / audio / live / remix /...
versions (regexes in config/settings.yaml `youtube`), and an optional minimum of views.
"""
from __future__ import annotations

import re

from vmap.http import retrieved_at
from vmap.youtube.api import QuotaExceeded, YouTube

_URL_ID = re.compile(r"(?:youtube\.com/(?:watch\?(?:[^#\s]*&)?v=|embed/|v/|live/|shorts/)|youtu\.be/)"
                     r"([A-Za-z0-9_-]{11})")
_BARE_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_DURATION = re.compile(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")


def watch_url(youtube_id: str) -> str:
    return f"https://www.youtube.com/watch?v={youtube_id}"


def youtube_id(value: str) -> str | None:
    """'https://www.youtube.com/watch?v=XXXXXXXXXXX&t=1', 'https://youtu.be/XXXXXXXXXXX' or a bare ID."""
    value = (value or "").strip()
    if _BARE_ID.match(value):
        return value
    m = _URL_ID.search(value)
    return m.group(1) if m else None


def ids_from_urls(urls: list[str]) -> list[str]:
    """YouTube video IDs in result links, in rank order (Shorts and channel pages ignored)."""
    out = []
    for u in urls:
        if "/shorts/" in u:
            continue
        m = _URL_ID.search(u)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return out


def iso_duration_s(d: str | None) -> int | None:
    m = _DURATION.fullmatch(d or "")
    if not m or not d:
        return None
    days, h, mi, s = (int(x or 0) for x in m.groups())
    return days * 86400 + h * 3600 + mi * 60 + s


def video_stats(yt: YouTube, video_ids: list[str], log=print, refresh: bool = False) -> list[dict]:
    """videos.list in batches of 50 (1 quota unit each) → one row per available video."""
    rows = []
    ids = list(dict.fromkeys(video_ids))
    for i in range(0, len(ids), 50):
        try:
            d, r = yt.call("videos", {"part": "snippet,statistics,contentDetails,status",
                                      "id": ",".join(ids[i:i + 50]), "maxResults": 50}, refresh=refresh)
        except QuotaExceeded as e:
            log(f"  STOPPED fetching views at {i}/{len(ids)} videos: {e}")
            break
        snap = retrieved_at(r)
        for v in d.get("items", []):
            sn, st = v["snippet"], v.get("statistics", {})
            rows.append({
                "youtube_id": v["id"], "title": sn["title"], "channel_id": sn["channelId"],
                "channel_title": sn["channelTitle"], "published_at": sn.get("publishedAt"),
                "category_id": sn.get("categoryId"),
                "duration_s": iso_duration_s(v.get("contentDetails", {}).get("duration")),
                "view_count": int(st["viewCount"]) if "viewCount" in st else None,
                "made_for_kids": bool(v.get("status", {}).get("madeForKids", False)),
                "views_snapshot_date": snap,
            })
    return rows


def exclusion_reason(row: dict, s: dict) -> str:
    """Why a video is not an official music video ('' when it is). `s` = settings `youtube` section."""
    title = row["title"] or ""
    if (row["channel_title"] or "").endswith(" - Topic"):
        return "topic_channel"
    if row["view_count"] is None:
        return "no_view_count"
    if row.get("made_for_kids"):
        return "made_for_kids"
    if row["view_count"] < s.get("min_views", 0):
        return "below_min_views"
    if str(row["category_id"]) not in set(map(str, s["allowed_categories"])):
        return f"category_{row['category_id']}"
    lo, hi = s["duration_s"]
    if row["duration_s"] is None or not lo <= row["duration_s"] <= hi:
        return "duration"
    if re.search(s["exclude_title_regex"], title):
        return "title_not_music_video"
    if re.search(s["exclude_live_regex"], title):
        return "title_live"
    return ""
