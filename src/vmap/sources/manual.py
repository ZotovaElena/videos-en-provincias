"""Everything the person decides by hand, in data/manual/ (never deleted or overwritten by the pipeline).

manual_evidence.csv  videos the person adds (editor «Añadir videoclip») → evidence/manual.jsonl.
    Two kinds of rows (several locations separated with ";"):
    - from a source: source_url + snippet (literal text from the source); each location must appear
      literally in the snippet (after whitespace normalisation).
    - own observation (no snippet): the person's note, e.g. "se ven las calles de Madrid"; the source is the
      YouTube video itself when no source_url is given. Stored with extractor="manual:observation".
    Always required: location, and song_title or youtube_id (a full YouTube link is accepted).
    Rows that fail are reported and skipped. Manual rows count as human-accepted (Phase 5).
video_links.csv      hand-given YouTube video per clip; wins over automatic matches (Phase 6).
overrides.csv        accept / reject / force decisions per (unit, clip); applied first in the ranking.
"""
from __future__ import annotations

import re
from datetime import date

import pandas as pd

from vmap import config
from vmap.evidence import Evidence, evidence_id
from vmap.youtube.videos import watch_url, youtube_id

MANUAL_CSV = config.MANUAL / "manual_evidence.csv"
MANUAL_COLUMNS = ["song_title", "artist", "youtube_id", "location", "source_url", "snippet",
                  "partial", "retrieved_at", "note"]
VIDEO_LINKS = config.MANUAL / "video_links.csv"
VIDEO_COLUMNS = ["clip_id", "youtube_id", "note"]
OVERRIDES = config.MANUAL / "overrides.csv"
OVERRIDE_COLUMNS = ["unit_id", "clip_id", "action", "note"]
ACTIONS = ("accept", "reject", "force")


def read_csv(path, columns: list[str]) -> pd.DataFrame:
    """A hand-edited CSV as strings, with exactly `columns` (missing file or columns → empty)."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    df = pd.read_csv(path, dtype=str).fillna("")
    for c in columns:
        if c not in df:
            df[c] = ""
    return df[columns]


def load_overrides(path=None) -> pd.DataFrame:
    path = path or OVERRIDES
    ov = read_csv(path, OVERRIDE_COLUMNS)
    bad = ov[~ov["action"].isin(ACTIONS)]
    if len(bad):
        raise ValueError(f"{path}: unknown action(s) {bad['action'].tolist()} (use {' | '.join(ACTIONS)})")
    return ov


def video_links(path=None) -> dict[str, str]:
    """clip_id → hand-given YouTube ID."""
    df = read_csv(path or VIDEO_LINKS, VIDEO_COLUMNS)
    return {c: y for c, y in zip(df["clip_id"], df["youtube_id"]) if c and y}


# ---------------------------------------------------------------- manual_evidence.csv
def _ws(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip()


def row_to_evidence(r: dict) -> tuple[Evidence | None, str | None]:
    """One CSV row → (Evidence, None) or (None, error message)."""
    g = lambda k: str(r.get(k) or "").strip()  # noqa: E731
    snippet, note, url = _ws(g("snippet")), _ws(g("note")), g("source_url")
    if snippet and not url:          # text without a source = the person's own observation
        note, snippet = " ".join(x for x in (note, snippet) if x), ""
    locs = [_ws(x) for x in g("location").split(";") if _ws(x)]
    yid = youtube_id(g("youtube_id")) if g("youtube_id") else None
    if g("youtube_id") and not yid:
        return None, "youtube_id is not a YouTube link or 11-character ID"
    if not locs:
        return None, "location missing"
    if not (g("song_title") or yid):
        return None, "song_title or youtube_id required"
    if snippet:                                   # quoted from a source
        if not url.startswith("http"):
            return None, "source_url missing or not a URL (needed with a snippet)"
        missing = [loc for loc in locs if loc not in snippet]
        if missing:
            return None, f"location(s) not found literally in snippet: {missing}"
        text, kind = snippet, "manual"
    else:                                         # own observation
        if not note:
            return None, "write either a snippet from a source or a note with your own observation"
        if not url:
            if not yid:
                return None, "an observation needs the YouTube link of the video"
            url = watch_url(yid)
        if not url.startswith("http"):
            return None, "source_url is not a URL"
        text, kind = note, "manual:observation"
    partial = g("partial").lower() in ("1", "true", "yes", "si", "sí", "x")
    return Evidence(
        evidence_id=evidence_id(url, text, yid or ""), source_type="manual",
        source_url=url, source_name=re.sub(r"^https?://(www\.)?([^/]+).*", r"\2", url),
        retrieved_at=g("retrieved_at") or date.today().isoformat(),
        song_title=g("song_title") or None, artist=g("artist") or None,
        location_mentions=locs, partial=partial or len(locs) > 1, evidence_text=text,
        extractor=kind, youtube_ids=[yid] if yid else [], confidence=1.0,
    ), None


def load_rows(path=None) -> tuple[list[Evidence], list[str]]:
    df = read_csv(path or MANUAL_CSV, MANUAL_COLUMNS)
    out, errors = [], []
    for i, r in df.iterrows():
        ev, err = row_to_evidence(r.to_dict())
        if err:
            errors.append(f"line {i + 2}: {err}")     # header is line 1
        else:
            out.append(ev)
    return out, errors
