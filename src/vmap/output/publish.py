"""Copy the public page into a GitHub Pages folder (a clone of the site repository).

    DEST/index.html   the explorer (data/processed/explorer.html)
    DEST/mapa.png     the static map
    DEST/.nojekyll    serve the files as they are
    DEST/README.md    written once if missing; never overwritten

YouTube Developer Policies: statistics may not be shown for more than 30 days, so publishing is refused
when the view counts are older than MAX_AGE_DAYS; refresh them first (`vmap youtube` or `vmap rebuild`).

`push()` (`vmap publish --push`, editor «Publicar») also commits and pushes the site repository as SITE_USER.
Git never prompts (GIT_TERMINAL_PROMPT=0): the push needs saved credentials (credential helper or gh).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

from vmap import config

MAX_AGE_DAYS = 29
SITE = config.ROOT / "site"
SITE_USER = "gwenywere"
README = """# Music videos filmed in each Spanish province and island

Interactive map: the most viewed official music video with a documented filming location in each
of Spain's 61 provinces and islands, and every documented video per province and town.

- Open the map: `index.html` (published with GitHub Pages).
- View counts: YouTube Data API `viewCount` at the date shown on the page, refreshed at least every
  30 days. [YouTube Terms of Service](https://www.youtube.com/t/terms).
- Filming locations: press articles, Wikipedia, Wikidata and manual review; each video links to its sources.
- Boundaries: IGN-CNIG (CC BY 4.0), Natural Earth. Places: © OpenStreetMap contributors (ODbL).

"Most viewed" means most viewed among videos whose filming location is documented; some may be missing.
"""


def snapshot_date(page: str) -> date:
    m = re.search(r'"snapshot":\s*"(\d{4}-\d{2}-\d{2})', page)
    if not m:
        raise ValueError("no snapshot date found in explorer.html; run `vmap explore` first")
    return date.fromisoformat(m.group(1))


def page_data(page: str) -> dict | None:
    """The DATA object embedded in an explorer page (None if it cannot be read)."""
    m = re.search(r"^const DATA = (\{.*\});$", page, re.M)
    try:
        return json.loads(m.group(1)) if m else None
    except json.JSONDecodeError:
        return None


def _summary(data: dict) -> tuple[dict, dict, dict, dict]:
    names = {f["properties"]["id"]: f["properties"]["name"] for f in data["units"]["features"]}
    clips = {(c["u"], c["c"]): c for c in data["clips"]}
    winners = {f["properties"]["id"]: f["properties"]["win"] for f in data["units"]["features"]}
    places = {p["k"]: p for p in data.get("places") or [] if isinstance(p, dict) and "k" in p}
    return names, clips, winners, places


def _song(c: dict | None) -> str:
    return f"«{c.get('s') or '?'}» ({c.get('a') or '?'})" if c else "sin datos"


def _lines(rows: list[str]) -> list[str]:
    """Identical lines once, with ×n."""
    seen = {}
    for r in rows:
        seen[r] = seen.get(r, 0) + 1
    return [f"{r} ×{n}" if n > 1 else r for r, n in seen.items()]


def changes(old_page: str | None, new_page: str) -> list[str]:
    """What changed between the published page and the new one: songs per unit, winners, towns (Spanish)."""
    new = page_data(new_page)
    old = page_data(old_page) if old_page else None
    if new is None:
        return []
    if old is None:
        return ["Primera publicación (o la página anterior no se pudo leer)."]
    names, nc, nw, np_ = _summary(new)
    _, oc, ow, op = _summary(old)
    key = lambda k: (names.get(k[0], k[0]), k[1])                       # noqa: E731
    out = []
    for title, keys, src in (("Videoclips añadidos", sorted(nc.keys() - oc.keys(), key=key), nc),
                             ("Videoclips quitados", sorted(oc.keys() - nc.keys(), key=key), oc)):
        if keys:
            rows = _lines([f"  {names.get(u, u)}: {_song(src[(u, c)])}" for u, c in keys])
            out.append(f"{title} ({len(rows)}):")
            out += rows
    won = [u for u in sorted(nw, key=lambda u: names.get(u, u))
           if (nw[u] or {}).get("c") != (ow.get(u) or {}).get("c")]
    if won:
        out.append(f"Ganadores nuevos ({len(won)}):")
        out += [f"  {names.get(u, u)}: {_song(ow.get(u))} → {_song(nw[u])}" for u in won]
    for title, keys, src in (("Localidades nuevas", np_.keys() - op.keys(), np_),
                             ("Localidades quitadas", op.keys() - np_.keys(), op)):
        if keys:
            rows = sorted(f"{src[k].get('n') or k} ({names.get(src[k]['u'], src[k]['u'])})" for k in keys)
            more = f", … y {len(rows) - 20} más" if len(rows) > 20 else ""
            out.append(f"{title} ({len(rows)}): " + ", ".join(rows[:20]) + more)
    return out or ["Sin cambios en videoclips ni localidades (solo reproducciones u otros detalles)."]


def published_page(dest: Path) -> str | None:
    """The page that is online: index.html of the last commit of the site repo (else the file in dest)."""
    try:
        return _git(dest, "show", "HEAD:index.html")
    except (RuntimeError, OSError):
        f = dest / "index.html"
        return f.read_text(encoding="utf-8") if f.exists() else None


def publish(dest: Path, today: date | None = None) -> dict:
    dest = Path(dest)
    if not dest.is_dir():
        raise FileNotFoundError(f"{dest} is not a folder: clone the site repository there first")
    src = config.PROCESSED / "explorer.html"
    page = src.read_text(encoding="utf-8")
    snap = snapshot_date(page)
    age = ((today or date.today()) - snap).days
    if age > MAX_AGE_DAYS:
        raise ValueError(f"view counts are {age} days old (snapshot {snap}); refresh them first: vmap rebuild")
    diff = changes(published_page(dest), page)
    shutil.copyfile(src, dest / "index.html")
    shutil.copyfile(config.PROCESSED / "mapa.png", dest / "mapa.png")
    (dest / ".nojekyll").touch()
    wrote_readme = not (dest / "README.md").exists()
    if wrote_readme:
        (dest / "README.md").write_text(README, encoding="utf-8")
    return {"dest": str(dest), "snapshot": str(snap), "age_days": age, "readme_written": wrote_readme,
            "files": sorted(p.name for p in dest.iterdir() if p.name != ".git"), "changes": diff}


def map_is_stale() -> bool:
    """True when mapa.png is older than the last ranking (the rebuild ran without the static map)."""
    png, winners = config.PROCESSED / "mapa.png", config.PROCESSED / "winners.csv"
    return not png.exists() or (winners.exists() and png.stat().st_mtime < winners.stat().st_mtime)


def _git(dest: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(dest), *args], capture_output=True, text=True,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {(r.stderr or r.stdout).strip()}")
    return r.stdout


def push(dest: Path = SITE, user: str = SITE_USER, today: date | None = None) -> dict:
    """publish(), then commit and push the site repository if anything changed."""
    dest = Path(dest)
    if not (dest / ".git").exists():
        raise FileNotFoundError(f"{dest} is not a git repository")
    who = _git(dest, "config", "user.name").strip()
    if who != user:
        raise ValueError(f"{dest} commits as {who!r}, expected {user!r} (git -C {dest} config user.name)")
    res = publish(dest, today)
    changed = _git(dest, "status", "--porcelain").splitlines()
    res["changed"] = [c[3:] for c in changed]
    if not changed:
        res["pushed"] = False
        return res
    _git(dest, "add", "-A")
    _git(dest, "commit", "-q", "-m", f"Update site {(today or date.today()).isoformat()} "
                                     f"(views snapshot {res['snapshot']})", "-m", "\n".join(res["changes"][:80]))
    _git(dest, "push", "-q")
    res["pushed"] = True
    res["commit"] = _git(dest, "log", "-1", "--format=%h %s").strip()
    return res
