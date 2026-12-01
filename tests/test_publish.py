"""Offline tests for copying the public page into a GitHub Pages folder."""
import subprocess
from datetime import date

import pytest

from vmap import config
from vmap.output import publish


@pytest.fixture
def processed(tmp_path, monkeypatch):
    src = tmp_path / "processed"
    src.mkdir()
    (src / "explorer.html").write_text('<script>const DATA = {"snapshot":"2026-11-30"};</script>', encoding="utf-8")
    (src / "mapa.png").write_bytes(b"png")
    monkeypatch.setattr(config, "PROCESSED", src)
    site = tmp_path / "site"
    site.mkdir()
    return site


def test_publish_copies_page_and_keeps_readme(processed):
    (processed / "README.md").write_text("mine")
    res = publish.publish(processed, today=date(2026, 12, 10))
    assert (processed / "index.html").read_text().startswith("<script>")
    assert (processed / "mapa.png").exists() and (processed / ".nojekyll").exists()
    assert (processed / "README.md").read_text() == "mine" and not res["readme_written"]


def test_publish_refuses_stale_view_counts(processed):
    with pytest.raises(ValueError, match="days old"):
        publish.publish(processed, today=date(2027, 1, 5))
    assert not (processed / "index.html").exists()


def _git(*args):
    subprocess.run(["git", *args], check=True, capture_output=True)


@pytest.fixture
def site_repo(processed, tmp_path):
    """The site folder as a git repo whose remote is a local bare repository (no network)."""
    remote = tmp_path / "remote.git"
    _git("init", "-q", "--bare", "-b", "main", str(remote))
    _git("-C", str(processed), "init", "-q", "-b", "main")
    _git("-C", str(processed), "config", "user.name", "gwenywere")
    _git("-C", str(processed), "config", "user.email", "site@example.invalid")
    _git("-C", str(processed), "remote", "add", "origin", str(remote))
    (processed / "README.md").write_text("site")
    _git("-C", str(processed), "add", "-A")
    _git("-C", str(processed), "commit", "-q", "-m", "init")
    _git("-C", str(processed), "push", "-q", "-u", "origin", "main")
    return processed, remote


def test_push_commits_and_pushes_then_nothing_to_do(site_repo):
    site, remote = site_repo
    res = publish.push(site, today=date(2026, 12, 10))
    assert res["pushed"] and "index.html" in res["changed"]
    log = subprocess.run(["git", "-C", str(remote), "log", "-1", "--format=%an %s"], capture_output=True, text=True).stdout
    assert log.startswith("gwenywere Update site 2026-12-10 (views snapshot 2026-11-30)")
    assert publish.push(site, today=date(2026, 12, 10))["pushed"] is False


def test_push_refuses_other_identity(site_repo):
    site, _ = site_repo
    with pytest.raises(ValueError, match="expected 'someone-else'"):
        publish.push(site, user="someone-else", today=date(2026, 12, 10))
    assert not (site / "index.html").exists()


def _page(clips, winner, places):
    import json
    feats = [{"properties": {"id": "28", "name": "Madrid", "win": winner}}]
    data = {"units": {"features": feats}, "clips": clips, "places": places, "snapshot": "2026-11-30"}
    return "<script>\nconst DATA = " + json.dumps(data) + ";\n</script>"


def test_changes_lists_songs_winners_and_towns():
    a = {"u": "28", "c": "a", "s": "Rosas", "a": "La Oreja de Van Gogh"}
    b = {"u": "28", "c": "b", "s": "Otra", "a": "Alguien"}
    old = _page([a], {"c": "a", "s": "Rosas", "a": "La Oreja de Van Gogh"}, [{"k": "x", "n": "Madrid", "u": "28"}])
    new = _page([a, b], {"c": "b", "s": "Otra", "a": "Alguien"},
                [{"k": "x", "n": "Madrid", "u": "28"}, {"k": "y", "n": "Alcalá de Henares", "u": "28"}])
    out = publish.changes(old, new)
    assert out[:2] == ["Videoclips añadidos (1):", "  Madrid: «Otra» (Alguien)"]
    assert "  Madrid: «Rosas» (La Oreja de Van Gogh) → «Otra» (Alguien)" in out
    assert "Localidades nuevas (1): Alcalá de Henares (Madrid)" in out
    assert publish.changes(new, new)[0].startswith("Sin cambios")
    assert publish.changes(None, new)[0].startswith("Primera publicación")
