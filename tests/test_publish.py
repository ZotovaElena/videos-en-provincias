"""Offline tests for copying the public page into a GitHub Pages folder."""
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
