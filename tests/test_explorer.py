"""Explorer data: built from the local outputs of `vmap rank` (skipped when they are missing)."""
import pytest

from vmap import config
from vmap.output import explorer

needed = [config.PROCESSED / "winners.csv", config.PROCESSED / "clips_by_place.csv",
          config.INTERIM / "location_evidence.csv"]


@pytest.mark.skipif(not all(p.exists() for p in needed), reason="no local pipeline outputs")
def test_explorer_has_town_markers_and_hand_placed_labels():
    data = explorer.build_data()
    assert isinstance(data["places"], list) and data["places"]           # town markers, not a label placement
    assert all({"lat", "lon", "clips"} <= set(p) for p in data["places"])
    props = {f["properties"]["id"]: f["properties"] for f in data["units"]["features"]}
    assert props["48"]["line"] and props["48"]["dir"] == "left"          # Bizkaia callout
    assert "co" not in props["41"]                                       # Sevilla: default label
