"""Where each unit's label goes, shared by the static map and the explorer (kept by hand).

By default a label is centred on a point inside the largest part of its unit (`label_point`).
- CALLOUTS: small or crowded units. The label sits at (lat, lon), usually in the sea, joined to the unit by a
  thin line ending in a dot. `direction` says on which side of that point the text goes (as Leaflet tooltips:
  center | top | bottom | left | right): Bizkaia's text grows to the west and Gipuzkoa's to the east, so they
  never collide at any zoom.
- MOVED: inland units whose label collides with a neighbour; the label is centred on another point inside the
  unit, with no line.
The Canary Islands of the static map are drawn in a small inset, which needs its own positions
(static_map.CANARY_LABELS); the explorer shows them at their real place and uses the tables below.
Check a change with `vmap plot` (reports overlapping labels) and in the explorer.
"""
from __future__ import annotations

import textwrap

CALLOUTS = {
    "48": (43.72, -2.95, "left"),        # Bizkaia
    "20": (43.72, -2.05, "right"),       # Gipuzkoa
    "01": (44.05, -2.50, "top"),         # Araba/Álava, line between the two above
    "51": (35.92, -6.25, "left"),        # Ceuta, Atlantic
    "52": (35.75, -2.70, "top"),         # Melilla, Alborán sea
    "07-MEN": (40.25, 4.30, "top"),      # Menorca
    "07-IBI": (39.35, 1.20, "top"),      # Eivissa / Ibiza
    "07-FOR": (38.45, 1.45, "bottom"),   # Formentera
    "38-LPA": (28.70, -18.10, "left"),   # La Palma
    "38-HIE": (27.55, -18.00, "bottom"),  # El Hierro
    "38-GOM": (27.90, -17.25, "bottom"),  # La Gomera
    "35-GRA": (29.45, -13.50, "top"),    # La Graciosa
}
MOVED = {
    "09": (42.75, -3.55),                # Burgos: north, clear of Palencia, Valladolid, La Rioja and Álava's line
    "31": (42.60, -1.45),                # Navarra: east, off Álava's callout dot
    "28": (40.33, -3.55),                # Madrid: south-east, away from Ávila's label
}


def placement(unit_id: str) -> dict | None:
    """{'at': (lat, lon), 'dir': direction, 'line': bool} for a hand-placed label, else None."""
    if unit_id in CALLOUTS:
        lat, lon, direction = CALLOUTS[unit_id]
        return {"at": (lat, lon), "dir": direction, "line": True}
    if unit_id in MOVED:
        return {"at": MOVED[unit_id], "dir": "center", "line": False}
    return None


def label_point(geom):
    """A point inside the largest part of the unit (never on an islet or in the sea)."""
    parts = list(getattr(geom, "geoms", [geom]))
    return max(parts, key=lambda g: g.area).representative_point()


def credit_lines(w, width: int = 20) -> tuple[str, str]:
    """(artist, song + mark), each wrapped to `width` characters; ('', '') for units without data."""
    if not w.get("has_data"):
        return "", ""
    mark = f" {w['mark']}" if isinstance(w.get("mark"), str) and w["mark"] else ""
    return textwrap.fill(str(w["artist_display"]), width), textwrap.fill(f"{w['song_display']}{mark}", width)
