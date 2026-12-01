"""Phase 7: static map → data/processed/mapa.svg, mapa.png (2048 px wide), results.geojson.

Mainland + Balearics + Ceuta + Melilla in EPSG:25830; Canary Islands in a framed inset (EPSG:32628),
lower left. Sea light blue, neighbouring countries beige (Natural Earth), units in pastel colours from a
greedy graph colouring of the adjacency graph (neighbours never share a colour), "Sin datos" in grey.
Each label: the artist in bold, the song (+ the * mark) on the next line, at a fixed position: inside the unit, or for
small and crowded units in the sea with a thin line (output/labels.py; Canary inset: CANARY_LABELS).
Overlapping labels are reported by `vmap plot`. In the SVG each label links to its YouTube video.
"""
from __future__ import annotations

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker  # noqa: E402
from pyproj import Transformer  # noqa: E402

from vmap import config  # noqa: E402
from vmap.output.rank import MARK  # noqa: E402
from vmap.output.labels import credit_lines, label_point, placement  # noqa: E402
from vmap.territory import units as un  # noqa: E402

PALETTE = ["#f6d7a7", "#cfe6c1", "#c6dbf0", "#f2c5cf", "#e0d4ef", "#f9f1b3"]
NODATA, SEA, LAND, EDGE = "#d9d9d9", "#dcebf5", "#eee6d3", "#6f6f6f"
NEIGHBOURS = ["PRT", "FRA", "AND", "MAR", "DZA", "GIB", "SAH"]
CANARIAS = ("35", "38")
TITLE = "El videoclip más visto en YouTube rodado en cada provincia e isla"
LEGEND = f"{MARK} Rodado solo en parte allí o en una zona compartida por varias provincias"
# Canary Islands inset: positions (lat, lon, direction) of every label, all with a line (the inset is small)
CANARY_LABELS = {
    "38-LPA": (29.15, -17.95, "top"),     # La Palma
    "38-HIE": (27.50, -18.00, "bottom"),  # El Hierro
    "38-GOM": (27.80, -17.25, "bottom"),  # La Gomera
    "38-TFE": (28.75, -16.55, "top"),     # Tenerife
    "35-GCA": (27.55, -15.60, "bottom"),  # Gran Canaria
    "35-FUE": (28.10, -13.70, "right"),   # Fuerteventura
    "35-LAN": (29.45, -13.75, "top"),     # Lanzarote
    "35-GRA": (29.25, -13.35, "right"),   # La Graciosa
}
ALIGN = {"center": (0.5, 0.5), "top": (0.5, 0.0), "bottom": (0.5, 1.0), "left": (1.0, 0.5), "right": (0.0, 0.5)}
LINE = dict(arrowstyle="-", color="#333", lw=0.7, shrinkA=0, shrinkB=0)


def unit_colors(units: gpd.GeoDataFrame) -> dict[str, str]:
    """Greedy colouring (DSatur) of the 'touches' graph; islands are isolated nodes."""
    m = gpd.GeoDataFrame(units[["unit_id"]], geometry=units.to_crs(un.METRIC).buffer(200), crs=un.METRIC)
    pairs = gpd.sjoin(m, m, predicate="intersects")
    g = nx.Graph()
    g.add_nodes_from(units["unit_id"])
    g.add_edges_from((a, b) for a, b in zip(pairs["unit_id_left"], pairs["unit_id_right"]) if a != b)
    col = nx.greedy_color(g, strategy="saturation_largest_first")
    if max(col.values()) >= len(PALETTE):
        raise ValueError(f"colouring needs {max(col.values()) + 1} colours, palette has {len(PALETTE)}")
    return {u: PALETTE[c] for u, c in col.items()}


def _label_box(w, fs: float, align: str) -> VPacker:
    """Artist in bold, the song (+ mark) on the next line; 'Sin datos' in grey italics."""
    artist, song = credit_lines(w)
    props = dict(fontsize=fs, color="#1d1d1d", linespacing=1.05, multialignment=align)
    if not artist:
        parts = [TextArea("Sin datos", textprops={**props, "fontsize": fs * 0.9, "color": "#777",
                                                   "style": "italic"})]
    else:
        parts = [TextArea(artist, textprops={**props, "weight": "bold"}), TextArea(song, textprops=props)]
        if isinstance(w.get("youtube_url"), str):                 # in the SVG the label links to the video
            for t in parts:
                t._text.set_url(w["youtube_url"])
    return VPacker(children=parts, align=align, pad=0, sep=1)


def _labels(ax, gdf: gpd.GeoDataFrame, fs: float, crs: int, table: dict | None = None) -> list:
    """Place every label (fixed positions, see output/labels.py); returns [(unit name, artist)]."""
    to_xy = Transformer.from_crs(4326, crs, always_xy=True).transform
    out = []
    for _, w in gdf.iterrows():
        pt = label_point(w.geometry)
        if table is not None:
            lat, lon, direction = table[w["unit_id"]]
            pl = {"at": (lat, lon), "dir": direction, "line": True}
        else:
            pl = placement(w["unit_id"])
        xy = (pt.x, pt.y)
        if pl:
            xybox, direction, line = to_xy(pl["at"][1], pl["at"][0]), pl["dir"], pl["line"]
        else:
            xybox, direction, line = xy, "center", False
        align = {"left": "right", "right": "left"}.get(direction, "center")
        ab = AnnotationBbox(_label_box(w, fs, align), xy, xybox=xybox, xycoords="data", boxcoords="data",
                            box_alignment=ALIGN[direction], frameon=False, pad=0, zorder=6,
                            arrowprops=LINE if line else None)
        ax.add_artist(ab)
        if line:                                                   # dot on the unit
            ax.plot([pt.x], [pt.y], "o", ms=2.2, color="#333", zorder=7)
        out.append((w["name"], ab))
    return out


def overlaps(fig, labels: list) -> list[str]:
    """Pairs of labels whose boxes overlap in the rendered figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [(n, ab.offsetbox.get_window_extent(r)) for n, ab in labels]
    return [f"{a} × {b}" for i, (a, ba) in enumerate(boxes) for b, bb in boxes[i + 1:]
            if ba.overlaps(bb) and min(ba.x1, bb.x1) - max(ba.x0, bb.x0) > 1 and min(ba.y1, bb.y1) - max(ba.y0, bb.y0) > 1]


def plot(winners: pd.DataFrame, out_dir=config.PROCESSED) -> dict:
    units = un.load()
    colors = unit_colors(units)
    u = units.merge(winners.drop(columns=["unit_name"]), on="unit_id", how="left")
    u["fill"] = [colors[x] if d else NODATA for x, d in zip(u["unit_id"], u["has_data"].fillna(False))]
    ne = gpd.read_file(config.RAW / "naturalearth" / "ne_10m_admin_0_countries.shp")
    ne = ne[ne["ADM0_A3"].isin(NEIGHBOURS)]

    fig = plt.figure(figsize=(16, 12), dpi=128)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes((0, 0.07, 1, 0.85))
    ax.set_facecolor(SEA)
    main = u[~u["unit_id"].str.startswith(CANARIAS)].to_crs(25830)
    xmin, ymin, xmax, ymax = main.total_bounds
    ax.set_xlim(xmin - 470e3, xmax + 160e3)
    ax.set_ylim(ymin - 50e3, ymax + 110e3)
    ne.to_crs(25830).clip((xmin - 900e3, ymin - 400e3, xmax + 600e3, ymax + 400e3)).plot(
        ax=ax, color=LAND, edgecolor="#b8ab8f", lw=0.5)
    main.plot(ax=ax, color=main["fill"], edgecolor=EDGE, lw=0.45)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(False)
    labels = _labels(ax, main, fs=6.6, crs=25830)

    ins = fig.add_axes((0.012, 0.085, 0.27, 0.19))
    ins.set_facecolor(SEA)
    can = u[u["unit_id"].str.startswith(CANARIAS)].to_crs(32628)
    cx0, cy0, cx1, cy1 = can.total_bounds
    ins.set_xlim(cx0 - 60e3, cx1 + 90e3)
    ins.set_ylim(cy0 - 70e3, cy1 + 70e3)
    can.plot(ax=ins, color=can["fill"], edgecolor=EDGE, lw=0.45)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_xlabel("")
    ins.set_ylabel("")
    for s in ins.spines.values():
        s.set_edgecolor("#555")
        s.set_linewidth(0.8)
    ins.text(0.02, 0.97, "Canarias", transform=ins.transAxes, fontsize=8, va="top", style="italic", color="#444")
    inset_labels = _labels(ins, can, fs=6.2, crs=32628, table=CANARY_LABELS)

    snap = sorted({str(s)[:10] for s in winners["views_snapshot_date"].dropna()})
    date = snap[-1] if snap else "—"
    fig.text(0.5, 0.965, TITLE, ha="center", va="center", fontsize=19, weight="bold")
    fig.text(0.5, 0.935, "Entre los videoclips con lugar de rodaje documentado. Reproducciones a "
             f"{date}.", ha="center", va="center", fontsize=10, color="#444")
    fig.text(0.5, 0.05, LEGEND, ha="center", fontsize=9, color="#333")
    fig.text(0.5, 0.025, f"Reproducciones: YouTube (viewCount), {date} · Rodaje: prensa, Wikipedia, Wikidata, revisión manual · "
             "Límites: IGN-CNIG, Natural Earth · Condiciones de YouTube: https://www.youtube.com/t/terms",
             ha="center", fontsize=8, color="#555")
    clashes = overlaps(fig, labels) + overlaps(fig, inset_labels)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "mapa.svg")
    fig.savefig(out_dir / "mapa.png", dpi=128)
    plt.close(fig)

    gj = u.drop(columns=["fill"]).copy()
    gj["geometry"] = gj.geometry.simplify(0.001, preserve_topology=True)
    keep = ["unit_id", "name", "kind", "has_data", "song_display", "artist_display", "mark", "youtube_url",
            "view_count", "views_snapshot_date", "location_mention", "n_sources", "sources", "clip_id", "geometry"]
    gj = gj[[c for c in keep if c in gj.columns]]
    (out_dir / "results.geojson").write_text(gj.to_json(na="null", drop_id=True), encoding="utf-8")
    return {"svg": "mapa.svg", "png": "mapa.png", "geojson": "results.geojson", "snapshot": date,
            "colours_used": len(set(colors.values())), "label_overlaps": clashes or "none"}


def run() -> dict:
    winners = pd.read_csv(config.PROCESSED / "winners.csv", dtype={"unit_id": str})
    return plot(winners)
