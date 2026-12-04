"""
Figures for the Stage 3 slides and the symposium poster.

  P1  Map: satellite elevation change since 1992 (last 12 months of the C3S record) with the
      21 weather stations, coloured by region. Uses tables/greenland_grid_mask.npz, made from
      data/c3s_greenland_sec.nc by make_grid_mask() if it is missing (cells with data, and their mean dh over the last 12 months).
  P2+ Single panels cut out of the analysis figures (figs_final), so the poster shows one idea
      per figure without the internal "F3."-style titles.

Run:    python presentation_figures.py
Output: figs_presentation/*.png
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from PIL import Image
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs_presentation"
OUT.mkdir(exist_ok=True)

STATIONS = {  # lat, lon (first valid record in each station file)
    "JAR": (69.4985, -49.6821), "KAN_L": (67.0973, -49.9318), "KAN_M": (67.0657, -48.8164),
    "KAN_U": (67.0002, -47.0168), "KPC_L": (79.9110, -24.0855), "KPC_U": (79.8339, -25.1705),
    "NUK_L": (64.4817, -49.5216), "NUK_U": (64.4987, -49.2589), "QAS_L": (61.0242, -46.8725),
    "QAS_M": (61.0999, -46.8331), "QAS_U": (61.1789, -46.8162), "SCO_L": (72.2292, -26.8165),
    "SCO_U": (72.3944, -27.2643), "SWC": (69.5741, -49.2943), "TAS_A": (65.7809, -38.9033),
    "TAS_L": (65.6417, -38.8981), "TAS_U": (65.7012, -38.8660), "THU_L": (76.3998, -68.2653),
    "THU_U": (76.4196, -68.1449), "UPE_L": (72.8932, -54.2951), "UPE_U": (72.8913, -53.5356)}
SITE_OF = {s: ("SWC/JAR" if s in ("SWC", "JAR") else s.split("_")[0]) for s in STATIONS}
REGION = {"KPC": "North", "THU": "North", "UPE": "West", "SWC/JAR": "West", "KAN": "West",
          "NUK": "West", "QAS": "South", "TAS": "East", "SCO": "East"}
REGION_COLORS = {"North": "#5e3c99", "West": "#1b9e77", "South": "#d95f02", "East": "#2c7fb8"}


def make_grid_mask(data_dir):
    """tables/greenland_grid_mask.npz: which satellite cells have data, and their mean
    elevation change over the last 12 months of the record (used for the map)."""
    import netCDF4
    ds = netCDF4.Dataset(Path(data_dir) / "c3s_greenland_sec.nc")
    dh = ds.variables["dh"]                       # (time, y, x)
    cnt = None
    for k in range(0, dh.shape[0], 6):
        c = np.isfinite(np.ma.filled(dh[k].astype(float), np.nan)).astype(np.int16)
        cnt = c if cnt is None else cnt + c
    with np.errstate(all="ignore"):
        end = np.nanmean(np.ma.filled(dh[-12:].astype(float), np.nan), axis=0)
    np.savez_compressed(HERE / "tables" / "greenland_grid_mask.npz", mask=cnt > 0,
                        x=np.asarray(ds.variables["x"][:]), y=np.asarray(ds.variables["y"][:]),
                        dh_end=end.astype(np.float32))


def station_map():
    d = np.load(HERE / "tables" / "greenland_grid_mask.npz")
    x, y, mask, end = d["x"], d["y"], d["mask"], d["dh_end"].astype(float)
    end[~mask] = np.nan
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)
    fig, ax = plt.subplots(figsize=(7.5, 10))
    ext = [x.min() / 1e3, x.max() / 1e3, y.min() / 1e3, y.max() / 1e3]
    origin = "lower" if y[1] > y[0] else "upper"
    bg = np.where(mask, 1.0, np.nan)
    ax.imshow(bg, extent=ext, origin=origin, cmap="Greys", vmin=0, vmax=6, interpolation="nearest")
    im = ax.imshow(end, extent=ext, origin=origin, cmap="RdBu",
                   norm=TwoSlopeNorm(vcenter=0, vmin=-20, vmax=20), interpolation="nearest")
    sites = {}
    for st, (la, lo) in STATIONS.items():
        sites.setdefault(SITE_OF[st], []).append(tr.transform(lo, la))
    for s, pts in sites.items():
        px, py = np.mean(pts, axis=0) / 1e3
        ax.scatter(px, py, s=200, color=REGION_COLORS[REGION[s]], edgecolor="black", lw=1.2, zorder=5)
        west = px < 0
        ax.annotate(f"{s} ({len(pts)})", (px, py), xytext=(-60 if west else 45, 0),
                    textcoords="offset points", ha="right" if west else "left", va="center",
                    fontsize=15, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", lw=0.8, color="black"))
    for r, c in REGION_COLORS.items():
        ax.scatter([], [], s=110, color=c, edgecolor="black", label=r)
    ax.legend(title="Region (stations per site)", loc="upper left", frameon=False, fontsize=14, ncol=2,
              title_fontsize=14)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.7, pad=0.01, extend="both")
    cb.set_label("Satellite elevation change since 1992 (m)", fontsize=15)
    cb.ax.tick_params(labelsize=13)
    ax.set_xlim(ext[0] - 500, ext[1] + 450)
    ax.set_ylim(ext[2] - 50, ext[3] + 330)          # room for the legend above the ice sheet
    ax.set_axis_off()
    fig.savefig(OUT / "P1_station_map.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def crop(src, box, name, scale=1.0, blank_left=0):
    """box = (left, top, right, bottom) as fractions of the source image."""
    im = Image.open(HERE / "figs_final" / src).convert("RGB")
    w, h = im.size
    c = im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    if blank_left:                       # remove slivers of the neighbouring panel
        c.paste((255, 255, 255), (0, 0, blank_left, c.height))
    if scale != 1.0:
        c = c.resize((int(c.width * scale), int(c.height * scale)), Image.LANCZOS)
    c.save(OUT / name)


if __name__ == "__main__":
    if not (HERE / "tables" / "greenland_grid_mask.npz").exists():
        make_grid_mask(HERE / "data")
    station_map()
    crop("F3_beta_stability.png", (0.737, 0.165, 0.99, 1.0), "P2_beta_with_pdd.png",
         blank_left=15)
    crop("ML3_partial_dependence.png", (0.0, 0.14, 0.665, 1.0), "P3_partial_dependence.png")
    crop("F6_regional_change.png", (0.0, 0.155, 0.252, 1.0), "P4_regional_change.png")
    crop("F4_yearly_anomalies.png", (0.50, 0.10, 1.0, 1.0), "P5_station_vs_satellite.png")
    print("done")
