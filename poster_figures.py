"""
Print-quality figures for the poster (36 x 46 in): large fonts, 300 dpi, each sized to the box
it fills on the poster, so nothing has to be scaled up.

  Q1  Map: satellite elevation change since 1992 (mean of the last 12 months of the record)
      with the 21 stations grouped into 9 sites, coloured by region. Uses
      tables/greenland_grid_mask.npz, rebuilt from data/c3s_greenland_sec.nc if missing
  Q0  What FDA does: one summer's daily temperatures -> smooth curve; and FPC1 as a
      "warm summer / cool summer" pattern around the mean curve
  Q2  beta(t) with PDD in the model (same model as F3), band from resampling whole sites
  Q3  Partial dependence of melt on PDD and mean albedo (same models as ml_models.py M3)
  Q4  Regional satellite elevation change (same smoothing as F6)

Run:    python poster_figures.py --data data
Output: figs_poster/*.png
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import TwoSlopeNorm
from pyproj import Transformer

import skfda
from skfda.representation.basis import BSplineBasis
from skfda.preprocessing.smoothing import BasisSmoother
from skfda.misc.regularization import L2Regularization
from skfda.misc.operators import LinearDifferentialOperator
from skfda.preprocessing.dim_reduction import FPCA
from skfda.ml.regression import LinearRegression as FLinearRegression

import fda_greenland as G
import fda_final as F
import ml_models as M
from fda_greenland import r2, grid_eval

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "figs_poster"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 22, "axes.titlesize": 24, "axes.labelsize": 22,
                     "xtick.labelsize": 19, "ytick.labelsize": 19, "legend.fontsize": 19,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 3, "savefig.dpi": 300, "savefig.bbox": "tight"})
NAVY, TEALC, GOLDC, REDC, BLUEC = "#1f4e79", "#2a9d8f", "#e9a03b", "#b5121b", "#3b75af"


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


def q1_station_map():
    """Map: satellite elevation change since 1992 with the 9 station sites, by region."""
    d = np.load(HERE / "tables" / "greenland_grid_mask.npz")
    x, y, mask, end = d["x"], d["y"], d["mask"], d["dh_end"].astype(float)
    end[~mask] = np.nan
    defaults = {k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"}
    with matplotlib.rc_context(defaults):                       # map sets its own font sizes
        _draw_map(x, y, mask, end)


def _draw_map(x, y, mask, end):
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
    fig.savefig(OUT / "Q1_station_map.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def summer_dates(t):
    return pd.to_datetime("2025-01-01") + pd.to_timedelta(np.asarray(t) - 1, unit="D")


def fmt_dates(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=[1, 15]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.tick_params(axis="x", rotation=30)


def q0_fda_explainer(days, P):
    t, df = P["t"], P["df"]
    lo, hi = G.JJA
    # (a) one summer at KAN_L: the most typical one (median melt among KAN_L summers)
    k = df[df.station == "KAN_L"]
    row = k.iloc[(k.melt_m - k.melt_m.median()).abs().argsort().iloc[0]]
    i = int(row.name)
    raw = P["rawT"][i]
    smooth = grid_eval(P["XT"][i:i + 1], t)[0]
    # (b) FPCA of all summer temperature curves
    fp = FPCA(n_components=3).fit(P["XT"])
    sc = fp.transform(P["XT"])
    mu = grid_eval(P["XT"], t).mean(0)
    phi = grid_eval(fp.components_, t)[0]
    sd = sc[:, 0].std()
    if (phi * sd).mean() < 0:                    # orient: positive = warmer than average
        phi = -phi
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    d = summer_dates(t)
    axes[0].scatter(d, raw, s=22, color="#888888", label="daily data", zorder=2)
    axes[0].plot(d, smooth, color=NAVY, lw=3.5, label="smooth curve", zorder=3)
    axes[0].axhline(0, color="grey", lw=1)
    axes[0].set(title=f"(a) KAN_L, summer {int(row.year)}", ylabel="Air temperature (°C)")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    axes[1].plot(d, mu + 2 * sd * phi, color=REDC, lw=3, label="warm summer")
    axes[1].plot(d, mu, color="black", lw=3.5, label="average")
    axes[1].plot(d, mu - 2 * sd * phi, color=BLUEC, lw=3, label="cool summer")
    axes[1].axhline(0, color="grey", lw=1)
    axes[1].set(title=f"(b) FPC1: {100 * fp.explained_variance_ratio_[0]:.0f}% of variation")
    for yv, lab, col in ((mu + 2 * sd * phi)[-1], "warm", REDC), (mu[-1], "average", "black"), \
            ((mu - 2 * sd * phi)[-1], "cool", BLUEC):
        axes[1].text(d[-1] + pd.Timedelta(days=2), yv, lab, color=col, va="center", fontsize=19,
                     fontweight="bold")
    axes[1].set_xlim(d[0] - pd.Timedelta(days=3), d[-1] + pd.Timedelta(days=24))
    for ax in axes:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "Q0_fda_explainer.png")
    plt.close(fig)
    print(f"   Q0: KAN_L {int(row.year)}; FPC1 {100 * fp.explained_variance_ratio_[0]:.1f}%")


def q2_beta(P, n_boot=300):
    df, y, XT, t = P["df"], P["y"], P["XT"], P["t"]
    lo, hi = G.JJA
    pdd = df.pdd.values.reshape(-1, 1)

    def fit(idx, lam):
        m = FLinearRegression(coef_basis=[None, BSplineBasis((lo, hi), n_basis=12)],
                              regularization=[None, L2Regularization(LinearDifferentialOperator(2),
                                                                     regularization_parameter=lam)])
        return m.fit([pdd[idx], XT[idx]], y[idx])
    rows = np.arange(len(df))
    lams = np.logspace(2, 10, 9)
    scores = [r2(y, F.loso(df, lambda tr, te, l=l: fit(rows[tr], l).predict([pdd[te], XT[te]])))
              for l in lams]
    lam = lams[int(np.argmax(scores))]
    est = grid_eval(fit(rows, lam).coef_[1], t)[0]
    rng = np.random.default_rng(3)                       # same seed and resampling as F3
    sites = df.site.unique()
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(sites, len(sites), replace=True)
        idx = np.concatenate([np.flatnonzero(df.site.values == s) for s in pick])
        boots.append(grid_eval(fit(idx, lam).coef_[1], t)[0])
    blo, bhi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    d = summer_dates(t)
    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    ax.fill_between(d, 1000 * blo, 1000 * bhi, color=BLUEC, alpha=0.22, label="95% band (sites resampled)")
    ax.plot(d, 1000 * est, color=BLUEC, lw=4, label="β(t)")
    ax.axhline(0, color="grey", lw=1.2)
    ax.set(ylabel="Extra melt per °C (mm per day)")
    ax.legend(frameon=False, loc="upper center")
    fmt_dates(ax)
    fig.savefig(OUT / "Q2_beta_with_pdd.png")
    plt.close(fig)
    print(f"   Q2: lambda {lam:.0e}")


def q3_partial_dependence(P):
    df, y = P["df"], P["y"]
    rawT = np.array([pd.Series(r).interpolate(limit_direction="both").values for r in P["rawT"]])
    rawA = np.array([pd.Series(r).interpolate(limit_direction="both").values for r in P["rawA"]])
    build = M.make_features(P, np.c_[rawT, rawA])
    every = np.ones(len(df), bool)
    A, _, cols = build("FPC + scalars", every, every)
    cfg = M.inner_choice(df, y, every, lambda c, tr, te: M.gbm(c).fit(
        build("FPC + scalars", tr, te)[0], y[tr]).predict(build("FPC + scalars", tr, te)[1]),
        M.GBM_GRID)
    models = {"gradient boosting": (M.gbm(cfg).fit(A, y), NAVY),
              "random forest": (M.rf().fit(A, y), TEALC)}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8))
    for ax, f, lab in zip(axes, ["pdd", "albedo_mean"], ["PDD (°C·days above 0)", "Mean summer albedo"]):
        j = cols.index(f)
        grid = np.linspace(*np.percentile(A[:, j], [2, 98]), 60)
        for name, (m, col) in models.items():
            vals = []
            for v in grid:
                Av = A.copy()
                Av[:, j] = v
                vals.append(m.predict(Av).mean())
            ax.plot(grid, vals, color=col, lw=3.5, label=name)
        ax.set(xlabel=lab)
    axes[0].set_ylabel("Predicted melt (m)")
    axes[1].axvspan(0.6, 0.7, color=GOLDC, alpha=0.25, lw=0)
    axes[1].text(0.65, axes[1].get_ylim()[1], "snow →\nbare ice", ha="center", va="top", fontsize=17)
    fig.tight_layout(w_pad=2, rect=(0, 0, 1, 0.88))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.0))
    fig.savefig(OUT / "Q3_partial_dependence.png")
    plt.close(fig)
    print(f"   Q3: gbm cfg {cfg}")


def q4_regional(days, ds):
    SC = F.satellite_curves(ds)
    xy = F.station_xy(days)
    X2, Y2 = np.meshgrid(ds.x.values, ds.y.values)
    xs, ys = X2.ravel()[SC["ok"]], Y2.ravel()[SC["ok"]]
    Y, tyr = SC["Y"], SC["tyr"]
    err_mean = np.nanmean(SC["err"], axis=1)
    reg, low = {}, {}
    for site, sts in F.SITES.items():
        sts = [s for s in sts if s in xy]
        if not sts:
            continue
        cx = np.mean([xy[s][0] for s in sts])
        cy = np.mean([xy[s][1] for s in sts])
        m = np.hypot(xs - cx, ys - cy) / 1000 <= F.SITE_RADIUS_KM
        if m.sum() < 10:
            continue
        reg[site] = np.median(Y[m], axis=0)
        low[site] = float(np.median(err_mean[m])) > 1.0
    basis = BSplineBasis((tyr[0], tyr[-1]), n_basis=10)

    def make(lam):
        return BasisSmoother(basis, smoothing_parameter=lam,
                             regularization=L2Regularization(LinearDifferentialOperator(2)),
                             return_basis=True)
    fdR = skfda.FDataGrid(np.array(list(reg.values())), grid_points=tyr)
    _, lam = G.gcv_search(fdR, make, np.logspace(-4, 4, 17))
    tt = np.linspace(1994, 2025, 400)
    level = grid_eval(make(lam).fit_transform(fdR), tt)
    order = sorted(reg, key=lambda s: level[list(reg).index(s)][-1])
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(order)))
    fig, ax = plt.subplots(figsize=(10.8, 7.6))
    for c, s in zip(cmap, order):
        i = list(reg).index(s)
        ax.plot(tt, level[i], color=c, lw=3.5, ls="--" if low[s] else "-", label=s + (" *" if low[s] else ""))
    ax.axhline(0, color="grey", lw=1.2)
    ax.set(xlabel="Year", ylabel="Elevation change since 1992 (m)")
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=17)
    ax.text(0.02, 0.98, "* low confidence (high satellite uncertainty)", transform=ax.transAxes,
            ha="left", va="top", fontsize=15, color="#555555")
    fig.savefig(OUT / "Q4_regional_change.png")
    plt.close(fig)
    print(f"   Q4: lambda {lam:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--only", nargs="*", default=["Q0", "Q1", "Q2", "Q3", "Q4"])
    a = ap.parse_args()
    if "Q1" in a.only:
        if not (HERE / "tables" / "greenland_grid_mask.npz").exists():
            make_grid_mask(a.data)
        q1_station_map()
        if set(a.only) == {"Q1"}:
            print("done")
            return
    days = G.load_station_years(Path(a.data))
    P = F.prepare_summer(days)
    if "Q0" in a.only:
        q0_fda_explainer(days, P)
    if "Q3" in a.only:
        q3_partial_dependence(P)
    if "Q2" in a.only:
        q2_beta(P)
    if "Q4" in a.only:
        import xarray as xr
        q4_regional(days, xr.open_dataset(Path(a.data) / "c3s_greenland_sec.nc"))
    print("done")


if __name__ == "__main__":
    main()
