"""
Print-quality figures for the symposium poster (36 x 46 in): large fonts, 300 dpi, each sized
to the box it fills on the poster, so nothing has to be scaled up.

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
    ap.add_argument("--only", nargs="*", default=["Q0", "Q2", "Q3", "Q4"])
    a = ap.parse_args()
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
