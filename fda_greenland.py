"""
DSCI 450 - Part 2b: Functional data analysis of Greenland ice-sheet data.

Applies the tutorial's methods (fda_tutorial_replication.py) to my datasets:

  G1  Yearly air-temperature curves at 21 PROMICE/GC-NET stations: Fourier smoothing with a
      harmonic-acceleration penalty (lambda by GCV), functional mean/SD, functional boxplot
  G2  Functional PCA of all station-year temperature curves
  G3  Scalar-on-function regression: summer melt ~ summer temperature (and albedo) curves,
      compared with the one-number baseline (positive degree days), leave-one-site-out
  G4  Station vs satellite: surface lowering at each station vs Copernicus elevation
      change in the station's 5 km grid cell
  G5  FPCA + k-means clustering of 67,920 satellite elevation-change curves (1992-2026)

Data (in Capstone/data/): the 5 station CSVs from Part 1.py, the 16 added by
download_stations.py, and c3s_greenland_sec.nc. Missing stations are skipped.

Setup:  pip install scikit-fda "multimethod<2" pandas matplotlib scipy scikit-learn \
        xarray netCDF4 pyproj
Run:    python fda_greenland.py            (expects the data in ./data)
        python fda_greenland.py --data /path/to/data
Output: figs_greenland/*.png and tables/greenland_results.txt
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import skfda
from skfda.representation.basis import FourierBasis, BSplineBasis
from skfda.preprocessing.smoothing import BasisSmoother
from skfda.misc.regularization import L2Regularization
from skfda.misc.operators import LinearDifferentialOperator
from skfda.preprocessing.dim_reduction import FPCA
from skfda.exploratory.visualization import Boxplot
from skfda.exploratory.depth import ModifiedBandDepth
from skfda.ml.regression import LinearRegression as FLinearRegression
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
FIG = HERE / "figs_greenland"
TAB = HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

# Ice-sheet melt-zone stations (original 5 + 16 added with download_stations.py).
# Any station whose CSV is not in the data folder is skipped.
STATIONS = ["KAN_L", "KAN_M", "KAN_U", "QAS_L", "NUK_L",
            "KPC_L", "KPC_U", "SCO_L", "SCO_U", "TAS_L", "QAS_M", "QAS_U",
            "NUK_U", "UPE_L", "UPE_U", "THU_L", "THU_U",
            "SWC", "JAR", "TAS_A", "TAS_U"]       # 4 more added after check_more_stations.py
COLORS = {}          # station -> colour by elevation, filled in load_station_years()
ELEV = {}            # station -> elevation (m)
ELEV_CMAP = plt.cm.viridis_r
JJA = (152, 243)                 # day-of-year range of June 1 - Aug 31 (365-day years)
MAX_JUMP = 0.5                   # m/day; larger surface-height jumps = sensor resets
MIN_COVER = 0.8                  # keep a curve only if >= 80% of its days are observed
MAX_GAP_DAYS = 20                # surface-height gaps up to this long are interpolated
MAX_BRIDGE_RATE = 0.15           # m/day; a bridged gap implying faster change is a likely reset


def site_of(station):
    """Stations at the same site share weather, so they are not independent: KAN_L/M/U are one
    site, TAS_L/A/U one site, and SWC and JAR (both near Ilulissat) one site."""
    return {"SWC": "SWC/JAR", "JAR": "SWC/JAR"}.get(station, station.split("_")[0])


def fill_short_gaps(s, max_gap, max_rate=None):
    """Linearly interpolate interior gaps of at most `max_gap` consecutive missing days. Longer
    gaps stay missing, and so does any gap whose bridge would imply more than `max_rate` change
    per day: a sensor reset hidden in a gap would otherwise be spread into small daily steps
    that pass the jump filter."""
    v = s.to_numpy(dtype=float).copy()
    isna = np.isnan(v)
    i, n = 0, len(v)
    while i < n:
        if not isna[i]:
            i += 1
            continue
        j = i
        while j < n and isna[j]:
            j += 1
        run = j - i                                   # missing days i..j-1
        if 0 < i and j < n and run <= max_gap:
            step = (v[j] - v[i - 1]) / (run + 1)
            if max_rate is None or abs(step) <= max_rate:
                v[i:j] = v[i - 1] + step * np.arange(1, run + 1)
        i = j
    return pd.Series(v, index=s.index)


def height_change(z, max_gap=MAX_GAP_DAYS):
    """Daily surface-height change with short, plausible gaps bridged and reset jumps removed."""
    dz = fill_short_gaps(z, max_gap, MAX_BRIDGE_RATE).diff()
    return dz.where(dz.abs() <= MAX_JUMP)


def window_series(g, var, lo, hi):
    """One station-year of `var` on days lo..hi, with gaps filled from the WHOLE year (linear
    inside the year, nearest value at the year's ends), so the edges of a window use the
    neighbouring days instead of being flat-filled from inside the window."""
    full = g.set_index("doy")[var].reindex(range(1, 366))
    return full.interpolate(limit_direction="both").loc[lo:hi]

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
LOG = []


def note(s=""):
    print(s)
    LOG.append(s)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"   saved figs_greenland/{name}")


def grid_eval(fd, t):
    return np.squeeze(fd(t), axis=-1)


def gcv_search(fd, make_smoother, lams):
    """GCV(lambda) = n * SSE / (n - tr H)^2, averaged over curves (same as the tutorial)."""
    Y = fd.data_matrix[..., 0]
    n = Y.shape[1]
    scores = []
    for lam in lams:
        H = make_smoother(lam).fit(fd).hat_matrix()
        sse = ((Y - Y @ H.T) ** 2).sum(axis=1)
        scores.append(np.mean(n * sse / (n - np.trace(H)) ** 2))
    return np.array(scores), lams[int(np.argmin(scores))]


def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def loso_nested_penalty(make_model, X, y, groups, lams):
    """Leave-one-group-out predictions (groups = sites) where the penalty is chosen INSIDE each
    training fold by an inner leave-one-group-out loop, so the held-out group never influences
    the choice (choosing it on the outer folds and reporting that R2 would be optimistic)."""
    out = np.full(len(y), np.nan)
    chosen = {}
    for s in np.unique(groups):
        te = groups == s
        tr_idx = np.flatnonzero(~te)
        g_tr = groups[tr_idx]
        scores = []
        for lam in lams:
            pred = np.full(len(tr_idx), np.nan)
            for s2 in np.unique(g_tr):
                m2 = g_tr == s2
                pred[m2] = make_model(lam).fit(X[tr_idx[~m2]], y[tr_idx[~m2]]).predict(X[tr_idx[m2]])
            scores.append(r2(y[tr_idx], pred))
        lam_best = lams[int(np.argmax(scores))]
        chosen[s] = lam_best
        out[te] = make_model(lam_best).fit(X[tr_idx], y[tr_idx]).predict(X[te])
    return out, chosen


# ---------------------------------------------------------------------------
# Data: one row per station-year, 365-day curves
# ---------------------------------------------------------------------------
def load_station_years(data_dir):
    """Return a long table of daily values with station, year, day-of-year (1-365)."""
    frames = []
    found = [st for st in STATIONS if (data_dir / f"{st}_day.csv").exists()]
    missing = [st for st in STATIONS if st not in found]
    if missing:
        note(f"   (no file for {', '.join(missing)} - run download_stations.py to add them)")
    STATIONS[:] = found
    for st in STATIONS:
        d = pd.read_csv(data_dir / f"{st}_day.csv", index_col=0, parse_dates=True)
        d = d.resample("D").mean(numeric_only=True)
        d = d[~((d.index.month == 2) & (d.index.day == 29))]       # drop leap days
        leap_shift = (d.index.is_leap_year & (d.index.month > 2)).astype(int)
        d["doy"] = d.index.day_of_year - leap_shift
        d["year"] = d.index.year
        d["station"] = st
        d["alt"] = d["alt"].median() if "alt" in d else np.nan
        d["lat"] = d["lat"].median() if "lat" in d else np.nan
        d["lon"] = d["lon"].median() if "lon" in d else np.nan
        frames.append(d)
        ELEV[st] = float(d["alt"].iloc[0])
    norm = plt.Normalize(min(ELEV.values()), max(ELEV.values()))
    for st, z in ELEV.items():
        COLORS[st] = ELEV_CMAP(norm(z))
    return pd.concat(frames)


def elev_colorbar(fig, ax):
    sm = plt.cm.ScalarMappable(cmap=ELEV_CMAP, norm=plt.Normalize(min(ELEV.values()),
                                                                  max(ELEV.values())))
    fig.colorbar(sm, ax=ax, label="Station elevation (m)")


def build_curves(days, var, doy_range=(1, 365)):
    """Matrix of curves (one per station-year) for `var` over doy_range, gaps interpolated.

    A station-year is kept only if >= MIN_COVER of its days are observed.
    """
    lo, hi = doy_range
    rows, keys = [], []
    for (st, yr), g in days.groupby(["station", "year"]):
        s = g.set_index("doy")[var].reindex(range(lo, hi + 1))
        if s.notna().mean() < MIN_COVER:
            continue
        rows.append(window_series(g, var, lo, hi).values)
        keys.append((st, yr))
    return np.array(rows), pd.DataFrame(keys, columns=["station", "year"])


def summer_melt_table(days, min_cover=None):
    """Scalar response: June-August surface lowering per station-summer (m).

    Gaps are treated the same way as in the curves: temperature and albedo come from the same
    gap-filled series as the curves (window_series), and surface-height gaps are bridged on the
    station's FULL record (up to MAX_GAP_DAYS, and only if the implied change is plausible), so
    a gap at the start or end of summer is handled like one in the middle. Melt = surface
    lowering from June 1 to August 31.
    """
    min_cover = MIN_COVER if min_cover is None else min_cover
    out = []
    for st, gs in days.groupby("station"):
        dz_all = height_change(gs["z_surf_combined"])           # bridged on the full record
        for yr, g in gs.groupby("year"):
            j = g[(g.doy >= JJA[0]) & (g.doy <= JJA[1])].set_index("doy")
            j = j.reindex(range(JJA[0], JJA[1] + 1))
            if j["z_surf_combined"].notna().mean() < min_cover \
                    or j["t_u"].notna().mean() < min_cover:
                continue
            dz = dz_all[(g.index)][(g.doy > JJA[0]).values & (g.doy <= JJA[1]).values]
            t = window_series(g, "t_u", *JJA)
            a = window_series(g, "albedo", *JJA)
            out.append({"station": st, "year": yr, "melt_m": -dz.sum(),
                        "pdd": t.clip(lower=0).sum(), "albedo_mean": a.mean()})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# G1  Yearly temperature curves: smoothing, functional mean/SD, boxplot
# ---------------------------------------------------------------------------
def g1_temperature_curves(days):
    note("\nG1  Yearly air-temperature curves (Fourier + harmonic acceleration, GCV)")
    Y, keys = build_curves(days, "t_u")
    t = np.arange(1, 366)
    fd = skfda.FDataGrid(Y, grid_points=t)
    w = 2 * np.pi / 365
    L = LinearDifferentialOperator(weights=[0, w ** 2, 0, 1])

    def make(lam):
        return BasisSmoother(FourierBasis((1, 365), n_basis=65, period=365),
                             smoothing_parameter=lam, regularization=L2Regularization(L),
                             return_basis=True)
    lams = np.logspace(0, 9, 19)
    gcv, lam = gcv_search(fd, make, lams)
    fdb = make(lam).fit_transform(fd)
    S = grid_eval(fdb, t)
    note(f"   {len(keys)} station-years with >= {MIN_COVER:.0%} of days "
         f"from {keys.station.nunique()} stations")
    note(f"   GCV-optimal lambda = {lam:.3g}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    axes[0].semilogx(lams, gcv, marker="o", ms=3)
    axes[0].axvline(lam, color="red", ls="--", label=f"λ = {lam:.2g}")
    axes[0].set(title="GCV curve (all station-years)", xlabel="λ", ylabel="GCV score")
    axes[0].legend(frameon=False)
    for st in STATIONS:
        m = keys.station.values == st
        if m.any():
            axes[1].plot(t, S[m].mean(0), color=COLORS[st], lw=1.6)
    axes[1].axhline(0, color="grey", lw=0.8, ls="--")
    axes[1].set(title="Functional mean curve of each station", xlabel="Day of year",
                ylabel="Air temperature (°C)")
    elev_colorbar(fig, axes[1])

    k = keys.station.values == "KAN_L"
    sub = skfda.FDataGrid(S[k], grid_points=t)
    bp = Boxplot(sub, depth_method=ModifiedBandDepth(), axes=axes[2])
    bp.plot()
    yrs = keys.year.values[k]
    out = [str(y) for y in yrs[np.asarray(bp.outliers)]]
    median_year = yrs[int(np.argmax(ModifiedBandDepth()(sub)))]
    axes[2].set(title=f"KAN_L functional boxplot: median year {median_year}, "
                      f"outliers {', '.join(out) if out else 'none'}",
                xlabel="Day of year", ylabel="°C")
    note(f"   KAN_L: deepest (most typical) year = {median_year}; "
         f"outlying years = {out or 'none'}")
    st_mean = pd.Series({st: S[keys.station.values == st].mean() for st in keys.station.unique()})
    note(f"   coldest station on average: {st_mean.idxmin()} ({st_mean.min():.1f} °C); warmest: "
         f"{st_mean.idxmax()} ({st_mean.max():.1f} °C)")
    fig.suptitle(f"G1. Yearly temperature curves at {keys.station.nunique()} stations "
                 f"({len(keys)} station-years); coldest on average: {st_mean.idxmin()}", y=1.03)
    save(fig, "G1_temperature_curves.png")
    return S, keys


# ---------------------------------------------------------------------------
# G2  FPCA of all station-year temperature curves
# ---------------------------------------------------------------------------
def g2_fpca(S, keys):
    note("\nG2  Functional PCA of station-year temperature curves")
    t = np.arange(1, 366)
    fd = skfda.FDataGrid(S, grid_points=t)
    fp = FPCA(n_components=4).fit(fd)
    scores = fp.transform(fd)
    ev = fp.explained_variance_ratio_
    note("   variance explained: " + ", ".join(f"PC{i + 1} {100 * v:.1f}%"
                                               for i, v in enumerate(ev)))
    comps = grid_eval(fp.components_, t)
    mu = S.mean(0)
    sd_scores = scores.std(0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for i, ax in enumerate(axes[:2]):
        pert = 2 * sd_scores[i] * comps[i]
        ax.plot(t, mu, color="black", lw=2, label="mean")
        ax.plot(t, mu + pert, color="#c0392b", lw=1.5, label="mean + 2 SD × PC")
        ax.plot(t, mu - pert, color="#2e86c1", lw=1.5, label="mean − 2 SD × PC")
        ax.set(title=f"PC{i + 1}: {100 * ev[i]:.0f}% of variance", xlabel="Day of year",
               ylabel="°C")
        ax.legend(frameon=False, fontsize=8)
    axes[2].scatter(scores[:, 0], scores[:, 1], s=16,
                    c=[COLORS[st] for st in keys.station.values])
    axes[2].set(title="Each station-year as a point (colour = elevation)", xlabel="PC1 score",
                ylabel="PC2 score")
    elev_colorbar(fig, axes[2])
    fig.suptitle(f"G2. FPCA of {len(keys)} station-year temperature curves: PC1 "
                 f"{100 * ev[0]:.0f}%, PC2 {100 * ev[1]:.0f}% of variance", y=1.03)
    save(fig, "G2_temperature_fpca.png")
    pd.concat([keys, pd.DataFrame(scores, columns=[f"PC{i + 1}" for i in range(4)])],
              axis=1).to_csv(TAB / "G2_fpca_scores.csv", index=False)


# ---------------------------------------------------------------------------
# G3  Scalar-on-function regression: melt ~ summer curves, vs PDD baseline
# ---------------------------------------------------------------------------
def fpca_scores(train, test, p):
    fp = FPCA(n_components=p).fit(train)
    return fp.transform(train), fp.transform(test)


def g3_melt_regression(days):
    note("\nG3  Scalar-on-function regression of summer melt (leave-one-site-out)")
    melt = summer_melt_table(days)
    lo, hi = JJA
    t = np.arange(lo, hi + 1)
    T, kT = build_curves(days, "t_u", JJA)
    A, kA = build_curves(days, "albedo", JJA)
    df = (melt.merge(kT.assign(iT=range(len(kT))), on=["station", "year"])
              .merge(kA.assign(iA=range(len(kA))), on=["station", "year"]))
    df = df.dropna(subset=["melt_m", "pdd", "albedo_mean"]).reset_index(drop=True)
    y = df.melt_m.values
    note(f"   {len(df)} station-summers with temperature, albedo and surface height "
         f"(June 1 - Aug 31)")

    def smooth(Y):
        fd = skfda.FDataGrid(Y, grid_points=t)

        def make(lam):
            return BasisSmoother(BSplineBasis((lo, hi), n_basis=25), smoothing_parameter=lam,
                                 regularization=L2Regularization(LinearDifferentialOperator(2)),
                                 return_basis=True)
        _, lam = gcv_search(fd, make, np.logspace(-2, 5, 15))
        return make(lam).fit_transform(fd), lam
    XT, lamT = smooth(T[df.iT.values])
    XA, lamA = smooth(A[df.iA.values])
    note(f"   smoothing: 25 cubic B-splines, 2nd-derivative penalty, GCV lambda = "
         f"{lamT:.3g} (temperature), {lamA:.3g} (albedo)")

    groups = df.station.map(site_of).values          # leave one SITE out (see site_of)
    note(f"   evaluation: leave-one-site-out ({len(np.unique(groups))} sites), because stations "
         f"at one site share weather")

    def make_flr(lam_):
        return FLinearRegression(
            coef_basis=[BSplineBasis((lo, hi), n_basis=12)],
            regularization=L2Regularization(LinearDifferentialOperator(2),
                                            regularization_parameter=lam_))

    def loso_pred(lam_):
        out = np.zeros(len(df))
        for st_ in np.unique(groups):
            te_, tr_ = groups == st_, groups != st_
            out[te_] = make_flr(lam_).fit(XT[tr_], y[tr_]).predict(XT[te_])
        return out
    beta_lams = np.logspace(2, 12, 11)
    # penalty used for the β(t) plot: chosen by leave-one-site-out CV on all sites
    lam_beta = beta_lams[int(np.argmax([r2(y, loso_pred(l_)) for l_ in beta_lams]))]
    note(f"   roughness penalty on β chosen by leave-one-site-out CV: {lam_beta:.3g} "
         f"(used for the β(t) plot; the R2 below chooses it inside each fold instead)")
    pen_pred, pen_chosen = loso_nested_penalty(make_flr, XT, y, groups, np.logspace(2, 12, 6))

    preds = {k: np.zeros(len(df)) for k in
             ["Baseline: PDD", "Baseline: PDD + mean albedo",
              "Functional: temperature curve (FPCA, p = 3)",
              "Functional: temperature curve (penalized β)",
              "Functional: temperature + albedo curves (FPCA, p = 3 + 3)"]}
    for st in np.unique(groups):
        te, tr = groups == st, groups != st
        for name, cols in [("Baseline: PDD", ["pdd"]),
                           ("Baseline: PDD + mean albedo", ["pdd", "albedo_mean"])]:
            m = LinearRegression().fit(df.loc[tr, cols], y[tr])
            preds[name][te] = m.predict(df.loc[te, cols])
        sT_tr, sT_te = fpca_scores(XT[tr], XT[te], 3)
        preds["Functional: temperature curve (FPCA, p = 3)"][te] = \
            LinearRegression().fit(sT_tr, y[tr]).predict(sT_te)
        sA_tr, sA_te = fpca_scores(XA[tr], XA[te], 3)
        preds["Functional: temperature + albedo curves (FPCA, p = 3 + 3)"][te] = \
            LinearRegression().fit(np.c_[sT_tr, sA_tr], y[tr]).predict(np.c_[sT_te, sA_te])

    preds["Functional: temperature curve (penalized β)"] = pen_pred
    rows = [(k, r2(y, v), np.sqrt(((y - v) ** 2).mean())) for k, v in preds.items()]
    res = pd.DataFrame(rows, columns=["model", "LOSiteO_R2", "LOSiteO_RMSE_m"])
    res.to_csv(TAB / "G3_melt_regression.csv", index=False)
    for k, a, b in rows:
        note(f"   {k:<58} R² = {a:.3f}   RMSE = {b:.2f} m")

    # beta(t) for the penalized model, fitted on all station-summers
    beta = grid_eval(make_flr(lam_beta).fit(XT, y).coef_[0], t)[0]
    rng = np.random.default_rng(1)
    boots = []
    sites = np.unique(groups)
    for _ in range(200):                     # bootstrap band for beta(t), resampling whole sites
        i = np.concatenate([np.flatnonzero(groups == s_) for s_ in rng.choice(sites, len(sites))])
        boots.append(grid_eval(make_flr(lam_beta).fit(XT[i], y[i]).coef_[0], t)[0])
    blo, bhi = np.percentile(boots, [2.5, 97.5], axis=0)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(t - 1, unit="D")
    above = blo > 0
    edges = np.flatnonzero(np.diff(np.r_[0, above.astype(int), 0]))
    spans = [f"{dates[a]:%b %d}-{dates[b - 1]:%b %d}" for a, b in zip(edges[::2], edges[1::2])]
    note(f"   β(t) 95% band (sites resampled) is above zero on {above.sum()} of {len(t)} days"
         + (f": {', '.join(spans)}" if spans else ""))

    fig, axes = plt.subplots(1, 3, figsize=(20, 4.6), gridspec_kw={"wspace": 0.55})
    Tt = grid_eval(XT, t)
    for st in STATIONS:
        m = df.station.values == st
        if m.any():
            axes[0].plot(dates, Tt[m].T, color=COLORS[st], lw=0.6, alpha=0.5)
    axes[0].set(title="Smoothed summer temperature curves (predictors)", ylabel="°C")
    elev_colorbar(fig, axes[0])
    axes[1].fill_between(dates, blo, bhi, color="#3b75af", alpha=0.2,
                         label="95% band (sites resampled)")
    axes[1].plot(dates, beta, lw=2, color="#3b75af", label="β(t)")
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set(title=f"Estimated β(t) (penalty {lam_beta:.0e}, chosen by CV)",
                ylabel="m of melt per (°C · day)")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes[:2]:
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonthday=[1, 15]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
        ax.tick_params(axis="x", labelsize=8, rotation=30)
    short = {"Baseline: PDD": "PDD (one number)",
             "Baseline: PDD + mean albedo": "PDD + mean albedo",
             "Functional: temperature curve (FPCA, p = 3)": "Temperature curve (FPCA)",
             "Functional: temperature curve (penalized β)": "Temperature curve (penalized β)",
             "Functional: temperature + albedo curves (FPCA, p = 3 + 3)":
                 "Temperature + albedo curves"}
    res_sorted = res.iloc[::-1]
    colors = ["#3b75af" if "Functional" in m else "#999999" for m in res_sorted.model]
    axes[2].barh([short[m] for m in res_sorted.model], res_sorted.LOSiteO_R2, color=colors)
    for i, v in enumerate(res_sorted.LOSiteO_R2):
        axes[2].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    axes[2].set(xlim=(0, 1), xlabel="Leave-one-site-out R²",
                title="Grey = one-number baselines, blue = functional")
    axes[2].tick_params(axis="y", labelsize=8)
    r2d = dict(zip(res.model, res.LOSiteO_R2))
    fig.suptitle("G3. Summer melt = α + ∫ β(t) temperature(t) dt, "
                 f"{len(df)} station-summers, {df.station.nunique()} stations at "
                 f"{len(np.unique(groups))} sites. Leave-one-site-out R²: PDD "
                 f"{r2d['Baseline: PDD']:.2f}, temperature curve "
                 f"{r2d['Functional: temperature curve (penalized β)']:.2f}, temperature + albedo "
                 f"curves {r2d['Functional: temperature + albedo curves (FPCA, p = 3 + 3)']:.2f}",
                 y=1.03)
    save(fig, "G3_melt_regression.png")


# ---------------------------------------------------------------------------
# G4  Station surface lowering vs satellite elevation change at the station's cell
# ---------------------------------------------------------------------------
def g4_station_vs_satellite(days, ds):
    from pyproj import Transformer
    note("\nG4  Station vs satellite (nearest satellite cell with >= 90% of months)")
    note("   note: each monthly satellite value comes from a 3-5 year moving window, so year-to-"
         "year changes are strongly smoothed")
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)
    dh = ds["dh"]
    good = (np.isfinite(dh.transpose("y", "x", "time").values).mean(axis=2) >= 0.9)
    ncol = 6
    nrow = int(np.ceil(len(STATIONS) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(22, 3.3 * nrow), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(STATIONS):]:
        ax.axis("off")
    rows = []
    for ax, st in zip(axes, STATIONS):
        g = days[days.station == st]
        x, yy = tr.transform(g["lon"].iloc[0], g["lat"].iloc[0])
        # nearest grid cell that has satellite data in >= 90% of months
        X2, Y2 = np.meshgrid(ds.x.values, ds.y.values)
        dist = np.hypot(X2 - x, Y2 - yy)
        dist[~good] = np.inf
        iy, ix = np.unravel_index(np.argmin(dist), dist.shape)
        km_away = dist[iy, ix] / 1000
        sat = dh.isel(x=ix, y=iy).to_series()
        sat.index = pd.to_datetime(sat.index).to_period("M").to_timestamp()
        sat = sat.groupby(level=0).mean()                            # one value per month
        # cleaned surface height: short gaps bridged, reset jumps removed; change across gaps
        # longer than MAX_GAP_DAYS cannot be measured and counts as zero (reported below)
        dz = height_change(g["z_surf_combined"])
        n_long = int((dz.isna() & g["z_surf_combined"].shift().notna()
                      & g["z_surf_combined"].isna()).sum())
        z = dz.fillna(0).cumsum()
        z = z.where(fill_short_gaps(g["z_surf_combined"], MAX_GAP_DAYS).notna())
        zm = z.resample("MS").mean()
        both = pd.concat({"station": zm, "satellite": sat}, axis=1).dropna()
        if len(both) < 24:
            note(f"   {st}: too little overlap")
            continue
        both = both - both.iloc[0]                                   # common starting point
        sep = both[both.index.month == 9]
        dyr = sep.diff().dropna()                                    # Sep-to-Sep change
        rr = dyr.corr().iloc[0, 1] if len(dyr) > 2 else np.nan
        tot = both.iloc[-1]
        rows.append((st, km_away, len(dyr), rr, tot.station, tot.satellite, n_long))
        note(f"   {st}: cell {km_away:.1f} km away; {len(dyr)} Sep-to-Sep changes, r = {rr:.2f}; "
             f"change over overlap: station {tot.station:.1f} m, satellite {tot.satellite:.1f} m")
        ax.plot(both.index, both.station, color="#c0392b", lw=1.5, label="station")
        ax.plot(both.index, both.satellite, color="black", lw=1.2, label="satellite (5 km)")
        ax.set_title(f"{st} ({ELEV[st]:.0f} m): r = {rr:.2f}", fontsize=10)
        ax.tick_params(labelsize=7)
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Surface height change (m)")
    med_r = np.nanmedian([r[3] for r in rows])
    n_more = sum(r[4] < r[5] for r in rows)
    note(f"   station lowered more than its satellite cell at {n_more} of {len(rows)} stations")
    note(f"   median year-to-year correlation across {len(rows)} stations: r = {med_r:.2f}")
    fig.suptitle("G4. Station surface lowering (red) vs satellite elevation change in the "
                 f"nearest cell (black): the station lowered more at {n_more} of {len(rows)} "
                 f"stations; median Sep-to-Sep correlation r = {med_r:.2f} (satellite values are "
                 "3-5 year moving windows)", y=1.01)
    save(fig, "G4_station_vs_satellite.png")
    pd.DataFrame(rows, columns=["station", "cell_km", "n_years", "r_yearly_change",
                                "station_total_m",
                                "satellite_total_m", "gaps_not_bridged"]).to_csv(
                                    TAB / "G4_station_vs_satellite.csv",
                                                             index=False)


# ---------------------------------------------------------------------------
# G5  FPCA + k-means clustering of satellite elevation-change curves
# ---------------------------------------------------------------------------
def g5_satellite_fpca(ds, k=4):
    note("\nG5  FPCA + k-means of satellite elevation-change curves")
    dh = ds["dh"].transpose("y", "x", "time").values                # (ny, nx, nt)
    ny, nx, nt = dh.shape
    flat = dh.reshape(-1, nt)
    ok = np.isfinite(flat).all(axis=1)
    Y = flat[ok]
    tyr = (pd.to_datetime(ds.time.values) - pd.Timestamp("1992-01-01")).days / 365.25 + 1992
    fd = skfda.FDataGrid(Y, grid_points=tyr)
    fp = FPCA(n_components=3).fit(fd)
    sc = fp.transform(fd)
    ev = fp.explained_variance_ratio_
    note(f"   {ok.sum():,} complete curves x {nt} months; variance explained: " +
         ", ".join(f"PC{i + 1} {100 * v:.1f}%" for i, v in enumerate(ev)))
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(sc)
    lab = km.labels_
    order = np.argsort([Y[lab == c, -1].mean() for c in range(k)])  # most thinning first
    relabel = np.empty(k, int)
    relabel[order] = np.arange(k)
    lab = relabel[lab]
    cmap = ["#b2182b", "#ef8a62", "#67a9cf", "#2166ac"][:k]
    err_end = ds["dh_err"].isel(time=-1).values.ravel()[ok]
    names = []
    for c in range(k):
        endv = Y[lab == c, -1].mean()
        note(f"   cluster {c + 1}: mean uncertainty (dh_err) at the last month = "
             f"{np.nanmean(err_end[lab == c]):.2f} m")
        names.append(f"Cluster {c + 1}: {np.mean(lab == c):.0%} of cells, {endv:+.1f} m by 2026")
        note("   " + names[-1])

    comps = grid_eval(fp.components_, tyr)
    fig = plt.figure(figsize=(18, 5))
    ax1 = fig.add_subplot(1, 3, 1)
    for i in range(2):
        ax1.plot(tyr, comps[i], lw=2, label=f"PC{i + 1} ({100 * ev[i]:.0f}%)")
    ax1.axhline(0, color="grey", lw=0.8)
    ax1.set(title="First 2 functional PCs", xlabel="Year")
    ax1.legend(frameon=False)
    ax2 = fig.add_subplot(1, 3, 2)
    for c in range(k):
        m = lab == c
        mu, sd = Y[m].mean(0), Y[m].std(0)
        ax2.plot(tyr, mu, color=cmap[c], lw=2, label=names[c])
        ax2.fill_between(tyr, mu - sd, mu + sd, color=cmap[c], alpha=0.15)
    ax2.set(title="Cluster mean curves ± 1 SD", xlabel="Year",
            ylabel="Elevation change since 1992 (m)")
    ax2.legend(frameon=False, fontsize=7, loc="lower left")
    ax3 = fig.add_subplot(1, 3, 3)
    img = np.full(ny * nx, np.nan)
    img[ok] = lab
    img = img.reshape(ny, nx)
    from matplotlib.colors import ListedColormap
    yinc = ds.y.values[1] > ds.y.values[0]
    ax3.imshow(img, cmap=ListedColormap(cmap), origin="lower" if yinc else "upper",
               interpolation="nearest")
    ax3.set(title="Where each cluster is", xticks=[], yticks=[])
    fig.suptitle(f"G5. FPCA + k-means (k = {k}) on the PC scores of {ok.sum():,} satellite "
                 f"curves (PC1 {100 * ev[0]:.0f}%, so clusters mainly group cells by total change)",
                 y=1.03)
    save(fig, "G5_satellite_clusters.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    data_dir = Path(ap.parse_args().data)
    note(f"FDA on Greenland data (scikit-fda {skfda.__version__}); data from {data_dir}")
    # G4/G5 read the satellite NetCDF file; check the reader is installed now, not
    # after G1-G3 have run for several minutes
    try:
        import netCDF4  # noqa: F401
    except ImportError:
        raise SystemExit("netCDF4 is not installed in this Python, so the satellite file "
                         "can't be read.\nInstall it with:  python -m pip install netCDF4") from None
    days = load_station_years(data_dir)
    S, keys = g1_temperature_curves(days)
    g2_fpca(S, keys)
    g3_melt_regression(days)
    import xarray as xr
    ds = xr.open_dataset(data_dir / "c3s_greenland_sec.nc")
    g4_station_vs_satellite(days, ds)
    g5_satellite_fpca(ds)
    (TAB / "greenland_results.txt").write_text("\n".join(LOG))
    print("\nDone.")


if __name__ == "__main__":
    main()
