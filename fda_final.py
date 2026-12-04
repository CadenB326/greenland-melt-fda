"""
DSCI 450 - Final stage: finishing the Greenland FDA analysis for the symposium.

Builds on fda_greenland.py (G1-G5) and adds the steps from the Next Steps slide and the
professor's feedback:

  F1  Basis-size check: refit the yearly and summer curves with fewer / more basis
      functions and show the smoothing, FPCA and melt results do not depend on K
  F2  Melt model with station covariates: add elevation and latitude to the
      leave-one-site-out melt models (sites, not single stations, are held out)
  F3  A more stable beta(t): fewer B-splines, an FPCA-based beta, and beta(t) with PDD in
      the model, with a bootstrap band that resamples whole sites (stations at one site share
      weather, so they are not independent)
  F4  Station vs satellite on yearly anomalies: does the satellite's year-to-year
      elevation change track the melt measured at the station? (detrended; circular-shift
      permutation test)
  F5  Checking the satellite clusters: choice of k, and whether the apparent "thickening"
      cluster survives removing high-uncertainty cells
  F6  Regional elevation change: satellite curves for the area around each station
      group, smoothed regional means and their derivative (rate of thinning over time)
  F7  Melt onset (phase vs amplitude): does an earlier start of melt add information
      beyond the temperature curve?
  F8  Functional ANOVA across regions: exact permutation test on the summer temperature
      curves, with one mean curve per site and region labels reassigned across sites
  F9  Final melt models: curves added on top of PDD and on top of PDD + monthly mean
      temperatures (do they add information beyond them?),
      number of FPCA components chosen by nested cross-validation, and an absorbed-sunlight
      (net shortwave) curve

Run:    python fda_final.py                      (expects the data in ./data)
        python fda_final.py --data /path/to/data --only F1 F2
Output: figs_final/*.png and tables/final_results.txt
"""

import argparse
import warnings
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
from skfda.ml.regression import LinearRegression as FLinearRegression
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import fda_greenland as G          # reuse the data loading and helpers from Part 2b
from fda_greenland import gcv_search, grid_eval, r2, build_curves, summer_melt_table, JJA

warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figs_final"
TAB = HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
LOG = []

# Station groups used for the regional analyses (F6, F8)
REGION_OF = {"KPC_L": "North", "KPC_U": "North", "THU_L": "North", "THU_U": "North",
             "UPE_L": "West", "UPE_U": "West", "KAN_L": "West", "KAN_M": "West",
             "KAN_U": "West", "NUK_L": "West", "NUK_U": "West",
             "QAS_L": "South", "QAS_M": "South", "QAS_U": "South",
             "TAS_L": "East", "SCO_L": "East", "SCO_U": "East",
             "SWC": "West", "JAR": "West", "TAS_A": "East", "TAS_U": "East"}
REGION_COLORS = {"North": "#5e3c99", "West": "#1b9e77", "South": "#d95f02", "East": "#2c7fb8"}
# Satellite areas: one per station site (group of stations at the same site)
SITES = {"KPC (NE)": ["KPC_L", "KPC_U"], "THU (NW)": ["THU_L", "THU_U"],
         "UPE (W)": ["UPE_L", "UPE_U"], "SWC/JAR (W)": ["SWC", "JAR"], "KAN (W)": ["KAN_L", "KAN_M", "KAN_U"],
         "NUK (SW)": ["NUK_L", "NUK_U"], "QAS (S)": ["QAS_L", "QAS_M", "QAS_U"],
         "TAS (SE)": ["TAS_L", "TAS_A", "TAS_U"], "SCO (E)": ["SCO_L", "SCO_U"]}
SITE_RADIUS_KM = 50

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def note(s=""):
    print(s)
    LOG.append(s)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"   saved figs_final/{name}")


# ---------------------------------------------------------------------------
# Shared preparation for the melt models (same data as G3)
# ---------------------------------------------------------------------------
def summer_smoother(lo, hi, n_basis, lam=None, return_basis=True):
    return BasisSmoother(BSplineBasis((lo, hi), n_basis=n_basis), smoothing_parameter=lam,
                         regularization=L2Regularization(LinearDifferentialOperator(2)),
                         return_basis=return_basis)


def prepare_summer(days, n_basis=25):
    """Station-summer table, melt response and smoothed temperature/albedo curves."""
    melt = summer_melt_table(days)
    lo, hi = JJA
    t = np.arange(lo, hi + 1)
    T, kT = build_curves(days, "t_u", JJA)
    A, kA = build_curves(days, "albedo", JJA)
    df = (melt.merge(kT.assign(iT=range(len(kT))), on=["station", "year"])
              .merge(kA.assign(iA=range(len(kA))), on=["station", "year"]))
    df = df.dropna(subset=["melt_m", "pdd", "albedo_mean"]).reset_index(drop=True)
    site = days.groupby("station")[["alt", "lat"]].first()
    df["elev_km"] = df.station.map(site.alt) / 1000
    df["lat"] = df.station.map(site.lat)
    df["region"] = df.station.map(REGION_OF)
    df["site"] = df.station.map(G.site_of)

    def smooth(Y):
        fd = skfda.FDataGrid(Y, grid_points=t)
        _, lam = gcv_search(fd, lambda l: summer_smoother(lo, hi, n_basis, l),
                            np.logspace(-2, 5, 15))
        return summer_smoother(lo, hi, n_basis, lam).fit_transform(fd), lam
    XT, lamT = smooth(T[df.iT.values])
    XA, lamA = smooth(A[df.iA.values])
    # monthly mean temperatures (a simple scalar summary of timing, used as a fairer baseline
    # for the temperature curve in F9); months by day of year in a non-leap year
    month = (pd.to_datetime("2025-01-01") + pd.to_timedelta(t - 1, unit="D")).month
    for m, nm in ((6, "t_jun"), (7, "t_jul"), (8, "t_aug")):
        df[nm] = T[df.iT.values][:, month == m].mean(axis=1)
    return dict(df=df, y=df.melt_m.values, t=t, XT=XT, XA=XA, lamT=lamT, lamA=lamA,
                rawT=T[df.iT.values], rawA=A[df.iA.values])


GROUP = "site"      # unit held out in cross-validation and resampled in bootstraps


def loso(df, fit_predict, group=None):
    """Leave-one-group-out predictions: fit_predict(train_mask, test_mask) -> preds.

    The group is a SITE by default (stations at one site share weather, so holding out a single
    station would leave its neighbours in training)."""
    col = group or GROUP
    out = np.full(len(df), np.nan)
    for g in df[col].unique():
        te = (df[col] == g).values
        out[te] = fit_predict(~te, te)
    return out


def within_r2(df, y, pred):
    """R2 for year-to-year variation: actual and predicted values centred on each station's
    mean, so differences BETWEEN stations do not count."""
    d = pd.DataFrame({"st": df.station.values, "y": y, "p": pred})
    yc = d.y - d.groupby("st").y.transform("mean")
    pc = d.p - d.groupby("st").p.transform("mean")
    return 1 - ((yc - pc) ** 2).sum() / (yc ** 2).sum()


def fpca_fit(train, test, p):
    fp = FPCA(n_components=p).fit(train)
    return fp.transform(train), fp.transform(test), fp


def rmse(y, yhat):
    return float(np.sqrt(((y - yhat) ** 2).mean()))


# ---------------------------------------------------------------------------
# F1  Basis-size check (professor's feedback: K must be large enough before penalizing)
# ---------------------------------------------------------------------------
def f1_basis_check(days):
    note("\nF1  Basis-size check: do the results depend on the number of basis functions K?")
    # (a) yearly temperature curves, Fourier basis + harmonic acceleration penalty (G1)
    Y, keys = build_curves(days, "t_u")
    t = np.arange(1, 366)
    fd = skfda.FDataGrid(Y, grid_points=t)
    w = 2 * np.pi / 365
    L = LinearDifferentialOperator(weights=[0, w ** 2, 0, 1])
    lams = np.logspace(-2, 9, 23)
    rows_y, ref = [], None
    curves, pcs = {}, {}
    for K in [25, 45, 65, 101, 151]:
        def make(lam, K=K):
            return BasisSmoother(FourierBasis((1, 365), n_basis=K, period=365),
                                 smoothing_parameter=lam, regularization=L2Regularization(L),
                                 return_basis=True)
        gcv, lam = gcv_search(fd, make, lams)
        sm = make(lam)
        fdb = sm.fit_transform(fd)
        S = grid_eval(fdb, t)
        df_eff = np.trace(sm.hat_matrix())
        pc1 = FPCA(n_components=2).fit(skfda.FDataGrid(S, grid_points=t)).explained_variance_ratio_[0]
        curves[K] = S
        fpk = FPCA(n_components=2).fit(skfda.FDataGrid(S, grid_points=t))
        pcs[K] = fpk.transform(skfda.FDataGrid(S, grid_points=t))[:, 0]
        rows_y.append(dict(K=K, gcv_lambda=lam, effective_df=df_eff, gcv_min=gcv.min(),
                           rmse_vs_raw=rmse(S, Y), pc1_pct=100 * pc1))
    ref = curves[65]
    for r in rows_y:
        r["max_diff_vs_K65_C"] = float(np.abs(curves[r["K"]] - ref).max())
        r["mean_diff_vs_K65_C"] = float(np.abs(curves[r["K"]] - ref).mean())
        r["pc1_score_corr_vs_K65"] = float(abs(np.corrcoef(pcs[r["K"]], pcs[65])[0, 1]))
    ry = pd.DataFrame(rows_y)
    note("   (a) yearly temperature curves (Fourier + harmonic acceleration, lambda by GCV):")
    for r in ry.itertuples():
        note(f"       K = {r.K:3d}: lambda = {r.gcv_lambda:8.3g}, effective df = "
             f"{r.effective_df:5.1f}, fit RMSE = {r.rmse_vs_raw:.2f} C, PC1 = {r.pc1_pct:.1f}%, "
             f"mean |difference| from K = 65 = {r.mean_diff_vs_K65_C:.2f} C, "
             f"PC1 scores vs K = 65: r = {r.pc1_score_corr_vs_K65:.3f}")

    # (b) summer curves for the melt regression (B-splines + D2 penalty, G3)
    rows_s = []
    for K in [12, 25, 50, 80]:
        P = prepare_summer(days, n_basis=K)
        df, y = P["df"], P["y"]

        def fp_temp(tr, te, P=P, y=y):
            a, b, _ = fpca_fit(P["XT"][tr], P["XT"][te], 3)
            return LinearRegression().fit(a, y[tr]).predict(b)

        def fp_both(tr, te, P=P, y=y):
            a, b, _ = fpca_fit(P["XT"][tr], P["XT"][te], 3)
            c, d, _ = fpca_fit(P["XA"][tr], P["XA"][te], 3)
            return LinearRegression().fit(np.c_[a, c], y[tr]).predict(np.c_[b, d])
        rows_s.append(dict(K=K, lambda_temp=P["lamT"], lambda_albedo=P["lamA"],
                           R2_temp_curve=r2(y, loso(df, fp_temp)),
                           R2_temp_albedo_curves=r2(y, loso(df, fp_both))))
    rs = pd.DataFrame(rows_s)
    note("   (b) summer curves for the melt model (B-splines + 2nd-derivative penalty):")
    for r in rs.itertuples():
        note(f"       K = {r.K:3d}: lambda (temp) = {r.lambda_temp:7.3g}, site-out R2 temperature "
             f"curve = {r.R2_temp_curve:.3f}, temperature + albedo = {r.R2_temp_albedo_curves:.3f}")
    ry.to_csv(TAB / "F1_basis_check_yearly.csv", index=False)
    rs.to_csv(TAB / "F1_basis_check_summer.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    axes[0].plot(ry.K, ry.effective_df, "o-", label="effective df (tr H)")
    axes[0].plot(ry.K, ry.K, ":", color="grey", label="K (no penalty)")
    axes[0].set(xlabel="Number of Fourier basis functions K", ylabel="Degrees of freedom",
                title="Yearly curves: GCV keeps almost all the\nflexibility, so the detail grows with K")
    axes[0].legend(frameon=False)
    k_st = keys.station.values == "KAN_L"
    i = int(np.flatnonzero(k_st)[0])
    axes[1].plot(t, Y[i], color="grey", lw=0.6, label="raw daily data")
    for K, c in zip([25, 65, 151], ["#2c7fb8", "red", "black"]):
        axes[1].plot(t, curves[K][i], lw=1.3, color=c, ls="-" if K != 151 else "--",
                     label=f"K = {K}")
    axes[1].set(title=f"KAN_L {keys.year.values[i]}: smooth curves for K = 25, 65, 151",
                xlabel="Day of year", ylabel="°C")
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].plot(rs.K, rs.R2_temp_curve, "o-", label="temperature curve")
    axes[2].plot(rs.K, rs.R2_temp_albedo_curves, "s-", label="temperature + albedo curves")
    axes[2].set(ylim=(0, 1), xlabel="Number of B-spline basis functions K (summer curves)",
                ylabel="Leave-one-site-out R²", title="Melt model: R² barely changes with K")
    axes[2].legend(frameon=False)
    fig.suptitle("F1. Basis-size check: the melt results do not depend on K; the yearly curves keep "
                 "more day-to-day weather as K grows", y=1.04)
    save(fig, "F1_basis_check.png")


# ---------------------------------------------------------------------------
# F2  Melt models with station covariates (elevation, latitude)
# ---------------------------------------------------------------------------
def melt_models(P, group=None):
    """Leave-one-site-out predictions for every model, including the covariate versions."""
    df, y, XT, XA = P["df"], P["y"], P["XT"], P["XA"]
    cov = ["elev_km", "lat"]
    models = {}

    def scalar(cols):
        return lambda tr, te: LinearRegression().fit(df.loc[tr, cols], y[tr]).predict(
            df.loc[te, cols])

    def curves(use_alb, extra):
        def f(tr, te):
            a, b, _ = fpca_fit(XT[tr], XT[te], 3)
            if use_alb:
                c, d, _ = fpca_fit(XA[tr], XA[te], 3)
                a, b = np.c_[a, c], np.c_[b, d]
            if extra:
                a, b = np.c_[a, df.loc[tr, extra].values], np.c_[b, df.loc[te, extra].values]
            return LinearRegression().fit(a, y[tr]).predict(b)
        return f
    models["PDD"] = scalar(["pdd"])
    models["PDD + albedo"] = scalar(["pdd", "albedo_mean"])
    models["PDD + albedo + elev + lat"] = scalar(["pdd", "albedo_mean"] + cov)
    models["Temp curve"] = curves(False, [])
    models["Temp + albedo curves"] = curves(True, [])
    models["Temp + albedo curves + elev + lat"] = curves(True, cov)
    return {k: loso(df, f, group) for k, f in models.items()}


def f2_covariates(days, P):
    note("\nF2  Melt models with station elevation and latitude (leave-one-SITE-out)")
    df, y = P["df"], P["y"]
    note(f"   {len(df)} station-summers from {df.station.nunique()} stations at "
         f"{df.site.nunique()} sites; FPCA models use p = 3 components per curve (fixed in "
         f"advance; F9 chooses p by nested cross-validation)")
    preds = melt_models(P, "site")
    preds_st = melt_models(P, "station")
    rows = [(k, r2(y, v), rmse(y, v), r2(y, preds_st[k]), within_r2(df, y, v))
            for k, v in preds.items()]
    res = pd.DataFrame(rows, columns=["model", "LOSiteO_R2", "LOSiteO_RMSE_m",
                                      "LOStationO_R2", "within_station_R2"])
    res.to_csv(TAB / "F2_melt_models.csv", index=False)
    note("   model                                site-out R2  RMSE   (station-out R2)  "
         "within-station R2")
    for k, a, b, c, d in rows:
        note(f"   {k:<36} {a:.3f}      {b:.2f} m  ({c:.3f})           {d:+.3f}")
    note("   (station-out R2 is shown only to compare: it is higher because neighbouring stations "
         "at the held-out site stay in training)")
    for fa, sb in [("Temp curve", "PDD"), ("Temp + albedo curves", "PDD + albedo"),
                   ("Temp + albedo curves + elev + lat", "PDD + albedo + elev + lat")]:
        g, lo_, hi_, frac = gain_test(y, df, preds[fa], preds[sb], seed=2)
        note(f"   R2 gain of '{fa}' over '{sb}': {g:+.3f} (95% interval over resampled sites "
             f"{lo_:+.3f} to {hi_:+.3f}; gain > 0 in {frac:.0%} of resamples)")
    show = "Temp + albedo curves + elev + lat"
    per = (pd.DataFrame({"station": df.station, "err": y - preds[show]})
           .groupby("station").err.agg(lambda e: np.sqrt((e ** 2).mean())))
    note(f"   largest errors for '{show}' (RMSE): " +
         ", ".join(f"{s} {v:.2f} m" for s, v in per.sort_values(ascending=False).head(3).items()))
    # sensitivity: require 95% of summer days observed instead of 80%
    old = G.MIN_COVER
    try:
        G.MIN_COVER = 0.95
        P95 = prepare_summer(days)
    finally:
        G.MIN_COVER = old
    p95 = melt_models(P95, "site")
    note(f"   sensitivity, >= 95% of summer days observed ({len(P95['df'])} summers, "
         f"{P95['df'].station.nunique()} stations, {P95['df'].site.nunique()} sites): " + "; ".join(
             f"{k} {r2(P95['y'], p95[k]):.3f}" for k in
             ["PDD", "PDD + albedo + elev + lat", "Temp curve", "Temp + albedo curves",
              "Temp + albedo curves + elev + lat"]))
    for fa, sb in [("Temp curve", "PDD"),
                   ("Temp + albedo curves + elev + lat", "PDD + albedo + elev + lat")]:
        g, lo_, hi_, frac = gain_test(P95["y"], P95["df"], p95[fa], p95[sb], seed=2)
        note(f"      (>= 95%) gain of '{fa}' over '{sb}': {g:+.3f} [{lo_:+.3f}, {hi_:+.3f}], "
             f"positive in {frac:.0%} of site resamples")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    cols = ["#999999", "#999999", "#666666", "#3b75af", "#3b75af", "#1f4e79"]
    rr = res.iloc[::-1]
    axes[0].barh(rr.model, rr.LOSiteO_R2, color=cols[::-1])
    for i, v in enumerate(rr.LOSiteO_R2):
        axes[0].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    axes[0].set(xlim=(0, 1), xlabel="Leave-one-site-out R²",
                title="Grey = one-number baselines, blue = functional")
    for st in df.station.unique():
        m = (df.station == st).values
        axes[1].scatter(y[m], preds[show][m], s=14, color=G.COLORS[st], label=st)
    lim = [min(y.min(), preds[show].min()) - 0.2, max(y.max(), preds[show].max()) + 0.2]
    axes[1].plot(lim, lim, "--", color="grey")
    axes[1].set(xlabel="Measured summer melt (m)", ylabel="Predicted (site left out)",
                title=show)
    G.elev_colorbar(fig, axes[1])
    fig.suptitle("F2. Melt models with station elevation and latitude (leave-one-site-out)",
                 y=1.03)
    save(fig, "F2_melt_models.png")
    return preds


# ---------------------------------------------------------------------------
# F3  A more stable beta(t), with a site-level bootstrap
# ---------------------------------------------------------------------------
def f3_beta(P, n_boot=300):
    note("\nF3  A more stable β(t): fewer basis functions and an FPCA-based β")
    df, y, XT, t = P["df"], P["y"], P["XT"], P["t"]
    lo, hi = JJA
    sites = df.site.unique()
    rng = np.random.default_rng(3)
    boot_idx = []
    for _ in range(n_boot):                       # resample whole sites
        pick = rng.choice(sites, len(sites), replace=True)
        boot_idx.append(np.concatenate([np.flatnonzero(df.site.values == s) for s in pick]))

    def flr(nb, lam):
        return FLinearRegression(coef_basis=[BSplineBasis((lo, hi), n_basis=nb)],
                                 regularization=L2Regularization(LinearDifferentialOperator(2),
                                                                 regularization_parameter=lam))

    def fpca_beta(idx, p=3):
        fp = FPCA(n_components=p).fit(XT[idx])
        s = fp.transform(XT[idx])
        g = LinearRegression().fit(s, y[idx]).coef_
        return grid_eval(fp.components_, t).T @ g      # beta(t) = sum_k gamma_k phi_k(t)

    variants = {}
    for nb in [6, 12]:
        lams = np.logspace(2, 10, 9)
        # penalty for the β(t) estimate shown: chosen by leave-one-site-out CV on all sites
        scores = [r2(y, loso(df, lambda tr, te, l=l, nb=nb: flr(nb, l).fit(XT[tr], y[tr]).predict(XT[te])))
                  for l in lams]
        lam = lams[int(np.argmax(scores))]
        # reported R2: penalty chosen inside each fold (nested), so it is not optimistic
        nested_pred, _ = G.loso_nested_penalty(lambda l, nb=nb: flr(nb, l), XT, y,
                                               df.site.values, np.logspace(2, 10, 5))
        est = grid_eval(flr(nb, lam).fit(XT, y).coef_[0], t)[0]
        boots = np.array([grid_eval(flr(nb, lam).fit(XT[i], y[i]).coef_[0], t)[0]
                          for i in boot_idx])
        variants[f"penalized, {nb} B-splines"] = (est, boots, r2(y, nested_pred))
    p_scores = r2(y, loso(df, lambda tr, te: LinearRegression().fit(
        fpca_fit(XT[tr], XT[te], 3)[0], y[tr]).predict(fpca_fit(XT[tr], XT[te], 3)[1])))
    est = fpca_beta(np.arange(len(df)))
    boots = np.array([fpca_beta(i) for i in boot_idx])
    variants["FPCA (3 components)"] = (est, boots, p_scores)

    # β(t) with PDD in the model as a scalar covariate: the curve then only has to explain
    # melt that PDD does not, so β(t) shows WHEN warmth matters beyond the PDD total
    pdd = df.pdd.values.reshape(-1, 1)

    class WithPDD:
        """melt = a + b*PDD + ∫β(t)T(t)dt; fit/predict take row indices so the nested
        penalty search can split the rows like an ordinary array."""
        def __init__(self, lam, nb=12):
            self.m = FLinearRegression(
                coef_basis=[None, BSplineBasis((lo, hi), n_basis=nb)],
                regularization=[None, L2Regularization(LinearDifferentialOperator(2),
                                                       regularization_parameter=lam)])

        def fit(self, idx, yy):
            self.m.fit([pdd[idx], XT[idx]], yy)
            return self

        def predict(self, idx):
            return self.m.predict([pdd[idx], XT[idx]])

        def beta(self):
            return grid_eval(self.m.coef_[1], t)[0]
    rows_all = np.arange(len(df))
    lams = np.logspace(2, 10, 9)
    scores = [r2(y, loso(df, lambda tr, te, l=l: WithPDD(l).fit(rows_all[tr], y[tr])
                         .predict(rows_all[te]))) for l in lams]
    lam = lams[int(np.argmax(scores))]
    nested_pred, _ = G.loso_nested_penalty(lambda l: WithPDD(l), rows_all, y, df.site.values,
                                           np.logspace(2, 10, 5))
    est = WithPDD(lam).fit(rows_all, y).beta()
    boots = np.array([WithPDD(lam).fit(i, y[i]).beta() for i in boot_idx])
    variants["penalized, 12 B-splines, PDD in model"] = (est, boots, r2(y, nested_pred))

    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(t - 1, unit="D")
    month = dates.month
    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(24, 4.3), sharey=False)
    for ax, (name, (est, boots, sc)) in zip(axes, variants.items()):
        blo, bhi = np.percentile(boots, [2.5, 97.5], axis=0)
        above = blo > 0
        # integrated effect by month: extra melt for +1 C every day of that month
        eff = {m: est[month == m].sum() for m in (6, 7, 8)}
        eff_b = {m: np.percentile(boots[:, month == m].sum(1), [2.5, 97.5]) for m in (6, 7, 8)}
        # direct tests: is June (or August) different from July?
        dif = {k: boots[:, month == a].sum(1) - boots[:, month == 7].sum(1)
               for k, a in (("Jun-Jul", 6), ("Aug-Jul", 8))}
        dif_ci = {k: np.percentile(v, [2.5, 97.5]) for k, v in dif.items()}
        rows.append(dict(model=name, LOSiteO_R2=sc, days_band_above_zero=int(above.sum()),
                         **{f"diff_{k}": est[month == (6 if k == 'Jun-Jul' else 8)].sum()
                            - est[month == 7].sum() for k in dif},
                         **{f"diff_{k}_lo": v[0] for k, v in dif_ci.items()},
                         **{f"diff_{k}_hi": v[1] for k, v in dif_ci.items()},
                         **{f"effect_{['Jun', 'Jul', 'Aug'][m - 6]}_m": eff[m] for m in (6, 7, 8)},
                         **{f"effect_{['Jun', 'Jul', 'Aug'][m - 6]}_lo": eff_b[m][0] for m in (6, 7, 8)},
                         **{f"effect_{['Jun', 'Jul', 'Aug'][m - 6]}_hi": eff_b[m][1] for m in (6, 7, 8)}))
        note(f"   {name:<26} leave-one-site-out R2 = {sc:.3f}; band above zero on {above.sum()} "
             f"of {len(t)} days")
        note("      extra melt for +1 °C on every day of the month: " + "; ".join(
            f"{['Jun', 'Jul', 'Aug'][m - 6]} {eff[m]:.2f} m [{eff_b[m][0]:.2f}, {eff_b[m][1]:.2f}]"
            for m in (6, 7, 8)))
        note("      difference from July: " + "; ".join(
            f"{k} {est[month == (6 if k == 'Jun-Jul' else 8)].sum() - est[month == 7].sum():+.2f} m "
            f"[{dif_ci[k][0]:+.2f}, {dif_ci[k][1]:+.2f}]" for k in dif))
        ax.fill_between(dates, blo, bhi, color="#3b75af", alpha=0.2, label="95% band (sites resampled)")
        ax.plot(dates, est, color="#3b75af", lw=2, label="β(t)")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set(title=f"{name}: site-out R² = {sc:.2f}", ylabel="m of melt per (°C · day)")
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonthday=[1, 15]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
        ax.tick_params(axis="x", labelsize=8, rotation=30)
    axes[0].legend(frameon=False, fontsize=8)
    note("   with PDD in the model, β(t) is the extra melt from warmth on a given day BEYOND what "
         "the PDD total predicts; the 'R2' shown for it is for PDD + curve together")
    note("   caution on timing: melt is measured as surface lowering in metres, not water "
         "equivalent. Early summer melts low-density snow, which lowers the surface more per unit "
         "of water than ice does later, so June effects in metres are inflated relative to July "
         "and August. The intervals also undercover in simulation (V3), so the month-by-month "
         "pattern is suggestive only")
    fig.suptitle("F3. β(t) with fewer basis functions, with FPCA, and with PDD in the model; "
                 "bands come from resampling whole sites (FPCA β cannot show sharp timing, see V3)",
                 y=1.03)
    save(fig, "F3_beta_stability.png")
    pd.DataFrame(rows).to_csv(TAB / "F3_beta.csv", index=False)


# ---------------------------------------------------------------------------
# Satellite helpers
# ---------------------------------------------------------------------------
def station_xy(days):
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)
    pos = days.groupby("station")[["lon", "lat"]].first()
    return {st: tr.transform(r.lon, r.lat) for st, r in pos.iterrows()}


def monthly_index(ds):
    return pd.to_datetime(ds.time.values).to_period("M").to_timestamp()


# ---------------------------------------------------------------------------
# F4  Station vs satellite on yearly anomalies
# ---------------------------------------------------------------------------
def detrend(both):
    """Remove each column's linear trend over the years (index), so a shared long-term trend
    (more melt and more thinning over time) cannot by itself create a correlation."""
    yr = both.index.values.astype(float)
    out = both.copy()
    for c in both:
        out[c] = both[c] - np.polyval(np.polyfit(yr, both[c].values, 1), yr)
    return out


def f4_yearly_anomalies(days, ds, melt_df):
    note("\nF4  Station vs satellite on yearly anomalies")
    note("   caution: each monthly satellite value comes from a 3-5 year moving window, so a "
         "yearly satellite change also reflects neighbouring years; this test was added after "
         "the nearest-cell comparison (G4) gave a weak result")
    xy = station_xy(days)
    X2, Y2 = np.meshgrid(ds.x.values, ds.y.values)
    dh_tyx = ds["dh"].transpose("time", "y", "x").values          # explicit axis order
    good = np.isfinite(dh_tyx).mean(axis=0) >= 0.9
    tidx = monthly_index(ds)
    rows, pts, series = [], [], {}
    for st in G.STATIONS:
        x, yy = xy[st]
        dist = np.hypot(X2 - x, Y2 - yy) / 1000
        cells = good & (dist <= 10)                       # all good cells within 10 km
        if not cells.any():
            continue
        iy, ix = np.nonzero(cells)
        sat = pd.Series(np.nanmean(dh_tyx[:, iy, ix], axis=1), index=tidx)
        sat = sat.groupby(level=0).mean()
        # yearly satellite change Sep(y-1) -> Sep(y), anomaly = deviation from the station's linear trend
        sep = sat[sat.index.month == 9]
        dsat = sep.diff().dropna()
        dsat.index = dsat.index.year
        m = melt_df[melt_df.station == st].set_index("year").melt_m
        both = pd.concat({"sat": dsat, "melt": m}, axis=1).dropna()
        if len(both) < 6:
            continue
        an = detrend(both)
        r = an.corr().iloc[0, 1]
        rows.append(dict(station=st, site=G.site_of(st), n_years=len(both),
                         n_cells=int(cells.sum()), r_anomaly=r))
        pts.append(an.assign(station=st))
        series[st] = (dsat, m)
    res = pd.DataFrame(rows)
    allp = pd.concat(pts)
    r_pool = allp[["sat", "melt"]].corr().iloc[0, 1]
    # permutation-free reference: share of stations with negative r (more melt -> more lowering)
    note("   satellite = mean of all cells within 10 km with >= 90% of months; "
         "station = June-August melt")
    for r in res.itertuples():
        note(f"   {r.station}: {r.n_years} years, {r.n_cells} cells, r = {r.r_anomaly:+.2f}")
    note(f"   median r = {res.r_anomaly.median():+.2f}; negative at {(res.r_anomaly < 0).sum()} "
         f"of {len(res)} stations; pooled r = {r_pool:+.2f}")
    from scipy.stats import binomtest
    n_neg = int((res.r_anomaly < 0).sum())
    site_r = res.groupby("site").r_anomaly.mean()
    n_neg_site = int((site_r < 0).sum())
    p_site = binomtest(n_neg_site, len(site_r), 0.5).pvalue
    note(f"   negative r is the expected sign (more summer melt -> larger yearly drop): "
         f"{n_neg} of {len(res)} stations; averaged by site, {n_neg_site} of {len(site_r)} sites "
         f"(sign test p = {p_site:.3f})")
    # permutation test that keeps BOTH the shared-year structure and the year-to-year
    # persistence of each series: every station's melt series is shifted circularly by the SAME
    # number of years (a free shuffle would break autocorrelation and give too small a p); all
    # possible shifts are enumerated, so the smallest attainable p is 1 / (number of years)
    years = np.array(sorted(set().union(*[set(m.index) for _, m in series.values()])))
    n_y = len(years)

    def median_r(shift):
        rs_ = []
        for dsat, m in series.values():
            src = {years[(i + shift) % n_y]: years[i] for i in range(n_y)}
            mp = pd.Series(m.reindex([src[y_] for y_ in m.index]).values, index=m.index)
            b_ = pd.concat({"sat": dsat, "melt": mp}, axis=1).dropna()
            if len(b_) >= 6:
                rs_.append(detrend(b_).corr().iloc[0, 1])
        return np.median(rs_)
    obs = median_r(0)
    null = np.array([median_r(k) for k in range(1, n_y)])
    p_perm = (np.sum(null <= obs) + 1) / (len(null) + 1)
    note(f"   circular-shift permutation test (same shift of the melt years for all stations, all "
         f"{n_y - 1} shifts, both series detrended): median r = {obs:+.2f}, p = {p_perm:.3f} "
         f"(smallest possible p = {1 / n_y:.3f})")
    res.to_csv(TAB / "F4_yearly_anomalies.csv", index=False)
    note("   (pooled r mixes stations; the per-station and permutation results are the ones to use)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for st, g in allp.groupby("station"):
        axes[0].scatter(g["melt"], g["sat"], s=14, color=G.COLORS[st])
    b = np.polyfit(allp["melt"], allp["sat"], 1)
    xx = np.linspace(allp["melt"].min(), allp["melt"].max(), 10)
    axes[0].plot(xx, np.polyval(b, xx), color="black", lw=1.5)
    axes[0].axhline(0, color="grey", lw=0.6)
    axes[0].axvline(0, color="grey", lw=0.6)
    axes[0].set(xlabel="Station summer melt, detrended anomaly (m)",
                ylabel="Satellite yearly height change, detrended (m)",
                title=f"All stations pooled: r = {r_pool:+.2f}, slope = {b[0]:+.2f}")
    G.elev_colorbar(fig, axes[0])
    rs = res.sort_values("r_anomaly")
    axes[1].barh(rs.station, rs.r_anomaly,
                 color=["#3b75af" if v < 0 else "#c0392b" for v in rs.r_anomaly])
    axes[1].axvline(0, color="grey")
    axes[1].set(xlabel="Correlation of yearly anomalies", xlim=(-1, 1),
                title="Per station (blue = expected sign)")
    axes[1].tick_params(axis="y", labelsize=8)
    fig.suptitle("F4. Do the satellite's yearly ups and downs follow the melt measured "
                 "at the stations?", y=1.03)
    save(fig, "F4_yearly_anomalies.png")


# ---------------------------------------------------------------------------
# Satellite curves and FPCA shared by F5 and F6
# ---------------------------------------------------------------------------
def satellite_curves(ds):
    dh = ds["dh"].transpose("y", "x", "time").values
    ny, nx, nt = dh.shape
    flat = dh.reshape(-1, nt)
    ok = np.isfinite(flat).all(axis=1)
    tyr = (pd.to_datetime(ds.time.values) - pd.Timestamp("1992-01-01")).days / 365.25 + 1992
    err = ds["dh_err"].transpose("y", "x", "time").values.reshape(-1, nt)[ok]
    return dict(Y=flat[ok], ok=ok, ny=ny, nx=nx, tyr=tyr, err=err)


def distance_to_edge_km(ok, ny, nx, ds):
    """Distance from each valid cell to the nearest cell without data (ice-sheet edge proxy)."""
    from scipy.ndimage import distance_transform_edt
    grid = ok.reshape(ny, nx)
    dx = abs(float(ds.x.values[1] - ds.x.values[0])) / 1000
    return distance_transform_edt(grid).ravel()[ok] * dx


def cluster(scores, Y, k, seed=0):
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(scores)
    lab = km.labels_
    order = np.argsort([Y[lab == c, -1].mean() for c in range(k)])     # most thinning first
    relabel = np.empty(k, int)
    relabel[order] = np.arange(k)
    return relabel[lab], km.inertia_


# ---------------------------------------------------------------------------
# F5  Checking the satellite clusters (k, uncertainty, the thickening cluster)
# ---------------------------------------------------------------------------
def f5_cluster_check(ds, SC):
    note("\nF5  Checking the satellite clusters")
    Y, tyr = SC["Y"], SC["tyr"]
    fd = skfda.FDataGrid(Y, grid_points=tyr)
    fp = FPCA(n_components=3).fit(fd)
    sc = fp.transform(fd)
    note("   FPCA on the curves (mean removed first, scikit-fda default): " +
         ", ".join(f"PC{i + 1} {100 * v:.1f}%" for i, v in enumerate(fp.explained_variance_ratio_)))
    # (a) choice of k: inertia and silhouette on a random subsample
    rng = np.random.default_rng(0)
    sub = rng.choice(len(sc), 6000, replace=False)
    ks, inert, sil = range(2, 9), [], []
    for k in ks:
        lab, ine = cluster(sc, Y, k)
        inert.append(ine)
        sil.append(silhouette_score(sc[sub], lab[sub]))
    k_best = list(ks)[int(np.argmax(sil))]
    note("   silhouette by k: " + ", ".join(f"k={k} {s:.2f}" for k, s in zip(ks, sil)) +
         f"  -> highest at k = {k_best}")
    # (b) the apparent thickening cluster at k = 4: uncertainty, distance to the edge, slope
    dist = distance_to_edge_km(SC["ok"], SC["ny"], SC["nx"], ds)
    slope = ds["slope"].transpose("y", "x").values.ravel()[SC["ok"]]   # explicit axis order
    err_mean = np.nanmean(SC["err"], axis=1)
    lab4, _ = cluster(sc, Y, 4)
    rows = []
    for c in range(4):
        m = lab4 == c
        rows.append(dict(cluster=c + 1, share=m.mean(), end_change_m=Y[m, -1].mean(),
                         median_err_m=np.nanmedian(err_mean[m]),
                         median_dist_edge_km=np.median(dist[m]),
                         median_slope=np.nanmedian(slope[m])))
    cr = pd.DataFrame(rows)
    for r in cr.itertuples():
        note(f"   k=4 cluster {r.cluster}: {r.share:.0%} of cells, {r.end_change_m:+.1f} m, "
             f"median uncertainty {r.median_err_m:.2f} m, median {r.median_dist_edge_km:.0f} km "
             f"from the edge, median slope {r.median_slope:.2f}")
    # (c) does the thickening cluster survive dropping the most uncertain cells?
    thr = np.nanpercentile(err_mean, 90)
    keep = err_mean <= thr
    fp2 = FPCA(n_components=3).fit(skfda.FDataGrid(Y[keep], grid_points=tyr))
    lab_k, _ = cluster(fp2.transform(skfda.FDataGrid(Y[keep], grid_points=tyr)), Y[keep], 4)
    thick_before = (lab4 == 3).mean()
    thick_after = (lab_k == 3).mean()
    end_after = Y[keep][lab_k == 3, -1].mean()
    frac_thick_dropped = 1 - keep[lab4 == 3].mean()
    note("   share of each cluster's cells removed by the uncertainty filter: " + ", ".join(
        f"cluster {c + 1} {1 - keep[lab4 == c].mean():.0%}" for c in range(4)))
    note("   clusters after removing the uncertain cells and re-clustering: " + ", ".join(
        f"{(lab_k == c).mean():.0%} at {Y[keep][lab_k == c, -1].mean():+.1f} m" for c in range(4)))
    note("   note: k-means runs on unscaled FPC scores and PC1 dominates, so the clusters mainly "
         "group cells by their total change; silhouette scores favour k = 2, and k = 4 is kept "
         "for a finer description")
    note(f"   dropping the 10% most uncertain cells (mean dh_err > {thr:.2f} m) removes "
         f"{frac_thick_dropped:.0%} of the apparent thickening cluster's cells; after re-clustering "
         f"the top cluster is {thick_after:.0%} of cells at {end_after:+.1f} m "
         f"(before: {thick_before:.0%})")
    note("   reading: the apparent thickening is LOW CONFIDENCE (it sits in the most uncertain "
         "cells and does not survive the filter); this does not prove it is an artifact, and "
         "real local thickening cannot be ruled out")
    cr.to_csv(TAB / "F5_clusters.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
    axes[0].plot(list(ks), sil, "o-")
    axes[0].axvline(k_best, color="red", ls="--", label=f"highest at k = {k_best}")
    axes[0].set(xlabel="Number of clusters k", ylabel="Silhouette score",
                title="Choosing k (higher = better separated)")
    axes[0].legend(frameon=False)
    cmap = ["#b2182b", "#ef8a62", "#67a9cf", "#2166ac"]
    names = ["strong thinning", "moderate thinning", "stable", "apparent thickening (low conf.)"]
    bins = np.linspace(0, np.nanpercentile(err_mean, 99.5), 50)
    for c in range(4):
        axes[1].hist(err_mean[lab4 == c], bins=bins, density=True, histtype="step", lw=1.8,
                     color=cmap[c], label=names[c])
    axes[1].set(xlabel="Mean uncertainty dh_err over 1992-2026 (m)", ylabel="Density",
                title="Uncertainty by cluster (k = 4)")
    axes[1].legend(frameon=False, fontsize=8)
    dbins = np.linspace(0, 150, 40)
    for c in range(4):
        axes[2].hist(dist[lab4 == c], bins=dbins, density=True, histtype="step", lw=1.8,
                     color=cmap[c], label=names[c])
    axes[2].set(xlabel="Distance to the edge of the data (km)", ylabel="Density",
                title="Where each cluster sits")
    fig.suptitle("F5. Checking the satellite clusters: choice of k, uncertainty, and "
                 "distance from the ice-sheet edge", y=1.03)
    save(fig, "F5_cluster_check.png")


# ---------------------------------------------------------------------------
# F6  Regional elevation change (professor's suggestion), several regions
# ---------------------------------------------------------------------------
def f6_regional(days, ds, SC):
    note(f"\nF6  Regional elevation change: satellite cells within {SITE_RADIUS_KM} km of each "
         f"station site")
    xy = station_xy(days)
    X2, Y2 = np.meshgrid(ds.x.values, ds.y.values)
    xs, ys = X2.ravel()[SC["ok"]], Y2.ravel()[SC["ok"]]
    Y, tyr = SC["Y"], SC["tyr"]
    # regional curve = median over the area's cells (robust to the uncertain edge cells that
    # F5 links to the low-confidence "thickening"); areas whose cells are mostly highly uncertain
    # (median dh_err > 1 m) are flagged as low confidence
    err_mean = np.nanmean(SC["err"], axis=1)
    # smooth each regional mean curve with B-splines + D2 penalty, then take the derivative
    # (rate of elevation change, m per year). The goal is multi-year change, not month-to-month
    # wiggles: 10 cubic B-splines over 34 years give 7 knot spans of about 4.9 years each, so
    # a 'fastest year' is only located to within roughly +/- 2.5 years; lambda is then chosen by
    # GCV within that basis.
    basis = BSplineBasis((tyr[0], tyr[-1]), n_basis=10)

    def make(lam):
        return BasisSmoother(basis, smoothing_parameter=lam,
                             regularization=L2Regularization(LinearDifferentialOperator(2)),
                             return_basis=True)
    tt = np.linspace(tyr[0], tyr[-1], 600)
    rows, regional = [], {}
    inner = (tt >= 1994) & (tt <= 2025)          # plotting range (ends of the record left out)
    core = (tt >= 1996) & (tt <= 2022)           # away from the last spline span at each end
    for site, sts in SITES.items():
        sts = [s for s in sts if s in xy]
        if not sts:
            continue
        cx = np.mean([xy[s][0] for s in sts])
        cy = np.mean([xy[s][1] for s in sts])
        m = np.hypot(xs - cx, ys - cy) / 1000 <= SITE_RADIUS_KM
        if m.sum() < 10:
            continue
        mean_curve = np.median(Y[m], axis=0)
        regional[site] = dict(mask=m, mean=mean_curve, q=np.percentile(Y[m], [25, 75], axis=0),
                              err=float(np.median(err_mean[m])))
    R = np.array([v["mean"] for v in regional.values()])
    fdR = skfda.FDataGrid(R, grid_points=tyr)
    _, lam = gcv_search(fdR, make, np.logspace(-4, 4, 17))
    fdb = make(lam).fit_transform(fdR)
    level = grid_eval(fdb, tt)
    rate = grid_eval(fdb.derivative(order=1), tt)
    for i, site in enumerate(regional):
        rv = rate[i]

        def mean_rate(a, b, rv=rv):
            w = (tt >= a) & (tt < b)
            return rv[w].mean()
        r1, r2_ = mean_rate(1993, 2003), mean_rate(2003, 2013)
        r3 = mean_rate(2013, 2026)
        rows.append(dict(site=site, n_cells=int(regional[site]["mask"].sum()),
                         total_change_m=regional[site]["mean"][-1],
                         rate_1993_2003=r1, rate_2003_2013=r2_, rate_2013_2026=r3,
                         fastest_year=tt[core][int(np.argmin(rv[core]))],
                         fastest_rate=rv[core].min(),
                         end_rate_2022=rv[np.argmin(np.abs(tt - 2022))],
                         median_uncertainty_m=regional[site]["err"],
                         low_confidence=regional[site]["err"] > 1.0))
    res = pd.DataFrame(rows)
    note(f"   regional curves smoothed with 10 cubic B-splines (knot spans of about 4.9 years, so "
         f"timing is only resolved to roughly +/- 2.5 years) + 2nd-derivative penalty, GCV "
         f"lambda = {lam:.3g}; regional curve = median over cells")
    for r in res.itertuples():
        flag = "  ** low confidence (median uncertainty {:.1f} m)".format(r.median_uncertainty_m) \
            if r.low_confidence else ""
        note(f"   {r.site:<9} {r.n_cells:5d} cells: {r.total_change_m:+6.1f} m since 1992; mean rate "
             f"{r.rate_1993_2003:+.2f} / {r.rate_2003_2013:+.2f} / {r.rate_2013_2026:+.2f} m/yr "
             f"(1993-2003 / 2003-13 / 2013-26); fastest within 1996-2022 {r.fastest_rate:+.2f} "
             f"m/yr in {r.fastest_year:.0f}"
             + (" (= end of that window: thinning may still be speeding up)"
                if r.fastest_year > 2021.5 else "")
             + (" (= start of that window: the fastest period may be earlier)"
                if r.fastest_year < 1996.5 else "") + flag)
    res.to_csv(TAB / "F6_regional_change.csv", index=False)

    order = res.sort_values("total_change_m").site.tolist()
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(order)))
    fig = plt.figure(figsize=(22, 5))
    ax1 = fig.add_subplot(1, 4, 1)
    for c, site in zip(cmap, order):
        i = list(regional).index(site)
        lowc = res.set_index("site").low_confidence[site]
        ax1.plot(tt[inner], level[i][inner], color=c, lw=1.8, ls="--" if lowc else "-",
                 label=site + (" (low confidence)" if lowc else ""))
    ax1.axhline(0, color="grey", lw=0.6)
    ax1.set(title="Regional elevation change (median of cells, smoothed)", xlabel="Year",
            ylabel="Elevation change since 1992 (m)")
    ax1.legend(frameon=False, fontsize=8)
    ax2 = fig.add_subplot(1, 4, 2)
    for c, site in zip(cmap, order):
        i = list(regional).index(site)
        lowc = res.set_index("site").low_confidence[site]
        ax2.plot(tt[inner], rate[i][inner], color=c, lw=1.8, ls="--" if lowc else "-", label=site)
    ax2.axhline(0, color="grey", lw=0.6)
    ax2.set(title="Derivative: rate of elevation change (1994-2025)", xlabel="Year",
            ylabel="m per year")
    ax4 = fig.add_subplot(1, 4, 3)
    per = res.set_index("site").loc[order, ["rate_1993_2003", "rate_2003_2013", "rate_2013_2026"]]
    xb = np.arange(len(order))
    for j, (col, lab, c) in enumerate(zip(per.columns, ["1993-2003", "2003-2013", "2013-2026"],
                                          ["#bdbdbd", "#6baed6", "#08519c"])):
        ax4.bar(xb + (j - 1) * 0.27, per[col], width=0.27, color=c, label=lab)
    ax4.axhline(0, color="grey", lw=0.6)
    ax4.set_xticks(xb)
    ax4.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
    ax4.set(ylabel="Mean rate (m per year)", title="Average rate in each decade")
    ax4.legend(frameon=False, fontsize=8)
    ax3 = fig.add_subplot(1, 4, 4)
    img = np.full(SC["ny"] * SC["nx"], np.nan)
    img[SC["ok"]] = 0
    for c_i, site in enumerate(order):
        mm = np.flatnonzero(SC["ok"])[regional[site]["mask"]]
        img[mm] = c_i + 1
    from matplotlib.colors import ListedColormap
    yinc = ds.y.values[1] > ds.y.values[0]
    ax3.imshow(img.reshape(SC["ny"], SC["nx"]),
               cmap=ListedColormap(["#e0e0e0"] + [tuple(c) for c in cmap]),
               origin="lower" if yinc else "upper", interpolation="nearest")
    ax3.set(title=f"Areas: cells within {SITE_RADIUS_KM} km of each station site",
            xticks=[], yticks=[])
    fig.suptitle("F6. Regional elevation change from the satellite: how fast each area is "
                 "losing height, and how that rate changed over time", y=1.03)
    save(fig, "F6_regional_change.png")


# ---------------------------------------------------------------------------
# F7  Melt onset: phase vs amplitude
# ---------------------------------------------------------------------------
def f7_melt_onset(days, P):
    note("\nF7  Melt onset: does an earlier start of melt add information?")
    df, y = P["df"].copy(), P["y"]
    onset = []
    for st, yr in zip(df.station, df.year):
        g = days[(days.station == st) & (days.year == yr)].set_index("doy").t_u
        g = g.reindex(range(91, 244)).interpolate(limit_direction="both")   # Apr 1 - Aug 31
        warm = (g.rolling(10, min_periods=10).mean() > 0) & (g.index >= 131)
        idx = np.flatnonzero(warm.values)
        onset.append(g.index[idx[0]] - 9 if len(idx) else np.nan)
    df["onset_doy"] = onset
    ok = df.onset_doy.notna().values
    note(f"   melt onset = first day of the first 10-day spell averaging above 0 °C "
         f"(spells ending from May 11 on, so the earliest possible onset is May 2 and brief April "
         f"warm spells are ignored; days missing at the start of spring are filled from the "
         f"nearest observation); found for {ok.sum()} of {len(df)} station-summers")
    d = df[ok].reset_index(drop=True)
    yy = y[ok]
    XT, XA = P["XT"][np.flatnonzero(ok)], P["XA"][np.flatnonzero(ok)]
    r_on = np.corrcoef(d.onset_doy, yy)[0, 1]
    # within-station correlation (removes the station effect)
    dw = d.assign(m=yy)
    dw["on_c"] = dw.onset_doy - dw.groupby("station").onset_doy.transform("mean")
    dw["m_c"] = dw.m - dw.groupby("station").m.transform("mean")
    r_within = np.corrcoef(dw.on_c, dw.m_c)[0, 1]
    note(f"   correlation of onset date with melt: all summers r = {r_on:+.2f}; within "
         f"stations (year-to-year) r = {r_within:+.2f}")

    def curves_plus(extra):
        def f(tr, te):
            a, b, _ = fpca_fit(XT[tr], XT[te], 3)
            c, e, _ = fpca_fit(XA[tr], XA[te], 3)
            a, b = np.c_[a, c], np.c_[b, e]
            if extra:
                a = np.c_[a, d.loc[tr, extra].values]
                b = np.c_[b, d.loc[te, extra].values]
            return LinearRegression().fit(a, yy[tr]).predict(b)
        return f
    base = r2(yy, loso(d, curves_plus([])))
    with_on = r2(yy, loso(d, curves_plus(["onset_doy"])))
    note(f"   leave-one-site-out R2, temperature + albedo curves: {base:.3f}; + onset date: {with_on:.3f}")

    # landmark (shift) registration: align each summer's temperature curve on its onset
    t = np.arange(91, 244)
    full = []
    for st, yr in zip(d.station, d.year):
        g = days[(days.station == st) & (days.year == yr)].set_index("doy").t_u
        full.append(g.reindex(t).interpolate(limit_direction="both").values)
    full = np.array(full)
    target = int(np.median(d.onset_doy))
    shifted = np.full_like(full, np.nan)
    for i, o in enumerate(d.onset_doy.astype(int)):
        s = target - o
        src = np.arange(len(t)) - s
        valid = (src >= 0) & (src < len(t))
        shifted[i, valid] = full[i, src[valid]]
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(t - 1, unit="D")
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.3))
    for st in d.station.unique():
        m = (d.station == st).values
        axes[0].scatter(d.onset_doy[m], yy[m], s=12, color=G.COLORS[st])
    axes[0].set(xlabel="Melt onset (day of year)", ylabel="Summer melt (m)",
                title=f"Earlier onset, more melt? r = {r_on:+.2f} (within stations {r_within:+.2f})")
    G.elev_colorbar(fig, axes[0])
    kk = (d.station == "KAN_L").values
    for row in full[kk]:
        axes[1].plot(dates, pd.Series(row).rolling(7, center=True, min_periods=1).mean(),
                     color="grey", lw=0.8)
    axes[1].set(title="KAN_L spring-summer temperature (7-day mean), as observed", ylabel="°C")
    for row in shifted[kk]:
        axes[2].plot(dates, pd.Series(row).rolling(7, center=True, min_periods=1).mean(),
                     color="#3b75af", lw=0.8)
    axes[2].axvline(dates[target - 91], color="red", ls="--", label="common onset")
    axes[2].set(title="Same curves aligned on melt onset (landmark registration)", ylabel="°C")
    axes[2].legend(frameon=False)
    for ax in axes[1:]:
        ax.axhline(0, color="grey", lw=0.6)
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    fig.suptitle("F7. Melt onset (phase) vs the temperature curve (amplitude)", y=1.03)
    save(fig, "F7_melt_onset.png")
    pd.DataFrame(dict(model=["temp + albedo curves", "+ onset date"],
                      LOSiteO_R2=[base, with_on])).to_csv(TAB / "F7_onset.csv", index=False)


# ---------------------------------------------------------------------------
# F8  Functional ANOVA across regions: exact permutation test over sites
# ---------------------------------------------------------------------------
def distinct_labelings(labels):
    """Every distinct rearrangement of a label vector (multiset permutations)."""
    from itertools import combinations
    labels = np.asarray(labels)
    vals, counts = np.unique(labels, return_counts=True)
    out = []

    def rec(free, i, cur):
        if i == len(vals):
            out.append(cur.copy())
            return
        for pos in combinations(free, counts[i]):
            cur[list(pos)] = vals[i]
            rec([f for f in free if f not in pos], i + 1, cur)
    rec(list(range(len(labels))), 0, np.empty(len(labels), dtype=labels.dtype))
    return out


def f8_functional_anova(P):
    note("\nF8  Functional ANOVA: do summer temperature curves differ between regions?")
    df, XT, t = P["df"], P["XT"], P["t"]
    S = grid_eval(XT, t)
    sites = df.site.unique()
    # one curve per SITE (its mean summer): stations at one site share weather, so the site is
    # the independent unit
    C = np.array([S[(df.site == s).values].mean(0) for s in sites])
    elev = np.array([df.loc[df.site == s, "elev_km"].mean() for s in sites])
    reg = np.array([df.loc[df.site == s, "region"].iloc[0] for s in sites])
    # remove the part explained by elevation (pointwise linear fit), since regions also differ
    # in how high their stations are
    Xe = np.c_[np.ones(len(sites)), elev]
    R = C - Xe @ np.linalg.lstsq(Xe, C, rcond=None)[0]

    def fstat(Z, labels):
        groups = [Z[labels == g] for g in np.unique(labels)]
        grand = Z.mean(0)
        k, n = len(groups), len(Z)
        between = sum(len(g) * (g.mean(0) - grand) ** 2 for g in groups) / (k - 1)
        within = sum(((g - g.mean(0)) ** 2).sum(0) for g in groups) / (n - k)
        return between / within
    # with 9 sites every distinct way of assigning the region labels can be listed, so the
    # test is exact (no random shuffles)
    perms = distinct_labelings(reg)
    n_perm = len(perms)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(t - 1, unit="D")
    note(f"   {len(sites)} sites in 4 regions ({', '.join(f'{g} {np.sum(reg == g)}' for g in REGION_COLORS)}"
         f"; South is a single site); F(t) at every day, threshold from the maximum F over "
         f"all {n_perm} distinct assignments of the region labels to sites (exact test)")
    out = {}
    for label, Z in [("as measured", C), ("after removing elevation", R)]:
        F_obs = fstat(Z, reg)
        Fmax = np.array([fstat(Z, pr).max() for pr in perms])
        c95 = np.quantile(Fmax, 0.95)
        p = np.mean(Fmax >= F_obs.max())        # observed labeling is one of the list
        sig = F_obs > c95
        out[label] = (F_obs, c95, p)
        note(f"   {label:<25} max F = {F_obs.max():.1f}, 95% threshold = {c95:.1f}, p = {p:.3f}; "
             f"significant on {sig.sum()} of {len(t)} days")
    for g in REGION_COLORS:
        note(f"   {g}: mean summer temperature {C[reg == g].mean():+.2f} °C, mean station "
             f"elevation {1000 * elev[reg == g].mean():.0f} m")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3))
    for g, col in REGION_COLORS.items():
        axes[0].plot(dates, C[reg == g].T, color=col, lw=0.8, alpha=0.6)
        axes[0].plot(dates, C[reg == g].mean(0), color=col, lw=2.5, label=g)
    axes[0].set(title="Mean summer temperature curve of each site, by region", ylabel="°C")
    axes[0].legend(frameon=False)
    for (label, (F_obs, c95, p)), col in zip(out.items(), ["#3b75af", "#d95f02"]):
        axes[1].plot(dates, F_obs, lw=2, color=col, label=f"F(t) {label} (p = {p:.3f})")
        axes[1].axhline(c95, color=col, ls="--", lw=1)
    axes[1].set(title="Pointwise F statistic (dashed = 95% thresholds)")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonthday=[1, 15]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
        ax.tick_params(axis="x", labelsize=8, rotation=30)
    fig.suptitle("F8. Functional ANOVA across regions, with sites as the units", y=1.03)
    save(fig, "F8_functional_anova.png")


# ---------------------------------------------------------------------------
# F9  Final melt models: curves on top of PDD, number of components chosen by
#     nested cross-validation, and an absorbed-sunlight (net shortwave) curve
# ---------------------------------------------------------------------------
P_GRID = range(1, 7)


def design(spec, df, curves, tr, te, p):
    """Design matrices: p FPC scores per curve (fitted on the training rows) + scalars."""
    A, B = [], []
    for c in spec["curves"]:
        a, b, _ = fpca_fit(curves[c][tr], curves[c][te], p)
        A.append(a)
        B.append(b)
    if spec["scalars"]:
        A.append(df.loc[tr, spec["scalars"]].values)
        B.append(df.loc[te, spec["scalars"]].values)
    return np.hstack(A), np.hstack(B)


def predict_spec(spec, df, curves, y, tr, te, p):
    a, b = design(spec, df, curves, tr, te, p)
    return LinearRegression().fit(a, y[tr]).predict(b)


def loso_nested(spec, df, curves, y):
    """Leave-one-site-out predictions; for curve models, p is chosen inside each training fold by an inner
    leave-one-site-out loop over the training sites only (no peeking at the test site)."""
    out = np.full(len(df), np.nan)
    chosen = {}
    st = df[GROUP].values
    for s in np.unique(st):
        te = st == s
        tr = ~te
        if not spec["curves"]:
            out[te] = predict_spec(spec, df, curves, y, tr, te, 0)
            continue
        idx_tr = np.flatnonzero(tr)
        inner_scores = []
        for p in P_GRID:
            pred = np.full(len(idx_tr), np.nan)
            for s2 in np.unique(st[idx_tr]):
                te2 = st[idx_tr] == s2
                m_tr = np.zeros(len(df), bool)
                m_te = np.zeros(len(df), bool)
                m_tr[idx_tr[~te2]] = True
                m_te[idx_tr[te2]] = True
                pred[te2] = predict_spec(spec, df, curves, y, m_tr, m_te, p)
            inner_scores.append(r2(y[idx_tr], pred))
        p_best = list(P_GRID)[int(np.argmax(inner_scores))]
        chosen[s] = p_best
        out[te] = predict_spec(spec, df, curves, y, tr, te, p_best)
    return out, chosen


def gain_test(y, df, pa, pb, n=2000, seed=9):
    """R2(pa) - R2(pb), with a 95% interval from resampling whole sites."""
    rng = np.random.default_rng(seed)
    st = df[GROUP].values
    groups = {s: np.flatnonzero(st == s) for s in np.unique(st)}
    keys = list(groups)
    d = []
    for _ in range(n):
        idx = np.concatenate([groups[s] for s in rng.choice(keys, len(keys))])
        d.append(r2(y[idx], pa[idx]) - r2(y[idx], pb[idx]))
    d = np.array(d)
    return r2(y, pa) - r2(y, pb), np.percentile(d, 2.5), np.percentile(d, 97.5), (d > 0).mean()


def prepare_shortwave(days, P):
    """Net shortwave (incoming minus reflected, W/m2) summer curves for the rows of P that have
    them, smoothed like the other summer curves."""
    d = days.copy()
    d["sw_net"] = d["dsr_cor"] - d["usr_cor"]
    S, kS = build_curves(d, "sw_net", JJA)
    df = P["df"].reset_index().merge(kS.assign(iS=range(len(kS))), on=["station", "year"])
    lo, hi = JJA
    t = np.arange(lo, hi + 1)
    fd = skfda.FDataGrid(S[df.iS.values], grid_points=t)
    _, lam = gcv_search(fd, lambda l: summer_smoother(lo, hi, 25, l), np.logspace(-2, 6, 17))
    XS = summer_smoother(lo, hi, 25, lam).fit_transform(fd)
    rows = df["index"].values                       # positions in P's table
    sw_mean = S[df.iS.values].mean(axis=1)
    return rows, XS, lam, sw_mean


def f9_final_models(days, P):
    note("\nF9  Final melt models: curves on top of PDD, components chosen by nested CV, "
         "and an absorbed-sunlight curve")
    df, y = P["df"].copy(), P["y"]
    curves = {"temp": P["XT"], "albedo": P["XA"]}
    cov = ["elev_km", "lat"]
    months = ["t_jun", "t_jul", "t_aug"]
    specs = {
        "PDD": dict(curves=[], scalars=["pdd"]),
        "Albedo only": dict(curves=[], scalars=["albedo_mean"]),
        "PDD + Jun/Jul/Aug mean temps": dict(curves=[], scalars=["pdd"] + months),
        "PDD + albedo": dict(curves=[], scalars=["pdd", "albedo_mean"]),
        "PDD + albedo + elev + lat": dict(curves=[], scalars=["pdd", "albedo_mean"] + cov),
        "PDD + temp curve": dict(curves=["temp"], scalars=["pdd"]),
        "PDD + temp + albedo curves": dict(curves=["temp", "albedo"], scalars=["pdd"]),
        "PDD + temp + albedo curves + elev + lat": dict(curves=["temp", "albedo"],
                                                        scalars=["pdd"] + cov),
        "Temp + albedo curves + elev + lat": dict(curves=["temp", "albedo"], scalars=cov),
    }
    note(f"   (a)+(b) {len(df)} station-summers, {df.station.nunique()} stations; p (components "
         f"per curve) chosen from {min(P_GRID)}-{max(P_GRID)} by an inner leave-one-site-out "
         f"loop inside each training fold")
    preds, chosen = {}, {}
    for name, spec in specs.items():
        preds[name], chosen[name] = loso_nested(spec, df, curves, y)
        pc = pd.Series(chosen[name]).value_counts().sort_index()
        ptxt = ("  p chosen: " + ", ".join(f"p={k} in {v} folds" for k, v in pc.items())
                if len(pc) else "")
        note(f"   {name:<42} R2 = {r2(y, preds[name]):.3f}   within-station R2 = "
             f"{within_r2(df, y, preds[name]):+.3f}   RMSE = {rmse(y, preds[name]):.2f} m{ptxt}")
    note("   (within-station R2 scores only the year-to-year variation at each station)")
    rows_main = []
    for a, b in [("PDD + temp curve", "PDD"),
                 ("PDD + temp curve", "PDD + Jun/Jul/Aug mean temps"),
                 ("PDD + Jun/Jul/Aug mean temps", "PDD"),
                 ("PDD + albedo", "PDD"),
                 ("PDD + temp + albedo curves", "PDD + albedo"),
                 ("PDD + temp + albedo curves + elev + lat", "PDD + albedo + elev + lat")]:
        g, lo_, hi_, frac = gain_test(y, df, preds[a], preds[b])
        rows_main.append(dict(model=a, baseline=b, gain=g, lo=lo_, hi=hi_, frac_pos=frac))
        note(f"   gain of '{a}' over '{b}': {g:+.3f} [{lo_:+.3f}, {hi_:+.3f}], "
             f"positive in {frac:.0%} of site resamples")
    note("   reading: with only 9 sites and about a dozen models compared, a gain whose interval "
         "barely clears zero is suggestive, not established; compare against the monthly-means "
         "baseline to see whether the full curve adds more than three numbers do")

    # (c) absorbed sunlight
    rows_sw, XS, lamS, sw_mean = prepare_shortwave(days, P)
    sub = df.iloc[rows_sw].reset_index(drop=True)
    sub["sw_mean"] = sw_mean
    ys = y[rows_sw]
    curves_s = {"temp": P["XT"][rows_sw], "albedo": P["XA"][rows_sw], "sw": XS}
    lost = sorted(set(df.station) - set(sub.station))
    note(f"   (c) net shortwave (incoming - reflected) curves: {len(sub)} of {len(df)} "
         f"station-summers and {sub.station.nunique()} of {df.station.nunique()} stations have "
         f">= {G.MIN_COVER:.0%} of summer days" + (f" (lost: {', '.join(lost)})" if lost else "")
         + f"; smoothing lambda (GCV) = {lamS:.3g}")
    specs_s = {
        "PDD + albedo + elev + lat": specs["PDD + albedo + elev + lat"],
        "PDD + albedo + elev + lat + mean sunlight": dict(curves=[],
                                                          scalars=["pdd", "albedo_mean", "sw_mean"] + cov),
        "PDD + temp + albedo curves + elev + lat": specs["PDD + temp + albedo curves + elev + lat"],
        "PDD + temp + albedo + sunlight curves + elev + lat": dict(
            curves=["temp", "albedo", "sw"], scalars=["pdd"] + cov),
    }
    preds_s = {}
    for name, spec in specs_s.items():
        preds_s[name], ch = loso_nested(spec, sub, curves_s, ys)
        note(f"   [same {len(sub)} summers] {name:<52} R2 = {r2(ys, preds_s[name]):.3f}   "
             f"RMSE = {rmse(ys, preds_s[name]):.2f} m")
    rows_s = []
    for a, b in [("PDD + temp + albedo + sunlight curves + elev + lat",
                  "PDD + temp + albedo curves + elev + lat"),
                 ("PDD + temp + albedo + sunlight curves + elev + lat",
                  "PDD + albedo + elev + lat + mean sunlight")]:
        g, lo_, hi_, frac = gain_test(ys, sub, preds_s[a], preds_s[b])
        rows_s.append(dict(model=a, baseline=b, gain=g, lo=lo_, hi=hi_, frac_pos=frac))
        note(f"   gain of '{a}' over '{b}': {g:+.3f} [{lo_:+.3f}, {hi_:+.3f}], "
             f"positive in {frac:.0%} of site resamples")

    out = [dict(sample="all", model=k, LOSiteO_R2=r2(y, v), LOSiteO_RMSE_m=rmse(y, v),
                within_station_R2=within_r2(df, y, v)) for k, v in preds.items()]
    out += [dict(sample="with sunlight data", model=k, LOSiteO_R2=r2(ys, v), LOSiteO_RMSE_m=rmse(ys, v))
            for k, v in preds_s.items()]
    pd.DataFrame(out).to_csv(TAB / "F9_final_models.csv", index=False)
    pd.DataFrame(rows_main + rows_s).to_csv(TAB / "F9_gains.csv", index=False)

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(23, 5.2),
                             gridspec_kw={"width_ratios": [1.2, 1.4, 1.2], "wspace": 0.75})
    names = list(preds)
    vals = [r2(y, preds[k]) for k in names]
    cols = ["#999999" if not specs[k]["curves"] else "#3b75af" for k in names]
    axes[0].barh(names[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        axes[0].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    axes[0].set(xlim=(0, 1), xlabel="Leave-one-site-out R²",
                title=f"All {len(df)} summers (grey = no curves)")
    axes[0].tick_params(axis="y", labelsize=8)
    gr = pd.DataFrame(rows_main)
    lab = ["temp curve\nvs PDD", "temp curve vs\nPDD + monthly\nmeans", "monthly means\nvs PDD",
           "mean albedo\nvs PDD", "+ albedo curves\nvs PDD + albedo", "+ elev + lat\n(both sides)"]
    axes[1].errorbar(range(len(gr)), gr.gain, yerr=[gr.gain - gr.lo, gr.hi - gr.gain],
                     fmt="o", capsize=5, color="#3b75af")
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set_xticks(range(len(gr)))
    axes[1].set_xticklabels(lab, fontsize=8)
    for i, r in gr.iterrows():
        axes[1].text(i + 0.08, r.gain, f"{r.frac_pos:.0%} > 0", fontsize=8, va="center")
    axes[1].set(ylabel="R² gain over the baseline",
                title="What each addition gains\n(95% interval, sites resampled)")
    sn = list(preds_s)
    sv = [r2(ys, preds_s[k]) for k in sn]
    scol = ["#999999", "#999999", "#3b75af", "#1f4e79"]
    slab = [k.replace("PDD + ", "").replace(" + elev + lat", "\n+ elev + lat") for k in sn]
    axes[2].barh(slab[::-1], sv[::-1], color=scol[::-1])
    for i, v in enumerate(sv[::-1]):
        axes[2].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    axes[2].set(xlim=(0, 1), xlabel="Leave-one-site-out R²",
                title=f"Adding absorbed sunlight ({len(sub)} summers with data;\nall models include PDD)")
    axes[2].tick_params(axis="y", labelsize=8)
    fig.suptitle("F9. Final melt models: curves added to PDD, components chosen by nested "
                 "cross-validation, and an absorbed-sunlight curve", y=1.04)
    save(fig, "F9_final_models.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these steps, e.g. --only F1 F2")
    a = ap.parse_args()
    data_dir = Path(a.data)
    run = set(a.only) if a.only else {f"F{i}" for i in range(1, 10)}
    note(f"Final FDA analysis (scikit-fda {skfda.__version__}); data from {data_dir}")
    if run & {"F4", "F5", "F6"}:
        try:
            import netCDF4  # noqa: F401
        except ImportError:
            raise SystemExit("netCDF4 is not installed: python -m pip install netCDF4") from None
    days = G.load_station_years(data_dir)
    if "F1" in run:
        f1_basis_check(days)
    P = None
    if run & {"F2", "F3", "F4", "F7", "F8", "F9"}:
        P = prepare_summer(days)
    if "F2" in run:
        f2_covariates(days, P)
    if "F3" in run:
        f3_beta(P)
    if "F7" in run:
        f7_melt_onset(days, P)
    if "F8" in run:
        f8_functional_anova(P)
    if "F9" in run:
        f9_final_models(days, P)
    if run & {"F4", "F5", "F6"}:
        import xarray as xr
        ds = xr.open_dataset(data_dir / "c3s_greenland_sec.nc")
        if "F4" in run:
            f4_yearly_anomalies(days, ds, P["df"])
        if run & {"F5", "F6"}:
            SC = satellite_curves(ds)
            if "F5" in run:
                f5_cluster_check(ds, SC)
            if "F6" in run:
                f6_regional(days, ds, SC)
    out = TAB / ("final_results.txt" if not a.only else f"final_results_{'_'.join(sorted(run))}.txt")
    out.write_text("\n".join(LOG))
    print(f"\nDone. Results in tables/{out.name}")


if __name__ == "__main__":
    main()
