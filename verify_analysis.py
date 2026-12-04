"""
Verification tests for the Greenland melt analysis (fda_greenland.py / fda_final.py).

  V1  Data sanity: sample sizes, melt range, how much the sensor-reset filter removes
  V2  Negative control (leakage test): shuffle the melt values so they have no relation to
      the curves, then rerun the leave-one-site-out models. An honest pipeline
      gives R2 at or below zero. Also shows how optimistic it is to choose a penalty on the
      same LOSO folds that are reported (the problem fixed with nested selection).
  V3  Known-answer test: build synthetic melt responses from the REAL temperature curves,
      many times over, and check the estimators recover them (and how often their intervals
      contain the truth). Three cases:
        A  beta constant over the summer   (every day matters equally)
        B  beta only in June               (only early summer matters)
        C  melt from PDD                   (only temperatures above 0 °C count: not linear)
      This checks whether the June/July/August pattern in F3 could be an artifact.

Run:    python verify_analysis.py                  (about an hour)
Output: tables/verification_results.txt and figs_final/V3_known_answer.png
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
from skfda.representation.basis import BSplineBasis
from skfda.misc.regularization import L2Regularization
from skfda.misc.operators import LinearDifferentialOperator
from skfda.preprocessing.dim_reduction import FPCA
from skfda.ml.regression import LinearRegression as FLinearRegression
from sklearn.linear_model import LinearRegression

import fda_greenland as G
import fda_final as F
from fda_greenland import r2, grid_eval, JJA

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
LOG = []


def note(s=""):
    print(s)
    LOG.append(s)


def v1_sanity(days, P):
    note("\nV1  Data sanity")
    df, y = P["df"], P["y"]
    note(f"   {len(df)} station-summers from {df.station.nunique()} stations; "
         f"summers per station {df.station.value_counts().min()}-{df.station.value_counts().max()}")
    note(f"   summer melt: min {y.min():.2f} m, median {np.median(y):.2f} m, max {y.max():.2f} m; "
         f"negative (net surface rise) in {(y < 0).sum()} summers")
    # the same series the pipeline uses: each station's full record, short plausible gaps bridged
    n_jump = n_dz = 0
    gaps = dict(bridged=0, too_fast=0, too_long=0)
    melt_nobridge = {}
    for st, gs in days.groupby("station"):
        z = gs["z_surf_combined"]
        dzb = G.fill_short_gaps(z, G.MAX_GAP_DAYS, G.MAX_BRIDGE_RATE).diff()
        summer = ((gs.doy > JJA[0]) & (gs.doy <= JJA[1])).values
        n_jump += int((dzb[summer].abs() > G.MAX_JUMP).sum())
        n_dz += int(dzb[summer].notna().sum())
        # classify every interior gap of the record
        v = z.to_numpy(dtype=float)
        isna = np.isnan(v)
        i = 0
        while i < len(v):
            if not isna[i]:
                i += 1
                continue
            k = i
            while k < len(v) and isna[k]:
                k += 1
            if 0 < i and k < len(v):
                run = k - i
                if run > G.MAX_GAP_DAYS:
                    gaps["too_long"] += 1
                elif abs(v[k] - v[i - 1]) / (run + 1) > G.MAX_BRIDGE_RATE:
                    gaps["too_fast"] += 1
                else:
                    gaps["bridged"] += 1
            i = k
        # melt with NO bridging, for comparison
        dz0 = G.height_change(z, max_gap=0)
        for yr, g in gs.groupby("year"):
            sel = ((g.doy > JJA[0]) & (g.doy <= JJA[1])).values
            melt_nobridge[(st, yr)] = -dz0[g.index][sel].sum()
    note(f"   surface-height gaps in the station records: {gaps['bridged']} bridged (<= "
         f"{G.MAX_GAP_DAYS} days), {gaps['too_fast']} left open because the bridge would imply "
         f"> {G.MAX_BRIDGE_RATE} m/day (likely reset), {gaps['too_long']} left open as too long")
    note(f"   summer jumps > {G.MAX_JUMP} m/day removed as sensor resets (on the bridged series "
         f"the pipeline uses): {n_jump} of {n_dz} daily changes ({100 * n_jump / n_dz:.2f}%)")
    diff = y - np.array([melt_nobridge[(s, yr)] for s, yr in zip(df.station, df.year)])
    ch = np.abs(diff) > 0.005
    note(f"   effect of bridging on summer melt: changed in {ch.sum()} of {len(df)} summers; "
         f"> 0.1 m in {(np.abs(diff) > 0.1).sum()}; largest change {np.abs(diff).max():.2f} m "
         f"(melt without bridging would miss the lowering inside the gaps)")
    for c in ["pdd", "albedo_mean", "elev_km", "lat"]:
        note(f"   {c:<12} missing: {df[c].isna().sum()}  range {df[c].min():.2f} to {df[c].max():.2f}")
    note(f"   correlation of melt with PDD r = {np.corrcoef(df.pdd, y)[0, 1]:+.2f} "
         f"(expected positive), with mean albedo r = {np.corrcoef(df.albedo_mean, y)[0, 1]:+.2f} "
         "(expected negative)")


def v2_negative_control(P, n_shuffle=20, n_shuffle_pen=5):
    note("\nV2  Negative control: melt values shuffled at random (no real relationship left)")
    df = P["df"]
    rng = np.random.default_rng(42)
    specs = {"PDD": dict(curves=[], scalars=["pdd"]),
             "temp + albedo curves (p = 3)": dict(curves=["temp", "albedo"], scalars=[]),
             "temp + albedo curves + elev + lat": dict(curves=["temp", "albedo"],
                                                       scalars=["elev_km", "lat"])}
    curves = {"temp": P["XT"], "albedo": P["XA"]}
    res = {k: [] for k in specs}
    for _ in range(n_shuffle):
        ys = rng.permutation(P["y"])
        for k, spec in specs.items():
            pred = F.loso(df, lambda tr, te, spec=spec, ys=ys:
                          F.predict_spec(spec, df, curves, ys, tr, te, 3))
            res[k].append(r2(ys, pred))
    for k, v in res.items():
        v = np.array(v)
        note(f"   {k:<36} LOSO R2 over {n_shuffle} shuffles: mean {v.mean():+.3f}, "
             f"max {v.max():+.3f}  (real data: see final_results.txt)")
    # how optimistic is choosing the beta penalty on the reported folds?
    lo, hi = JJA
    lams = np.logspace(2, 12, 6)

    def flr(lam):
        return FLinearRegression(coef_basis=[BSplineBasis((lo, hi), n_basis=12)],
                                 regularization=L2Regularization(LinearDifferentialOperator(2),
                                                                 regularization_parameter=lam))
    outer_best = []
    for _ in range(n_shuffle_pen):
        ys = rng.permutation(P["y"])
        sc = [r2(ys, F.loso(df, lambda tr, te, lam=lam, ys=ys:
                            flr(lam).fit(P["XT"][tr], ys[tr]).predict(P["XT"][te])))
              for lam in lams]
        outer_best.append(max(sc))
    note(f"   penalized β, penalty picked on the SAME folds that are reported: mean R2 "
         f"{np.mean(outer_best):+.3f} on shuffled data (bias of picking the best of "
         f"{len(lams)} values)")
    note("   -> the main pipeline now picks the penalty inside each training fold (nested), "
         "which removes this bias")


def v3_known_answer(P, n_sim=20, n_boot=50):
    note(f"\nV3  Known-answer test: synthetic melt from the real temperature curves "
         f"({n_sim} simulated datasets per case, sites resampled {n_boot} times each)")
    df, XT, t = P["df"], P["XT"], P["t"]
    X = grid_eval(XT, t)                                       # smoothed temperatures (n, 92)
    Xc = X - X.mean(0)
    raw = np.array([pd.Series(r).interpolate(limit_direction="both").values for r in P["rawT"]])
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(t - 1, unit="D")
    month = dates.month.values
    rng = np.random.default_rng(7)
    sites = df.site.values
    site_u = np.unique(sites)
    lo, hi = JJA
    # three "truths": linear constant, linear June-only, and a PDD-type threshold response
    # (melt from daily temperatures above 0 °C only, which is not linear in temperature)
    pdd_true = np.clip(raw, 0, None).sum(axis=1)
    cases = {"A: β constant over the summer": ("linear", np.full(len(t), 0.01)),
             "B: β only in June": ("linear", np.where(month == 6, 0.02, 0.0)),
             "C: melt from PDD (threshold, nonlinear)": ("pdd", None)}

    def pen_model(lam):
        return FLinearRegression(coef_basis=[BSplineBasis((lo, hi), n_basis=12)],
                                 regularization=L2Regularization(LinearDifferentialOperator(2),
                                                                 regularization_parameter=lam))

    def fpca_beta(idx, y):
        fp = FPCA(n_components=3).fit(XT[idx])
        g = LinearRegression().fit(fp.transform(XT[idx]), y[idx]).coef_
        return grid_eval(fp.components_, t).T @ g

    def month_eff(beta):
        return np.array([beta[month == m].sum() for m in (6, 7, 8)])

    rows, curves = [], {}
    for name, (kind, beta) in cases.items():
        signal = Xc @ beta if kind == "linear" else 0.01 * (pdd_true - pdd_true.mean())
        noise_sd = signal.std() * np.sqrt(0.35 / 0.65)          # true R2 about 0.65
        truth = month_eff(beta) if kind == "linear" else np.full(3, np.nan)
        # penalty chosen once per case (leave-one-site-out on the first dataset)
        y0 = 2 + signal + rng.normal(0, noise_sd, len(signal))
        lams = np.logspace(2, 10, 5)
        sc = [r2(y0, F.loso(df, lambda tr, te, lam=lam, y0=y0: pen_model(lam).fit(
            XT[tr], y0[tr]).predict(XT[te]))) for lam in lams]
        lam = lams[int(np.argmax(sc))]
        for est_name in ["FPCA (3 comps)", "penalized, 12 B-splines"]:
            effs, covers, jul_nz, junjul_nz, betas = [], [], [], [], []
            for _ in range(n_sim):
                y = 2 + signal + rng.normal(0, noise_sd, len(signal))

                def fit(idx, y=y, est_name=est_name, lam=lam):
                    if est_name.startswith("FPCA"):
                        return fpca_beta(idx, y)
                    return grid_eval(pen_model(lam).fit(XT[idx], y[idx]).coef_[0], t)[0]
                est = fit(np.arange(len(y)))
                boot = np.array([month_eff(fit(np.concatenate(
                    [np.flatnonzero(sites == s_) for s_ in rng.choice(site_u, len(site_u))])))
                    for _ in range(n_boot)])
                lo_, hi_ = np.percentile(boot, [2.5, 97.5], axis=0)
                d = boot[:, 0] - boot[:, 1]
                e = month_eff(est)
                effs.append(e)
                betas.append(est)
                covers.append((lo_ <= truth) & (truth <= hi_))
                jul_nz.append(lo_[1] > 0 or hi_[1] < 0)
                dlo, dhi = np.percentile(d, [2.5, 97.5])
                junjul_nz.append(dlo > 0 or dhi < 0)
            effs = np.array(effs)
            curves[(name, est_name)] = np.mean(betas, axis=0)
            cov = np.mean(covers, axis=0)
            rows.append(dict(case=name, estimator=est_name,
                             true_jun=truth[0], true_jul=truth[1], true_aug=truth[2],
                             mean_jun=effs[:, 0].mean(), mean_jul=effs[:, 1].mean(),
                             mean_aug=effs[:, 2].mean(),
                             coverage_jun=cov[0], coverage_jul=cov[1], coverage_aug=cov[2],
                             share_july_nonzero=np.mean(jul_nz),
                             share_june_minus_july_nonzero=np.mean(junjul_nz)))
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "tables" / "V3_known_answer.csv", index=False)
    for r in res.itertuples():
        note(f"   {r.case} | {r.estimator}:")
        if np.isfinite(r.true_jun):
            note(f"      true effects Jun/Jul/Aug {r.true_jun:.2f} / {r.true_jul:.2f} / {r.true_aug:.2f}; "
                 f"mean estimates {r.mean_jun:.2f} / {r.mean_jul:.2f} / {r.mean_aug:.2f}")
            note(f"      95% intervals contain the truth in {r.coverage_jun:.0%} / {r.coverage_jul:.0%} / "
                 f"{r.coverage_aug:.0%} of datasets (should be about 95%)")
        else:
            note(f"      (no true β: melt is a threshold function of temperature) mean estimates "
                 f"Jun/Jul/Aug {r.mean_jun:.2f} / {r.mean_jul:.2f} / {r.mean_aug:.2f}")
        note(f"      July interval excludes zero in {r.share_july_nonzero:.0%}; June-minus-July "
             f"interval excludes zero in {r.share_june_minus_july_nonzero:.0%} of datasets")
    note(f"   limits of this check: each interval here uses {n_boot} site resamples (F3 uses 300), "
         f"and with {n_sim} datasets a coverage estimate has a standard error of about "
         f"{100 * np.sqrt(0.95 * 0.05 / n_sim):.0f} points, so 90% cannot be told apart from "
         f"95%; only large shortfalls (e.g. below 75%) are clear evidence of undercoverage")

    fig, axes = plt.subplots(1, 3, figsize=(19, 4.3))
    for ax, (name, (kind, beta)) in zip(axes, cases.items()):
        for est_name, col in [("FPCA (3 comps)", "#d95f02"), ("penalized, 12 B-splines", "#3b75af")]:
            ax.plot(dates, curves[(name, est_name)], lw=1.8, color=col,
                    label=f"{est_name} (mean of {n_sim})")
        if kind == "linear":
            ax.plot(dates, beta, color="black", lw=2, ls="--", label="true β(t)")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set(title=name, ylabel="β(t)")
        ax.legend(frameon=False, fontsize=8)
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonthday=[1, 15]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
        ax.tick_params(axis="x", labelsize=8, rotation=30)
    fig.suptitle("V3. Known-answer test: average estimated β(t) over simulated datasets built "
                 "from the real temperature curves", y=1.03)
    fig.savefig(HERE / "figs_final" / "V3_known_answer.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    a = ap.parse_args()
    days = G.load_station_years(Path(a.data))
    P = F.prepare_summer(days)
    note(f"Verification tests (scikit-fda {skfda.__version__}); data from {a.data}")
    v1_sanity(days, P)
    v2_negative_control(P)
    v3_known_answer(P)
    (HERE / "tables" / "verification_results.txt").write_text("\n".join(LOG))
    print("\nDone. Results in tables/verification_results.txt")


if __name__ == "__main__":
    main()
