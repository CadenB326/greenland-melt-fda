"""
DSCI 450 - Stage 3: machine learning on top of the functional data pipeline.

Question: do nonlinear machine-learning models, fed with FDA features, predict summer melt
better than the linear models of fda_final.py, and does the FDA step (smoothing + FPCA) help
compared with giving the model the raw daily values?

  M1  Model comparison, all under leave-one-SITE-out cross-validation (9 sites):
        feature sets  scalars        PDD, mean albedo, elevation, latitude
                      FPC            3 temperature + 3 albedo FPC scores (FPCA fitted on the
                                     training sites only, inside every fold)
                      FPC + scalars  both
                      raw daily      92 daily temperatures + 92 daily albedos + elev + lat
                                     (no FDA: the "ML without FDA" comparison)
        models        linear regression, random forest, gradient boosting (settings chosen
                      by an inner leave-one-site-out loop), functional k-nearest neighbours
                      (scikit-fda; distance between whole temperature curves)
  M2  Which features the tree models use: permutation importance on the held-out site
      of every fold
  M3  Shape of the learned response: partial dependence of melt on PDD, mean albedo and
      the first temperature FPC
  M4  Negative control: the same models on shuffled melt (should give R2 <= 0)

All settings below are fixed before looking at the results. Hyperparameters of the
random forest are standard defaults for small tabular data; gradient boosting and k-NN are
tuned inside each training fold, never on the held-out site.

Run:    python ml_models.py --data data            (about 15-30 minutes)
Output: figs_final/ML*.png, tables/ml_results.txt, tables/ML_*.csv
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
from skfda.ml.regression import KNeighborsRegressor as FKNN
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

import fda_greenland as G
import fda_final as F
from fda_greenland import r2, grid_eval

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
FIG, TAB = HERE / "figs_final", HERE / "tables"
LOG = []
SEED = 0
P_FPC = 3                                     # FPC scores per curve (as in F2)
SCALARS = ["pdd", "albedo_mean", "elev_km", "lat"]
GBM_GRID = [dict(max_depth=d, n_estimators=n) for d in (2, 3) for n in (150, 400)]
KNN_GRID = [3, 5, 10, 20]


def note(s=""):
    print(s)
    LOG.append(s)


# ---------------------------------------------------------------------------
# Models and feature sets
# ---------------------------------------------------------------------------
def rf():
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.5,
                                 random_state=SEED, n_jobs=-1)


def gbm(cfg):
    return GradientBoostingRegressor(learning_rate=0.05, subsample=0.8, min_samples_leaf=5,
                                     random_state=SEED, **cfg)


def make_features(P, raw):
    """Returns build(name, tr, te) -> (A_train, A_test, column names)."""
    df, XT, XA = P["df"], P["XT"], P["XA"]

    def build(name, tr, te):
        A, B, cols = [], [], []
        if name in ("FPC", "FPC + scalars"):
            for lab, X in (("temp", XT), ("albedo", XA)):
                a, b, _ = F.fpca_fit(X[tr], X[te], P_FPC)
                A.append(a)
                B.append(b)
                cols += [f"{lab} FPC{k + 1}" for k in range(P_FPC)]
        if name in ("scalars", "FPC + scalars"):
            A.append(df.loc[tr, SCALARS].values)
            B.append(df.loc[te, SCALARS].values)
            cols += SCALARS
        if name == "raw daily":
            A.append(raw[tr])
            B.append(raw[te])
            n = raw.shape[1] // 2
            cols += [f"T day {i}" for i in range(n)] + [f"albedo day {i}" for i in range(n)]
            A.append(df.loc[tr, ["elev_km", "lat"]].values)
            B.append(df.loc[te, ["elev_km", "lat"]].values)
            cols += ["elev_km", "lat"]
        return np.hstack(A), np.hstack(B), cols
    return build


def inner_choice(df, y, tr, fit_predict, grid):
    """Pick a setting by leave-one-site-out over the TRAINING sites only."""
    sites = df.site.values
    idx = np.flatnonzero(tr)
    scores = []
    for g in grid:
        pred = np.full(len(idx), np.nan)
        for s in np.unique(sites[idx]):
            m = sites[idx] == s
            tr2 = np.zeros(len(df), bool)
            te2 = np.zeros(len(df), bool)
            tr2[idx[~m]] = True
            te2[idx[m]] = True
            pred[m] = fit_predict(g, tr2, te2)
        scores.append(r2(y[idx], pred))
    return grid[int(np.argmax(scores))]


def run_model(model, fset, P, y, build, curves_fd=None, keep_imp=False):
    """Leave-one-site-out predictions (and optionally held-out permutation importance)."""
    df = P["df"]
    rng = np.random.default_rng(SEED)
    imp, cols_out, chosen = [], None, []

    def fit_predict(cfg, tr, te, want_model=False):
        if model == "k-NN (functional)":
            m = FKNN(n_neighbors=cfg, weights="distance").fit(curves_fd[tr], y[tr])
            return m.predict(curves_fd[te])
        A, B, cols = build(fset, tr, te)
        if model == "linear":
            m = LinearRegression()
        elif model == "random forest":
            m = rf()
        else:
            m = gbm(cfg)
        m.fit(A, y[tr])
        return (m, A, B, cols) if want_model else m.predict(B)

    def fold(tr, te):
        nonlocal cols_out
        cfg = None
        if model == "gradient boosting":
            cfg = inner_choice(df, y, tr, fit_predict, GBM_GRID)
        elif model == "k-NN (functional)":
            cfg = inner_choice(df, y, tr, fit_predict, KNN_GRID)
            chosen.append(cfg)
            return fit_predict(cfg, tr, te)
        chosen.append(cfg)
        m, A, B, cols = fit_predict(cfg, tr, te, want_model=True)
        pred = m.predict(B)
        if keep_imp:
            cols_out = cols
            base = ((y[te] - pred) ** 2).sum()
            row = []
            for j in range(B.shape[1]):
                Bp = B.copy()
                Bp[:, j] = rng.permutation(Bp[:, j])
                row.append(((y[te] - m.predict(Bp)) ** 2).sum() - base)
            imp.append(np.array(row))
        return pred
    pred = F.loso(df, fold)
    return pred, chosen, (np.sum(imp, axis=0) / ((y - y.mean()) ** 2).sum() if keep_imp else None), cols_out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    a = ap.parse_args()
    days = G.load_station_years(Path(a.data))
    P = F.prepare_summer(days)
    df, y, t = P["df"], P["y"], P["t"]
    lo, hi = G.JJA
    # raw daily values (gaps filled from the whole year, the same series the curves smooth)
    rawT = np.array([pd.Series(r).interpolate(limit_direction="both").values for r in P["rawT"]])
    rawA = np.array([pd.Series(r).interpolate(limit_direction="both").values for r in P["rawA"]])
    raw = np.c_[rawT, rawA]
    build = make_features(P, raw)
    temp_fd = skfda.FDataGrid(grid_eval(P["XT"], t), grid_points=t)
    note(f"Stage 3 machine learning (scikit-fda {skfda.__version__}); data from {a.data}")
    note(f"   {len(df)} station-summers, {df.station.nunique()} stations, {df.site.nunique()} "
         f"sites; every score is leave-one-SITE-out")

    # ---------------- M1 model comparison
    note("\nM1  Model comparison (leave-one-site-out)")
    runs = [("linear", "scalars"), ("linear", "FPC + scalars"),
            ("random forest", "scalars"), ("random forest", "FPC"),
            ("random forest", "FPC + scalars"), ("random forest", "raw daily"),
            ("gradient boosting", "scalars"), ("gradient boosting", "FPC + scalars"),
            ("gradient boosting", "raw daily"), ("k-NN (functional)", "temperature curve")]
    preds, imps, rows = {}, {}, []
    for model, fset in runs:
        keep = model in ("random forest", "gradient boosting") and fset == "FPC + scalars"
        p, chosen, imp, cols = run_model(model, fset, P, y, build, temp_fd, keep)
        key = f"{model} | {fset}"
        preds[key] = p
        if keep:
            imps[key] = (imp, cols)
        ch = ""
        if model == "gradient boosting":
            cnt = pd.Series([f"depth {c['max_depth']}, {c['n_estimators']} trees"
                             for c in chosen]).value_counts()
            ch = "  settings chosen: " + ", ".join(f"{k} x{v}" for k, v in cnt.items())
        elif model.startswith("k-NN"):
            ch = "  k chosen: " + ", ".join(f"k={k} x{v}" for k, v in
                                           pd.Series(chosen).value_counts().sort_index().items())
        rows.append(dict(model=model, features=fset, R2=r2(y, p), RMSE_m=F.rmse(y, p),
                         within_station_R2=F.within_r2(df, y, p)))
        note(f"   {model:<19} {fset:<18} R2 = {r2(y, p):.3f}   within-station R2 = "
             f"{F.within_r2(df, y, p):+.3f}   RMSE = {F.rmse(y, p):.2f} m{ch}")
    res = pd.DataFrame(rows)
    res.to_csv(TAB / "ML_model_comparison.csv", index=False)

    note("   gains (95% interval from resampling whole sites; share of resamples > 0):")
    gains = []
    for a_, b_, why in [
            ("gradient boosting | FPC + scalars", "linear | scalars", "best-practice ML vs linear scalar model"),
            ("random forest | FPC + scalars", "linear | scalars", "random forest vs linear scalar model"),
            ("random forest | FPC + scalars", "random forest | scalars", "do the curves help a nonlinear model?"),
            ("gradient boosting | FPC + scalars", "gradient boosting | scalars", "same, gradient boosting"),
            ("random forest | FPC + scalars", "random forest | raw daily", "FDA features vs raw daily values (RF)"),
            ("gradient boosting | FPC + scalars", "gradient boosting | raw daily", "FDA features vs raw daily values (GBM)"),
            ("random forest | scalars", "linear | scalars", "nonlinearity alone (same 4 scalars)")]:
        g, l_, h_, fr = F.gain_test(y, df, preds[a_], preds[b_])
        gains.append(dict(model=a_, baseline=b_, question=why, gain=g, lo=l_, hi=h_, frac_pos=fr))
        note(f"   {why:<42} {g:+.3f} [{l_:+.3f}, {h_:+.3f}]  ({fr:.0%})")
    pd.DataFrame(gains).to_csv(TAB / "ML_gains.csv", index=False)

    # ---------------- M1b where do the tree models lose? (extrapolation to the held-out site)
    note("\n   per held-out site: RMSE (m) of linear | scalars vs random forest and gradient "
         "boosting | FPC + scalars, and how far the site's PDD lies outside the other sites' range")
    site_rows = []
    for s in df.site.unique():
        m = (df.site == s).values
        pdd_tr = df.pdd.values[~m]
        out_hi = np.mean(df.pdd.values[m] > pdd_tr.max())
        out_lo = np.mean(df.pdd.values[m] < pdd_tr.min())
        row = dict(site=s, n=int(m.sum()), mean_melt=y[m].mean(),
                   share_pdd_outside=out_hi + out_lo,
                   **{k: F.rmse(y[m], preds[k][m]) for k in
                      ["linear | scalars", "random forest | FPC + scalars",
                       "gradient boosting | FPC + scalars"]},
                   bias_rf=(preds["random forest | FPC + scalars"][m] - y[m]).mean(),
                   bias_lin=(preds["linear | scalars"][m] - y[m]).mean())
        site_rows.append(row)
        note(f"   {s:<12} n={row['n']:3d} mean melt {row['mean_melt']:.2f} m | linear "
             f"{row['linear | scalars']:.2f}, RF {row['random forest | FPC + scalars']:.2f}, GBM "
             f"{row['gradient boosting | FPC + scalars']:.2f} | mean error linear "
             f"{row['bias_lin']:+.2f}, RF {row['bias_rf']:+.2f} | PDD outside training range in "
             f"{row['share_pdd_outside']:.0%} of summers")
    pd.DataFrame(site_rows).to_csv(TAB / "ML_by_site.csv", index=False)
    note("   (trees predict a held-out summer by averaging similar training summers, so they pull "
         "extreme sites toward the middle: the highest-melt site, QAS, is underpredicted most. "
         "A linear model extrapolates instead, which helps at QAS but hurts where a scalar like "
         "latitude is extreme, e.g. KPC in the far north)")

    # ---------------- M2 permutation importance
    note("\nM2  Permutation importance on the held-out site (share of total variance lost when "
         "a feature is shuffled)")
    for key, (imp, cols) in imps.items():
        s = pd.Series(imp, index=cols).sort_values(ascending=False)
        note(f"   {key}: " + ", ".join(f"{c} {v:.3f}" for c, v in s.items()))
        s.to_csv(TAB / f"ML_importance_{key.split(' |')[0].replace(' ', '_')}.csv")

    # ---------------- M3 partial dependence (model fitted on all summers)
    note("\nM3  Partial dependence (gradient boosting and random forest on FPC + scalars, fitted "
         "on all summers)")
    every = np.ones(len(df), bool)
    A, _, cols = build("FPC + scalars", every, every)
    cfg = inner_choice(df, y, every, lambda c, tr, te: gbm(c).fit(
        build("FPC + scalars", tr, te)[0], y[tr]).predict(build("FPC + scalars", tr, te)[1]),
        GBM_GRID)
    fitted = {"gradient boosting": gbm(cfg).fit(A, y), "random forest": rf().fit(A, y)}
    pd_feats = ["pdd", "albedo_mean", "temp FPC1"]
    pdep = {}
    for name, m in fitted.items():
        for f in pd_feats:
            j = cols.index(f)
            grid = np.linspace(*np.percentile(A[:, j], [2, 98]), 40)
            vals = []
            for v in grid:
                Av = A.copy()
                Av[:, j] = v
                vals.append(m.predict(Av).mean())
            pdep[(name, f)] = (grid, np.array(vals))
        g, v = pdep[(name, "pdd")]
        lo_half = g <= np.median(A[:, cols.index("pdd")])
        s1 = np.polyfit(g[lo_half], v[lo_half], 1)[0] * 100
        s2 = np.polyfit(g[~lo_half], v[~lo_half], 1)[0] * 100
        note(f"   {name}: melt rises {s1:.2f} m per 100 PDD below the median PDD and {s2:.2f} m "
             f"per 100 PDD above it")
        g, v = pdep[(name, "albedo_mean")]
        note(f"   {name}: going from albedo {g[0]:.2f} to {g[-1]:.2f} changes predicted melt by "
             f"{v[-1] - v[0]:+.2f} m")

    # ---------------- M4 negative control
    note("\nM4  Negative control: melt shuffled at random, 5 times")
    rng = np.random.default_rng(42)
    nc = {"random forest | FPC + scalars": [], "gradient boosting (depth 2, 150 trees) | FPC + scalars": []}
    for _ in range(5):
        ys = rng.permutation(y)
        for key in nc:
            mk = rf if key.startswith("random") else (lambda: gbm(GBM_GRID[0]))

            def fp(tr, te, mk=mk, ys=ys):
                A_, B_, _ = build("FPC + scalars", tr, te)
                return mk().fit(A_, ys[tr]).predict(B_)
            nc[key].append(r2(ys, F.loso(df, fp)))
    for key, v in nc.items():
        note(f"   {key:<55} mean R2 {np.mean(v):+.3f}, max {np.max(v):+.3f}")

    # ---------------- figures
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
    rr = res.iloc[::-1]
    colmap = {"linear": "#999999", "random forest": "#2a9d8f", "gradient boosting": "#1f4e79",
              "k-NN (functional)": "#e9a03b"}
    labels = [f"{m}  ({f})" for m, f in zip(rr.model, rr.features)]
    axes[0].barh(labels, rr.R2, color=[colmap[m] for m in rr.model])
    for i, v in enumerate(rr.R2):
        axes[0].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    axes[0].set(xlim=(0, 1), xlabel="Leave-one-site-out R²",
                title="Grey = linear, teal = random forest, navy = gradient boosting, "
                      "orange = functional k-NN")
    axes[0].tick_params(axis="y", labelsize=8)
    gr = pd.DataFrame(gains)
    axes[1].errorbar(gr.gain, range(len(gr)), xerr=[gr.gain - gr.lo, gr.hi - gr.gain], fmt="o",
                     capsize=4, color="#1f4e79")
    axes[1].axvline(0, color="grey", lw=0.8)
    axes[1].set_yticks(range(len(gr)))
    axes[1].set_yticklabels(gr.question, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set(xlabel="R² gain (95% interval, sites resampled)", title="Head-to-head comparisons")
    fig.suptitle("ML1. Machine-learning models on FDA features vs linear models "
                 f"({len(df)} station-summers, {df.site.nunique()} sites held out one at a time)",
                 y=1.02)
    fig.savefig(FIG / "ML1_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(imps), figsize=(7 * len(imps), 4.3))
    for ax, (key, (imp, cols)) in zip(np.atleast_1d(axes), imps.items()):
        s = pd.Series(imp, index=cols).sort_values()
        ax.barh(s.index, s.values, color=["#2a9d8f" if "FPC" in c else "#999999" for c in s.index])
        ax.set(title=key.replace(" | ", ", "), xlabel="Share of melt variance lost when shuffled")
    fig.suptitle("ML2. What the tree models rely on (held-out sites; teal = FDA features)", y=1.03)
    fig.savefig(FIG / "ML2_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    nice = {"pdd": "PDD (°C·days above 0)", "albedo_mean": "Mean summer albedo",
            "temp FPC1": "Temperature FPC1 score"}
    for ax, f in zip(axes, pd_feats):
        for name, col in (("gradient boosting", "#1f4e79"), ("random forest", "#2a9d8f")):
            g, v = pdep[(name, f)]
            ax.plot(g, v, lw=2, color=col, label=name)
        ax.set(xlabel=nice[f], ylabel="Predicted summer melt (m)")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("ML3. Partial dependence: how predicted melt changes with each feature, "
                 "others held at their observed values", y=1.03)
    fig.savefig(FIG / "ML3_partial_dependence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    (TAB / "ml_results.txt").write_text("\n".join(LOG))
    print("\nDone. Results in tables/ml_results.txt")


if __name__ == "__main__":
    main()
