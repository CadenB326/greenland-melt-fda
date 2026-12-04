"""
DSCI 450 - Part 2a: Replicating the FDA tutorial (Calle Saldarriaga, "FDA notes")
in Python with scikit-fda.

Each experiment below reproduces a worked example or exercise from the notes:

  E1  Montreal daily temperature, Fourier K = 65, mean and SD   (Sec. 3.3 code, p. 10; Sec. 4.1)
  E2  Leave-one-out CV to choose K, Canadian precipitation      (Exercise 11, p. 10)
  E3  Tecator absorbance, 15 B-splines, high/low fat, derivs     (Exercises 12-13, p. 11)
  E4  Functional boxplots + outliers: Canadian temp, El Nino    (Exercise 14, p. 12)
  E5  1982 Fed yield curves: 4 B-splines vs D2-penalized, GCV   (Exercise 17, p. 13)
  E6  Pinch force: mean/SD, covariance surface, FPCA, 90% rule  (Exercise 18, p. 14)
  E7  Matern simulation: FPCs and covariance, nu = 1/2, 2, 4    (Exercise 19, p. 14)
  E8  Tecator scalar-on-function regression, 3 methods, R^2    (Exercise 25 step vii, p. 23)
  E9  Berkeley growth: permutation test, male vs female means   (Exercise 27, p. 26)

Also replicated in code only (not on the slides):
  Ex. 8   Weighted vs unweighted least squares, Montreal, K = 65   (p. 9)
  Ex. 23  Gram-Schmidt on 1, x, ..., x^5 in [0, 1]                   (p. 18)
  Ex. 25  All seven steps, for fat, water and protein               (p. 23)
Not replicated: Ex. 1 (needs Denmark mortality data from the Human Mortality
Database, which requires an account). The other exercises are proofs or reading.

Data: the R datasets used in the notes (packages fda, rainbow, fda.usc, fds). By default
scikit-fda downloads them from CRAN and converts them in Python (no R needed). If a
download fails, the same data is read from the CSV copies in data_tutorial/.

Setup:  pip install scikit-fda "multimethod<2" pandas matplotlib scipy scikit-learn
Run:    python fda_tutorial_replication.py          (add --csv to use only the CSV copies)
Output: figs_tutorial/*.png and tables/tutorial_results.txt
        (E*.png = experiments on the slides, Ex*.png = code-only exercises)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import kv, gamma

import skfda
from skfda.representation.basis import FourierBasis, BSplineBasis
from skfda.preprocessing.smoothing import BasisSmoother
from skfda.misc.regularization import L2Regularization
from skfda.misc.operators import LinearDifferentialOperator
from skfda.preprocessing.dim_reduction import FPCA
from skfda.exploratory.visualization import Boxplot
from skfda.exploratory.depth import ModifiedBandDepth
from skfda.ml.regression import LinearRegression, FPCARegression

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_tutorial"
FIG = HERE / "figs_tutorial"
TAB = HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
LOG = []


def note(s=""):
    print(s)
    LOG.append(s)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"   saved figs_tutorial/{name}")


def gcv_search(fd, make_smoother, lams):
    """Generalized cross-validation for a linear smoother, averaged over curves.

    GCV(lambda) = n * SSE / (n - trace(H))^2, where H is the smoother's hat matrix.
    (Written out because scikit-fda 0.10's built-in GCV scorer divides each
    residual by (1 - h_ii) AND multiplies by 1/(1 - tr H / n)^2, i.e. it applies the
    leave-one-out correction and the GCV penalty together. That over-penalizes and
    picks lambda = 1e8 here instead of 1e7.)  Returns the GCV scores and the best lambda.
    """
    Y = fd.data_matrix[..., 0]
    n = Y.shape[1]
    scores = []
    for lam in lams:
        H = make_smoother(lam).fit(fd).hat_matrix()
        sse = ((Y - Y @ H.T) ** 2).sum(axis=1)
        scores.append(np.mean(n * sse / (n - np.trace(H)) ** 2))
    scores = np.array(scores)
    return scores, lams[int(np.argmin(scores))]


# ---------------------------------------------------------------------------
# Data loading.  The datasets are the R ones used in the notes.  scikit-fda can
# download them straight from CRAN (fetch_cran / fetch_tecator) and convert them
# in Python, with no R needed.  If that fails (no internet, CRAN blocked, a
# package changed), the same data is read from the CSV copies in data_tutorial/.
# Run with --csv to skip the download and use the CSVs only.
# ---------------------------------------------------------------------------
USE_ONLINE = "--csv" not in sys.argv
SOURCES = {}          # csv name -> where the data actually came from


def _distutils_shim():
    """scikit-datasets (used by fetch_cran) still imports distutils, which Python 3.12
    removed. If it's missing, borrow setuptools' copy, or define the one class needed."""
    try:
        import distutils.version  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    import re
    import types
    try:
        from setuptools._distutils import version as v
    except Exception:
        v = types.ModuleType("distutils.version")

        class LooseVersion:
            def __init__(self, s):
                self.vstring = str(s)
                self.version = [int(x) if x.isdigit() else x
                                for x in re.split(r"(\d+|[a-z]+|\.)", self.vstring)
                                if x and x != "."]

            def _key(self):
                return [(0, x, "") if isinstance(x, int) else (1, 0, x) for x in self.version]

            def __lt__(self, o): return self._key() < LooseVersion(o)._key()
            def __le__(self, o): return self._key() <= LooseVersion(o)._key()
            def __gt__(self, o): return self._key() > LooseVersion(o)._key()
            def __ge__(self, o): return self._key() >= LooseVersion(o)._key()
            def __eq__(self, o): return self._key() == LooseVersion(o)._key()
            def __str__(self): return self.vstring

        v.LooseVersion = LooseVersion
    pkg = types.ModuleType("distutils")
    pkg.version = v
    sys.modules.setdefault("distutils", pkg)
    sys.modules["distutils.version"] = v


def _cran(name, package):
    with warnings.catch_warnings():           # rdata warns about unknown R classes
        warnings.simplefilter("ignore")
        return skfda.datasets.fetch_cran(name, package)[name]


def _da_frame(da):
    """R matrix (xarray DataArray with row/column names) -> DataFrame."""
    return pd.DataFrame(np.asarray(da), index=np.asarray(da[da.dims[0]]),
                        columns=np.asarray(da[da.dims[1]]))


def _canweather(i):
    cw = _cran("CanadianWeather", "fda")
    return pd.DataFrame(np.asarray(cw["dailyAv"])[:, :, i], columns=[str(x) for x in cw["place"]])


def _canweather_meta():
    cw = _cran("CanadianWeather", "fda")
    return pd.DataFrame({"place": [str(x) for x in cw["place"]],
                         "region": [str(x) for x in cw["region"]],
                         "lat": np.asarray(cw["coordinates"])[:, 0]})


def _elnino():
    y = _da_frame(_cran("ElNino_OISST_region_1and2", "rainbow")["y"])
    return pd.concat([pd.DataFrame({"month": np.arange(1, 13)}),
                      y.reset_index(drop=True)], axis=1)


def _fed_yield():
    fy = _cran("FedYieldcurve", "fds")                   # 6 maturities x 330 months from Jan 1982
    y = np.asarray(fy["y"])[:, :12]                       # the 12 curves of 1982
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return pd.concat([pd.DataFrame({"maturity_months": np.asarray(fy["x"])}),
                      pd.DataFrame(y, columns=months)], axis=1)


def _tecator(part):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = skfda.datasets.fetch_tecator()
    if part == "absorp":
        return pd.DataFrame(b.data.data_matrix[..., 0])
    return pd.DataFrame(b.target, columns=b.target_names)[["water", "fat", "protein"]]


ONLINE = {   # csv file name -> (R package, function returning the same table as the csv)
    "montreal_temp.csv":     ("fda", lambda: _da_frame(_cran("MontrealTemp", "fda"))),
    "canweather_temp.csv":   ("fda", lambda: _canweather(0)),
    "canweather_precip.csv": ("fda", lambda: _canweather(1)),
    "canweather_meta.csv":   ("fda", _canweather_meta),
    "elnino_oisst_1and2.csv": ("rainbow", _elnino),
    "pinch.csv":       ("fda", lambda: pd.DataFrame(np.asarray(_cran("pinch", "fda")))),
    "pinch_time.csv":  ("fda", lambda: pd.DataFrame(
        {"t": skfda.datasets.fetch_cran("pinch", "fda")["pinchtime"]})),
    "growth_age.csv":    ("fda", lambda: pd.DataFrame({"age": _cran("growth", "fda")["age"]})),
    "growth_male.csv":   ("fda", lambda: _da_frame(_cran("growth", "fda")["hgtm"])),
    "growth_female.csv": ("fda", lambda: _da_frame(_cran("growth", "fda")["hgtf"])),
    "fed_yield_1982.csv":    ("fds", _fed_yield),
    "tecator_absorp.csv":    ("fda.usc", lambda: _tecator("absorp")),
    "tecator_endpoints.csv": ("fda.usc", lambda: _tecator("y")),
}


def load(csv_name):
    """Return a dataset as a DataFrame: from CRAN via scikit-fda, else from the CSV."""
    if USE_ONLINE:
        _distutils_shim()
        package, fetch = ONLINE[csv_name]
        try:
            df = fetch()
            SOURCES[csv_name] = f"CRAN package '{package}' via scikit-fda"
            return df
        except Exception as e:                  # no internet, CRAN down, format change...
            print(f"   [{csv_name}] download failed ({type(e).__name__}: {e}); using CSV copy")
    SOURCES[csv_name] = "CSV copy in data_tutorial/"
    first_col_is_index = csv_name not in {"canweather_meta.csv", "elnino_oisst_1and2.csv",
                                          "pinch_time.csv", "growth_age.csv",
                                          "tecator_absorp.csv", "tecator_endpoints.csv",
                                          "fed_yield_1982.csv"}
    return pd.read_csv(DATA / csv_name, index_col=0 if first_col_is_index else None)


def grid_eval(fd, t):
    """Evaluate an FData object on points t -> (n_samples, len(t)) array."""
    return np.squeeze(fd(t), axis=-1)


# ---------------------------------------------------------------------------
# E1  Montreal temperature, Fourier K = 65 (least squares), mean and SD
# R:  basis <- create.fourier.basis(c(1,365), 65); coefs <- lsfit(...); fd(...)
# ---------------------------------------------------------------------------
def e1_montreal():
    note("\nE1  Montreal daily temperature - Fourier basis, K = 65")
    m = load("montreal_temp.csv")      # 34 years x 365 days
    t = np.arange(1, 366)
    fd = skfda.FDataGrid(m.values, grid_points=t)
    basis = FourierBasis(domain_range=(1, 365), n_basis=65)
    fdb = fd.to_basis(basis)                                       # least-squares fit
    Y = grid_eval(fdb, t)
    rmse = np.sqrt(((Y - m.values) ** 2).mean(axis=1))
    note(f"   {fd.n_samples} curves; RMSE per curve: mean {rmse.mean():.2f} C, "
         f"range {rmse.min():.2f}-{rmse.max():.2f} C")

    mean, sd = Y.mean(0), Y.std(0, ddof=1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, Y.T, color="grey", lw=0.5, alpha=0.5)
    ax.plot(t, mean, color="red", lw=2.5, label="mean")
    ax.plot(t, sd, color="c", lw=2.5, label="standard deviation")
    ax.set(xlabel="Day (from Jan 1)", ylabel="Temperature (°C)",
           title=f"E1. Montreal daily temperature, {fd.n_samples} years, Fourier K = 65")
    ax.legend(frameon=False)
    save(fig, "E1_montreal_fourier.png")
    np.savetxt(TAB / "E1_python_mean.csv", mean, delimiter=",")
    return mean


# ---------------------------------------------------------------------------
# E2  Exercise 11: leave-one-out CV over K, per curve (Canadian precipitation)
# For a linear smoother, LOO-CV = sum((y - yhat) / (1 - h_ii))^2 exactly.
# ---------------------------------------------------------------------------
def e2_loocv_k():
    note("\nE2  Exercise 11 - choose K by leave-one-out CV (Canadian precipitation)")
    p = load("canweather_precip.csv")  # 365 days x 35 stations
    t = np.arange(1, 366, dtype=float)
    Ks = np.arange(3, 61, 2)                                       # Fourier K must be odd
    best = []
    for j in range(p.shape[1]):
        y = p.iloc[:, j].values
        cvs = []
        for K in Ks:
            B = grid_eval(FourierBasis((1, 365), n_basis=K), t).T  # 365 x K
            H = B @ np.linalg.pinv(B)                              # hat matrix
            r = (y - H @ y) / (1 - np.diag(H))
            cvs.append((r ** 2).sum())
        best.append(Ks[int(np.argmin(cvs))])
    best = np.array(best)
    mode = pd.Series(best).mode().iloc[0]
    note(f"   selected K over {len(best)} stations: mean {best.mean():.1f}, "
         f"median {np.median(best):.0f}, mode {mode}")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(best, bins=np.arange(2, 62, 2), color="#3b75af", edgecolor="white")
    ax.set(xlabel="K chosen by leave-one-out CV", ylabel="Number of stations",
           title="E2. Exercise 11: K selected per precipitation curve")
    save(fig, "E2_loocv_K_histogram.png")


# ---------------------------------------------------------------------------
# E3  Exercises 12-13: tecator, 15 B-splines, fat >= 20 vs < 20, derivatives
# R:  create.bspline.basis(range, 15); smooth.basis(...); deriv.fd(...)
# ---------------------------------------------------------------------------
def load_tecator():
    X = load("tecator_absorp.csv").values           # 215 x 100
    y = load("tecator_endpoints.csv")               # water, fat, protein
    wl = np.linspace(850, 1050, X.shape[1])                       # wavelength (nm)
    return skfda.FDataGrid(X, grid_points=wl), y, wl


def e3_tecator_derivs():
    note("\nE3  Exercises 12-13 - tecator, 15 B-splines, derivatives by fat group")
    fd, y, wl = load_tecator()
    fdb = fd.to_basis(BSplineBasis(domain_range=(850, 1050), n_basis=15))
    high = (y["fat"] >= 20).values
    note(f"   {fd.n_samples} samples; high fat (>= 20%): {high.sum()}, low: {(~high).sum()}")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, k, ttl in zip(axes, [0, 1, 2], ["Smoothed absorbance", "1st derivative",
                                             "2nd derivative"]):
        Y = grid_eval(fdb.derivative(order=k) if k else fdb, wl)
        ax.plot(wl, Y[~high].T, color="#2e86c1", lw=0.5, alpha=0.5)
        ax.plot(wl, Y[high].T, color="#c0392b", lw=0.5, alpha=0.5)
        ax.set(title=ttl, xlabel="Wavelength (nm)")
    axes[0].plot([], [], color="#c0392b", label="fat ≥ 20%")
    axes[0].plot([], [], color="#2e86c1", label="fat < 20%")
    axes[0].legend(frameon=False)
    fig.suptitle("E3. Tecator: high- and low-fat samples overlap in raw absorbance but "
                 "differ in the derivatives near 930 nm", y=1.02)
    save(fig, "E3_tecator_derivatives.png")


# ---------------------------------------------------------------------------
# E4  Exercise 14: functional boxplots (modified band depth) + outliers
# ---------------------------------------------------------------------------
def e4_boxplots():
    note("\nE4  Exercise 14 - functional boxplots and outliers")
    temp = load("canweather_temp.csv")  # 365 x 35
    meta = load("canweather_meta.csv")
    en = load("elnino_oisst_1and2.csv")              # 12 months x 37 years
    sets = [
        ("Canadian temperature (35 stations)", temp.values.T, np.arange(1, 366),
         list(meta.place), "Day", "°C"),
        ("El Niño region 1+2 SST (1982-2018)", en.iloc[:, 1:].values.T,
         en["month"].values, list(en.columns[1:]), "Month", "°C"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, (name, Y, t, labels, xl, yl) in zip(axes, sets):
        fd = skfda.FDataGrid(Y, grid_points=t)
        bp = Boxplot(fd, depth_method=ModifiedBandDepth(), axes=ax)
        bp.plot()
        out = [labels[i] for i in np.where(bp.outliers)[0]]
        median = labels[int(np.argmax(ModifiedBandDepth()(fd)))]
        note(f"   {name}: deepest (median) curve = {median}; outliers = {out or 'none'}")
        ax.set(title=f"{name}\noutliers: {', '.join(out) if out else 'none'}",
               xlabel=xl, ylabel=yl)
    fig.suptitle("E4. Functional boxplots (modified band depth, 1.5 × central region rule)",
                 y=1.04)
    save(fig, "E4_functional_boxplots.png")


# ---------------------------------------------------------------------------
# E5  Exercise 17 (Sec. 4.2): 1982 Federal Reserve yield curves (R package fds).
#     4 B-splines, raw vs smoothed; then a second-derivative roughness penalty
#     with lambda chosen by GCV, raw vs penalized. "Which do you prefer?"
# ---------------------------------------------------------------------------
def e5_fed_yield():
    note("\nE5  Exercise 17 - 1982 Fed yield curves, B-splines and 2nd-derivative penalty")
    d = load("fed_yield_1982.csv")                        # 6 maturities x 12 months
    t = d["maturity_months"].values.astype(float)        # 3, 6, 12, 60, 84, 120 months
    Y = d.iloc[:, 1:].values.T                            # 12 curves x 6 maturities
    months = list(d.columns[1:])
    fd = skfda.FDataGrid(Y, grid_points=t)
    basis = BSplineBasis(domain_range=(t[0], t[-1]), n_basis=4)
    tt = np.linspace(t[0], t[-1], 200)

    plain = fd.to_basis(basis)                            # unpenalized, least squares
    rmse_plain = np.sqrt(((grid_eval(plain, t) - Y) ** 2).mean())

    def make(lam_):
        return BasisSmoother(basis, smoothing_parameter=lam_,
                             regularization=L2Regularization(LinearDifferentialOperator(2)))
    lams = np.logspace(-2, 8, 41)
    gcv, lam = gcv_search(fd, make, lams)
    sm = make(lam).fit(fd)
    pen = sm.transform(fd)
    rmse_pen = np.sqrt(((pen.data_matrix[..., 0] - Y) ** 2).mean())
    note(f"   12 monthly curves, 6 maturities; 4 cubic B-splines: RMSE {rmse_plain:.3f} pts")
    note(f"   2nd-derivative penalty, GCV lambda = {lam:.3g} "
         f"(effective parameters tr H = {np.trace(sm.hat_matrix()):.2f} of 4): "
         f"RMSE {rmse_pen:.3f} pts")

    pen_fdb = BasisSmoother(basis, smoothing_parameter=lam, return_basis=True,
                            regularization=L2Regularization(LinearDifferentialOperator(2))
                            ).fit_transform(fd)               # penalized fit as a function
    pen_curve = grid_eval(pen_fdb, tt)
    cols = plt.cm.viridis(np.linspace(0, 0.95, len(months)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, curves, ttl in [(axes[0], grid_eval(plain, tt), "Raw and 4 B-splines (no penalty)"),
                            (axes[1], pen_curve, f"Raw and penalized (D², λ = {lam:.0e} by GCV)")]:
        for i, c in enumerate(cols):
            ax.plot(t, Y[i], "o", color=c, ms=3.5)
            ax.plot(tt, curves[i], color=c, lw=1.4, label=months[i] if ax is axes[0] else None)
        ax.set(title=ttl, xlabel="Maturity (months)", ylabel="Interest rate (%)")
    axes[0].legend(frameon=False, fontsize=7, ncol=2, loc="lower right")
    axes[2].semilogx(lams, gcv, marker="o", ms=3)
    axes[2].axvline(lam, color="red", ls="--", label=f"GCV minimum, λ = {lam:.0e}")
    axes[2].set(title="GCV curve", xlabel="λ", ylabel="GCV score (mean over 12 curves)")
    axes[2].legend(frameon=False)
    fig.suptitle("E5. Exercise 17: 1982 Federal Reserve yield curves, raw vs smoothed vs penalized",
                 y=1.03)
    save(fig, "E5_fed_yield_penalized.png")


# ---------------------------------------------------------------------------
# E6  Exercise 18: pinch force, 15 cubic B-splines, covariance, FPCA
# ---------------------------------------------------------------------------
def e6_pinch_fpca():
    note("\nE6  Exercise 18 - pinch force: covariance surface and FPCA")
    P = load("pinch.csv").values.T     # 20 curves x 151
    t = load("pinch_time.csv")["t"].values
    fd = skfda.FDataGrid(P, grid_points=t)
    fdb = fd.to_basis(BSplineBasis(domain_range=(t[0], t[-1]), n_basis=15, order=4))
    tt = np.linspace(t[0], t[-1], 151)
    Y = grid_eval(fdb, tt)
    cov = np.cov(Y.T)
    fp = FPCA(n_components=6).fit(fdb)
    cum = np.cumsum(fp.explained_variance_ratio_)
    k90 = int(np.argmax(cum >= 0.90) + 1)
    note("   variance explained by PC1-4: " +
         ", ".join(f"{100 * v:.1f}%" for v in fp.explained_variance_ratio_[:4]))
    note(f"   components needed for 90%: {k90}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    axes[0].plot(tt, Y.T, color="grey", lw=0.6)
    axes[0].plot(tt, Y.mean(0), color="red", lw=2.5, label="mean")
    axes[0].plot(tt, Y.std(0, ddof=1), color="c", lw=2.5, label="SD")
    axes[0].set(title="Pinch force curves", xlabel="Time (s)", ylabel="Force (N)")
    axes[0].legend(frameon=False)
    cs = axes[1].contourf(tt, tt, cov, levels=20, cmap="viridis")
    fig.colorbar(cs, ax=axes[1])
    axes[1].set(title="Sample covariance surface", xlabel="s", ylabel="t")
    comps = grid_eval(fp.components_, tt)
    for k in range(4):
        axes[2].plot(tt, comps[k], lw=2,
                     label=f"PC{k + 1} ({100 * fp.explained_variance_ratio_[k]:.0f}%)")
    axes[2].axhline(0, color="grey", lw=0.8)
    axes[2].set(title=f"First 4 FPCs ({k90} needed for 90%)", xlabel="Time (s)")
    axes[2].legend(frameon=False)
    fig.suptitle("E6. Exercise 18: pinch data, 15 cubic B-splines", y=1.03)
    save(fig, "E6_pinch_fpca.png")
    return fp.explained_variance_ratio_[:4]


# ---------------------------------------------------------------------------
# E7  Exercise 19: Matern processes, nu = 1/2, 2, 4 (sigma^2 = 1, rho = 1)
# ---------------------------------------------------------------------------
def matern(d, nu, rho=1.0, s2=1.0):
    d = np.where(d == 0, 1e-12, d)
    a = np.sqrt(2 * nu) * d / rho
    return s2 * 2 ** (1 - nu) / gamma(nu) * a ** nu * kv(nu, a)


def e7_matern():
    note("\nE7  Exercise 19 - Matern simulations")
    rng = np.random.default_rng(450)
    t = np.linspace(0, 1, 50)
    D = np.abs(t[:, None] - t[None, :])
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    for row, nu in enumerate([0.5, 2, 4]):
        S = matern(D, nu)
        np.fill_diagonal(S, 1.0)
        X = rng.multivariate_normal(np.zeros(50), S + 1e-10 * np.eye(50), size=100)
        fd = skfda.FDataGrid(X, grid_points=t)
        fp = FPCA(n_components=4).fit(fd)
        axes[row, 0].plot(t, X[:15].T, lw=0.8)
        axes[row, 0].set(title=f"ν = {nu}: 15 of 100 trajectories")
        for k in range(4):
            axes[row, 1].plot(t, grid_eval(fp.components_, t)[k], lw=1.8,
                              label=f"PC{k + 1} {100 * fp.explained_variance_ratio_[k]:.0f}%")
        axes[row, 1].legend(frameon=False, fontsize=7)
        axes[row, 1].set(title="First 4 FPCs")
        axes[row, 2].imshow(np.cov(X.T), origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
        axes[row, 2].set(title="Sample covariance")
        note(f"   nu = {nu}: PC1 explains {100 * fp.explained_variance_ratio_[0]:.0f}% "
             f"(smoother processes concentrate variance in fewer PCs)")
    fig.suptitle("E7. Exercise 19: Matérn processes - rougher (ν = 1/2) to smoother (ν = 4)")
    fig.tight_layout()
    save(fig, "E7_matern.png")


# ---------------------------------------------------------------------------
# E8  Exercise 25 (vii): scalar-on-function regression of fat on absorbance,
#     three estimation methods, held-out R^2
# ---------------------------------------------------------------------------
def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def e8_tecator_regression():
    note("\nE8  Exercise 25 - scalar-on-function regression (tecator fat)")
    fd, y, wl = load_tecator()
    fat = y["fat"].values
    # Smooth with penalized B-splines, lambda by GCV (Ex. 25 iii)
    def make(l):
        return BasisSmoother(BSplineBasis((850, 1050), n_basis=40), smoothing_parameter=l,
                             regularization=L2Regularization(LinearDifferentialOperator(2)),
                             return_basis=True)
    _, lam = gcv_search(fd, make, np.logspace(-6, 2, 17))
    sm = make(lam)
    X = sm.fit_transform(fd).derivative(order=2)      # 2nd derivative separates fat (E3)
    note(f"   smoothing lambda (GCV) = {lam:.3g}; predictor = 2nd derivative of absorbance")

    tr, te = np.arange(0, 160), np.arange(160, 215)     # train/test split as in the literature
    models = {
        "1. Basis expansion (11 B-splines)":
            LinearRegression(coef_basis=[BSplineBasis((850, 1050), n_basis=11)]),
        "2. Roughness penalty (D² on β)":
            LinearRegression(coef_basis=[BSplineBasis((850, 1050), n_basis=25)],
                             regularization=L2Regularization(LinearDifferentialOperator(2),
                                                             regularization_parameter=1e-1)),
        "3. FPCA (95% of variance)": None,
    }
    fp = FPCA(n_components=15).fit(X[tr])
    p95 = int(np.argmax(np.cumsum(fp.explained_variance_ratio_) >= 0.95) + 1)
    models["3. FPCA (95% of variance)"] = FPCARegression(n_components=p95)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    rows = []
    for ax, (name, m) in zip(axes[:3], models.items()):
        m.fit(X[tr], fat[tr])
        pred_tr, pred_te = m.predict(X[tr]), m.predict(X[te])
        rows.append((name, r2(fat[tr], pred_tr), r2(fat[te], pred_te)))
        ax.plot(wl, grid_eval(m.coef_[0], wl)[0], lw=1.8, color="#3b75af")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set(title=f"{name}\ntest R² = {rows[-1][2]:.3f}", xlabel="Wavelength (nm)")
        if name.startswith("3"):
            axes[3].scatter(fat[te], pred_te, s=14, color="#3b75af")
    axes[0].set_ylabel("Estimated β(t)")
    note(f"   FPCA method uses p = {p95} components (95% of variance)")
    for name, a, b in rows:
        note(f"   {name:<36} train R² = {a:.3f}   test R² = {b:.3f}")
    lim = [0, fat.max() + 2]
    axes[3].plot(lim, lim, ls="--", color="grey")
    axes[3].set(title="FPCA method: held-out samples", xlabel="Observed fat (%)",
                ylabel="Predicted fat (%)")
    fig.suptitle("E8. Exercise 25: fat = α + ∫ β(t) X''(t) dt. The three β estimates differ "
                 "in shape but predict almost equally well; FPCA puts the weight near 930 nm",
                 y=1.06)
    save(fig, "E8_tecator_regression.png")
    pd.DataFrame(rows, columns=["method", "train_R2", "test_R2"]).to_csv(
        TAB / "E8_tecator_regression.csv", index=False)


# ---------------------------------------------------------------------------
# E9  Exercise 27: permutation test H0: mu_M(t) = mu_F(t), Berkeley growth
# ---------------------------------------------------------------------------
def e9_growth_permutation(n_perm=2000):
    note("\nE9  Exercise 27 - permutation test, Berkeley growth (boys vs girls)")
    age = load("growth_age.csv")["age"].values
    M = load("growth_male.csv").values.T     # 39 boys
    F = load("growth_female.csv").values.T   # 54 girls
    tt = np.linspace(1, 18, 171)
    sm = BasisSmoother(BSplineBasis((1, 18), n_basis=20), smoothing_parameter=1e-2,
                       regularization=L2Regularization(LinearDifferentialOperator(2)))
    Y = grid_eval(sm.fit_transform(skfda.FDataGrid(np.vstack([M, F]), grid_points=age)), tt)
    g = np.r_[np.ones(len(M), bool), np.zeros(len(F), bool)]

    def T(lbl):
        a, b = Y[lbl], Y[~lbl]
        return np.abs(a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) +
                                                       b.var(0, ddof=1) / len(b))
    Tobs = T(g)
    rng = np.random.default_rng(27)
    sup_null = np.array([T(rng.permutation(g)).max() for _ in range(n_perm)])
    c95 = np.quantile(sup_null, 0.95)
    pval = (sup_null >= Tobs.max()).mean()
    above = Tobs > c95
    edges = np.flatnonzero(np.diff(np.r_[0, above.astype(int), 0]))
    spans = [f"{tt[a]:.1f}-{tt[b - 1]:.1f}" for a, b in zip(edges[::2], edges[1::2])]
    ptxt = f"p < {1 / n_perm:.4f}" if pval == 0 else f"p = {pval:.4f}"
    note(f"   T_sup = {Tobs.max():.2f}, 95% permutation threshold = {c95:.2f}, {ptxt}")
    note(f"   means differ significantly at ages: {', '.join(spans) if spans else 'none'}")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    axes[0].plot(tt, Y[g].mean(0), color="#2e86c1", lw=2, label="boys (mean)")
    axes[0].plot(tt, Y[~g].mean(0), color="#c0392b", lw=2, label="girls (mean)")
    axes[0].set(title="Mean height curves", xlabel="Age (years)", ylabel="Height (cm)")
    axes[0].legend(frameon=False)
    axes[1].plot(tt, Tobs, lw=2, label="T(t)")
    axes[1].axhline(c95, color="red", ls="--", label=f"95% threshold = {c95:.2f}")
    axes[1].set(title=f"Pointwise statistic T(t), sup-test {ptxt}", xlabel="Age (years)")
    axes[1].legend(frameon=False)
    fig.suptitle(f"E9. Exercise 27: permutation test ({n_perm} permutations)", y=1.03)
    save(fig, "E9_growth_permutation.png")


# ===========================================================================
# Code-only replications (not on the slides): Exercises 8, 23 and the rest of 25
# ===========================================================================

# ---------------------------------------------------------------------------
# Exercise 8 (Sec. 3.2, p. 9): weighted vs unweighted least squares, same basis
# Weights follow Ramsay & Silverman (2005) Sec. 4.2.2: W = inverse of the error
# covariance. Here a diagonal W = 1 / sigma^2(t), with sigma^2(t) estimated from the
# unweighted residuals pooled over all years (winter days are noisier than summer).
# ---------------------------------------------------------------------------
def ex8_weighted_ls():
    note("\nEx. 8  Weighted vs unweighted least squares (Montreal temperature, K = 65)")
    m = load("montreal_temp.csv")
    Y = m.values                                              # 34 years x 365 days
    t = np.arange(1, 366)
    Phi = grid_eval(skfda.FDataBasis(FourierBasis((1, 365), n_basis=65), np.eye(65)), t).T

    C_uw = np.linalg.lstsq(Phi, Y.T, rcond=None)[0]           # unweighted (OLS)
    yhat_uw = (Phi @ C_uw).T
    # residual variance by day, pooled over years, smoothed with 7 Fourier functions
    s2_raw = ((Y - yhat_uw) ** 2).mean(axis=0)
    Phi7 = Phi[:, :7]
    s2 = np.clip(Phi7 @ np.linalg.lstsq(Phi7, s2_raw, rcond=None)[0], 1e-3, None)
    w = 1 / s2
    sw = np.sqrt(w)[:, None]
    C_w = np.linalg.lstsq(sw * Phi, sw * Y.T, rcond=None)[0]  # weighted LS
    yhat_w = (Phi @ C_w).T

    rmse_uw = np.sqrt(((Y - yhat_uw) ** 2).mean(axis=1))
    rmse_w = np.sqrt(((Y - yhat_w) ** 2).mean(axis=1))
    note(f"   RMSE(y, y_UW): mean {rmse_uw.mean():.3f}, SD {rmse_uw.std(ddof=1):.3f} C")
    note(f"   RMSE(y, y_W):  mean {rmse_w.mean():.3f}, SD {rmse_w.std(ddof=1):.3f} C")
    note(f"   weighted fit has higher plain RMSE for {np.sum(rmse_w > rmse_uw)} of "
         f"{len(rmse_w)} curves (expected: OLS minimizes plain RMSE); largest gap "
         f"between the two smooths {np.abs(yhat_w - yhat_uw).max():.2f} C")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].plot(t, np.sqrt(s2_raw), color="grey", lw=0.8, label="raw")
    axes[0].plot(t, np.sqrt(s2), color="red", lw=2, label="smoothed")
    axes[0].set(title="Residual SD by day (sets the weights)", xlabel="Day",
                ylabel="°C")
    axes[0].legend(frameon=False)
    for ax, yh, ttl in [(axes[1], yhat_uw, "Unweighted LS"), (axes[2], yhat_w, "Weighted LS")]:
        ax.plot(t, yh.T, lw=0.6, alpha=0.6)
        ax.set(title=f"{ttl}: 34 smoothed curves", xlabel="Day", ylabel="°C")
    fig.suptitle("Ex. 8: unweighted vs weighted least squares, Fourier K = 65", y=1.03)
    save(fig, "Ex08_weighted_least_squares.png")


# ---------------------------------------------------------------------------
# Exercise 23 (Sec. 5.2, p. 18): Gram-Schmidt on 1, x, ..., x^5 in L2[0, 1]
# Exact arithmetic on polynomial coefficients: <x^i, x^j> = 1 / (i + j + 1).
# ---------------------------------------------------------------------------
def ex23_gram_schmidt():
    note("\nEx. 23  Gram-Schmidt on the monomials 1, x, ..., x^5 in [0, 1]")
    n = 6
    G = 1 / (np.arange(n)[:, None] + np.arange(n)[None, :] + 1)   # Gram (Hilbert) matrix
    inner = lambda a, b: a @ G @ b                                 # coefficients -> <f, g>
    E = []
    for k in range(n):
        h = np.eye(n)[k]                                           # h_k = x^k
        v = h - sum(inner(h, e) * e for e in E)                    # remove projections
        E.append(v / np.sqrt(inner(v, v)))
    E = np.array(E)                                                # rows = coefficients of e_k
    gram = E @ G @ E.T
    note(f"   max |<e_i, e_j> - delta_ij| = {np.abs(gram - np.eye(n)).max():.1e} "
         "(orthonormal up to rounding)")
    from numpy.polynomial import legendre
    x = np.linspace(0, 1, 401)
    P = np.vander(x, n, increasing=True)                           # columns 1, x, ..., x^5
    leg = np.array([np.sqrt(2 * k + 1) * legendre.legval(2 * x - 1, np.eye(n)[k])
                    for k in range(n)])
    note(f"   e_k equal the shifted Legendre polynomials sqrt(2k+1) P_k(2x-1): "
         f"max difference {np.abs(np.abs(P @ E.T).T - np.abs(leg)).max():.1e}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for k in range(n):
        axes[0].plot(x, P[:, k], label=f"$x^{k}$")
        axes[1].plot(x, P @ E[k], label=f"$e_{k}$")
    axes[0].set(title="Original monomials", xlabel="x")
    axes[1].set(title="After Gram-Schmidt (orthonormal in L²[0,1])", xlabel="x")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("Ex. 23: Gram-Schmidt on the first six monomials", y=1.03)
    save(fig, "Ex23_gram_schmidt.png")


# ---------------------------------------------------------------------------
# Exercise 25 (Sec. 6.1, p. 23), all seven steps, all three responses.
# (E8 above is step vii for fat; this adds steps i-vi and step vii for water/protein.)
# ---------------------------------------------------------------------------
def ex25_all_steps():
    note("\nEx. 25  Tecator, all seven steps (fat, water, protein)")
    fd, y, wl = load_tecator()
    resp = ["fat", "water", "protein"]

    # i) pairwise scatterplots of the responses
    cors = y[resp].corr()
    note("   i)   correlations: " + ", ".join(
        f"{a}-{b} {cors.loc[a, b]:+.2f}" for a, b in [("fat", "water"), ("fat", "protein"),
                                                    ("water", "protein")]))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (a, b) in zip(axes, [("fat", "water"), ("fat", "protein"), ("water", "protein")]):
        ax.scatter(y[a], y[b], s=10, color="#3b75af")
        ax.set(xlabel=f"{a} (%)", ylabel=f"{b} (%)", title=f"r = {cors.loc[a, b]:+.2f}")
    fig.suptitle("Ex. 25 i): pairwise scatterplots of the three responses", y=1.03)
    save(fig, "Ex25_i_response_scatter.png")

    # iii) penalized B-spline smoothing, lambda by GCV (same smoother as E8)
    def make(l):
        return BasisSmoother(BSplineBasis((850, 1050), n_basis=40), smoothing_parameter=l,
                             regularization=L2Regularization(LinearDifferentialOperator(2)),
                             return_basis=True)
    _, lam = gcv_search(fd, make, np.logspace(-6, 2, 17))
    S = make(lam).fit_transform(fd)
    note(f"   iii) penalized B-splines (40 functions, D² penalty), GCV lambda = {lam:.3g}")

    # ii) + iv) median split, raw curves and derivatives; separation = max_t |t-statistic|
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    for r, name in enumerate(resp):
        high = (y[name] > y[name].median()).values
        seps = []
        for c, (k, lab) in enumerate([(0, "curves"), (1, "1st derivative"),
                                      (2, "2nd derivative")]):
            Z = grid_eval(S.derivative(order=k) if k else S, wl)
            a, b = Z[high], Z[~high]
            tstat = np.abs(a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) +
                                                          b.var(0, ddof=1) / len(b))
            seps.append(tstat.max())
            ax = axes[r, c]
            ax.plot(wl, b.T, color="#2e86c1", lw=0.4, alpha=0.4)
            ax.plot(wl, a.T, color="#c0392b", lw=0.4, alpha=0.4)
            ax.set_title(f"{name}: {lab} (max |t| = {tstat.max():.1f})", fontsize=10)
        note(f"   ii/iv) {name:7s} high vs low, max |t| over wavelength: curves "
             f"{seps[0]:.1f}, 1st deriv {seps[1]:.1f}, 2nd deriv {seps[2]:.1f}")
    axes[0, 0].plot([], [], color="#c0392b", label="above median")
    axes[0, 0].plot([], [], color="#2e86c1", label="at or below median")
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Wavelength (nm)")
    fig.suptitle("Ex. 25 ii) and iv): high vs low groups (median split) for each response, "
                 "smoothed curves and derivatives", y=1.0)
    save(fig, "Ex25_ii_iv_median_split.png")

    # v) smoothed curves, mean and SD;  vi) FPCA
    Z = grid_eval(S, wl)
    fp = FPCA(n_components=6).fit(S)
    ev = fp.explained_variance_ratio_
    note("   vi)  FPCA of smoothed curves: PC1-4 explain " +
         ", ".join(f"{100 * v:.1f}%" for v in ev[:4]) +
         f"; {int(np.argmax(np.cumsum(ev) >= 0.99) + 1)} PCs for 99%")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].plot(wl, Z.T, color="grey", lw=0.4, alpha=0.5)
    axes[0].plot(wl, Z.mean(0), color="red", lw=2, label="mean")
    axes[0].set(title="v) Smoothed curves and mean", xlabel="Wavelength (nm)",
                ylabel="Absorbance")
    axes[0].legend(frameon=False)
    axes[1].plot(wl, Z.std(0, ddof=1), color="c", lw=2)
    axes[1].set(title="v) Standard deviation", xlabel="Wavelength (nm)")
    for k in range(3):
        axes[2].plot(wl, grid_eval(fp.components_[k], wl)[0],
                     label=f"PC{k + 1} ({100 * ev[k]:.1f}%)")
    axes[2].set(title="vi) First three FPCs", xlabel="Wavelength (nm)")
    axes[2].legend(frameon=False)
    fig.suptitle("Ex. 25 v) and vi): mean, SD and functional principal components", y=1.03)
    save(fig, "Ex25_v_vi_mean_sd_fpca.png")

    # vii) three methods for every response, betas on the same grid
    X = S.derivative(order=2)
    tr, te = np.arange(0, 160), np.arange(160, 215)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    rows = []
    for ax, name in zip(axes, resp):
        yy = y[name].values
        fpc = FPCA(n_components=15).fit(X[tr])
        p95 = int(np.argmax(np.cumsum(fpc.explained_variance_ratio_) >= 0.95) + 1)
        models = {
            "basis (11 B-splines)":
                LinearRegression(coef_basis=[BSplineBasis((850, 1050), n_basis=11)]),
            "roughness penalty":
                LinearRegression(coef_basis=[BSplineBasis((850, 1050), n_basis=25)],
                                 regularization=L2Regularization(
                                     LinearDifferentialOperator(2),
                                     regularization_parameter=1e-1)),
            f"FPCA (p = {p95})": FPCARegression(n_components=p95),
        }
        for mname, mdl in models.items():
            mdl.fit(X[tr], yy[tr])
            score = r2(yy[te], mdl.predict(X[te]))
            rows.append((name, mname, r2(yy[tr], mdl.predict(X[tr])), score))
            ax.plot(wl, grid_eval(mdl.coef_[0], wl)[0], lw=1.6,
                    label=f"{mname}: test R² {score:.3f}")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set(title=f"{name}", xlabel="Wavelength (nm)", ylabel="Estimated β(t)")
        ax.legend(frameon=False, fontsize=8)
    for name, mname, a, b in rows:
        note(f"   vii) {name:7s} {mname:<22} train R² = {a:.3f}   test R² = {b:.3f}")
    fig.suptitle("Ex. 25 vii): response = α + ∫ β(t) X''(t) dt, three methods per response",
                 y=1.03)
    save(fig, "Ex25_vii_all_responses.png")
    pd.DataFrame(rows, columns=["response", "method", "train_R2", "test_R2"]).to_csv(
        TAB / "Ex25_all_responses.csv", index=False)


def main():
    note("FDA tutorial replication in Python (scikit-fda " + skfda.__version__ + ")")
    e1_montreal()
    e2_loocv_k()
    e3_tecator_derivs()
    e4_boxplots()
    e5_fed_yield()
    e6_pinch_fpca()
    e7_matern()
    e8_tecator_regression()
    e9_growth_permutation()
    # code-only replications (not shown on the slides)
    ex8_weighted_ls()
    ex23_gram_schmidt()
    ex25_all_steps()
    note("\nData sources:")
    for name, src in sorted(SOURCES.items()):
        note(f"   {name:24s} {src}")
    (TAB / "tutorial_results.txt").write_text("\n".join(LOG))
    print("\nDone.")


if __name__ == "__main__":
    main()
