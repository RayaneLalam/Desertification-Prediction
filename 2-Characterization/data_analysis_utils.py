"""Shared helpers for the advanced data-exploration notebooks (DA0-DA6).

Everything here is model-free: data loading (same column-parsing logic as the
V4 forecasting notebooks), climatology / anomaly computation, kNN
(Kraskov-Stoegbauer-Grassberger) mutual-information estimators, surrogate
tests, batched nested-OLS F-tests (Granger), FDR control, and raster helpers
(same grid convention as ConvLSTM-V4.ipynb).

DA0 must be run once first: it builds the cache in DataAnalysis/cache/ that
every other notebook loads through `load_dataset()`.
"""
from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import uniform_filter
from scipy.special import digamma

# ── Configuration ────────────────────────────────────────────────────────────
CONFIG = {
    # These notebooks live in papermill-outputs/V4/advanced-data-exploration/,
    # one level deeper than the V4 modelling notebooks -> one extra "../".
    # The first existing candidate wins; DA_DATA_PATH overrides all of them.
    "data_path_candidates": [
        "../../../../../mnt/hdd/rayane/variables_merged_separate_columns.parquet",
        "../../../../mnt/hdd/rayane/variables_merged_separate_columns.parquet",
        "/mnt/hdd/rayane/variables_merged_separate_columns.parquet",
    ],
    "var_names": ["NDVI", "LST", "Rainfall"],
    "var_units": ["[-]", "[K]", "[mm/month]"],

    # Full analysed period and the modelling splits (identical to the V4 notebooks)
    "start":       [2002, 1],
    "end":         [2024, 12],
    "train_start": [2002, 1],
    "train_end":   [2020, 12],
    "test_start":  [2021, 1],
    "test_end":    [2024, 12],

    # Latitude zones used by every evaluation cell of the V4 notebooks
    "zone_thresholds": (35.5, 33.5),

    # Sampling / estimation
    "random_state": 42,
    "n_sample_per_zone": int(os.environ.get("DA_N_PER_ZONE", 500)),
    "ksg_k": 5,
    "n_surrogates": int(os.environ.get("DA_N_SURR", 19)),
    "min_valid": 60,                      # min. valid months for any per-pixel statistic
    "chunk_size": int(os.environ.get("DA_CHUNK", 50_000)),
    "grid_decimals": 6,                   # same as ConvLSTM-V4 CONFIG["grid"]["coord_decimals"]
    "fdr_q": 0.05,

    "physical_bounds": {"NDVI": (-1.0, 1.0), "LST": (200.0, 340.0), "Rainfall": (0.0, None)},
}

VAR_NAMES = CONFIG["var_names"]
VAR_UNITS = CONFIG["var_units"]
ZONE_ORDER = ["North", "Steppe", "Sahara"]
ZONE_COLORS = {"North": "#1d3557", "Steppe": "#f4a261", "Sahara": "#e63946"}
VAR_COLORS = ["#16A34A", "#DC2626", "#2563EB"]

OUT_ROOT = Path("DataAnalysis")
CACHE_DIR = OUT_ROOT / "cache"


def out_dir(name: str) -> Path:
    p = OUT_ROOT / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_data_path() -> Path:
    env = os.environ.get("DA_DATA_PATH")
    candidates = ([env] if env else []) + CONFIG["data_path_candidates"]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError(
        "Parquet file not found. Tried:\n  " + "\n  ".join(str(c) for c in candidates)
        + "\nSet the DA_DATA_PATH environment variable or edit CONFIG['data_path_candidates']."
    )


# ── Column parsing (verbatim logic from the V4 notebooks) ────────────────────
def _parse_base(s: str) -> tuple:
    """Return (year, month) from a base-month string like '2015_month_3'."""
    m = re.match(r'^(?:(\d{4})_)?month_(\d+)$', s)
    if not m:
        return (9999, 999)
    return (int(m.group(1)) if m.group(1) else 0, int(m.group(2)))


def extract_base_months(columns) -> list:
    """Return sorted list of unique time-step suffixes inferred from NDVI columns."""
    ndvi_cols = [c for c in columns if c.startswith("NDVI_") and "_month_" in c]
    bases = [c[len("NDVI_"):] for c in ndvi_cols]
    return sorted(bases, key=_parse_base)


def filter_bases(bases: list, start: list, end: list) -> list:
    """Keep only bases whose (year, month) falls within [start, end]."""
    return [b for b in bases if tuple(start) <= _parse_base(b) <= tuple(end)]


def zone_labels(lat: np.ndarray) -> np.ndarray:
    north, steppe = CONFIG["zone_thresholds"]
    return np.select([lat > north, lat > steppe], ["North", "Steppe"], default="Sahara")


# ── Cached dataset ───────────────────────────────────────────────────────────
@dataclass
class Dataset:
    cube: np.ndarray          # (N, T, 3) float32, usually a read-only memmap
    months: pd.DataFrame      # columns: year, month  (length T)
    lat: np.ndarray           # (N,)
    lon: np.ndarray           # (N,)
    zones: np.ndarray         # (N,) str

    @property
    def n_pixels(self) -> int:
        return self.cube.shape[0]

    @property
    def n_months(self) -> int:
        return self.cube.shape[1]

    @property
    def cal_month(self) -> np.ndarray:
        return self.months["month"].to_numpy()

    @property
    def year(self) -> np.ndarray:
        return self.months["year"].to_numpy()

    def period_mask(self, start, end) -> np.ndarray:
        key = self.year * 100 + self.cal_month
        return (key >= start[0] * 100 + start[1]) & (key <= end[0] * 100 + end[1])

    @property
    def train_mask(self) -> np.ndarray:
        return self.period_mask(CONFIG["train_start"], CONFIG["train_end"])

    @property
    def test_mask(self) -> np.ndarray:
        return self.period_mask(CONFIG["test_start"], CONFIG["test_end"])


def _require_cache(*names):
    missing = [n for n in names if not (CACHE_DIR / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing cache files {missing} in {CACHE_DIR.resolve()} - run DA0-Data-Preparation-Audit-V4.ipynb first."
        )


def load_dataset(mmap: bool = True) -> Dataset:
    _require_cache("cube.npy", "months.csv", "coords.npz")
    cube = np.load(CACHE_DIR / "cube.npy", mmap_mode="r" if mmap else None)
    months = pd.read_csv(CACHE_DIR / "months.csv")
    coords = np.load(CACHE_DIR / "coords.npz")
    lat, lon = coords["lat"], coords["lon"]
    return Dataset(cube=cube, months=months, lat=lat, lon=lon, zones=zone_labels(lat))


def load_climatology() -> dict:
    """mu: (N, 12, 3) train-period monthly means; anom_std: (N, 3) std of train anomalies."""
    _require_cache("clim_mu.npy", "clim_anom_std.npy")
    return {
        "mu": np.load(CACHE_DIR / "clim_mu.npy", mmap_mode="r"),
        "anom_std": np.load(CACHE_DIR / "clim_anom_std.npy"),
    }


def load_grid() -> dict:
    _require_cache("grid.npz")
    g = np.load(CACHE_DIR / "grid.npz")
    return {k: g[k] for k in g.files}


def iter_chunks(n: int, chunk: int | None = None):
    chunk = chunk or CONFIG["chunk_size"]
    for s in range(0, n, chunk):
        yield s, min(s + chunk, n)


# ── Climatology / anomalies ──────────────────────────────────────────────────
def monthly_climatology(x: np.ndarray, cal_month: np.ndarray, tmask: np.ndarray) -> np.ndarray:
    """Per-row calendar-month mean over the months selected by tmask. x: (n, T) -> (n, 12)."""
    mu = np.full((x.shape[0], 12), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for m in range(1, 13):
            sel = tmask & (cal_month == m)
            if sel.any():
                mu[:, m - 1] = np.nanmean(x[:, sel], axis=1)
    return mu


def get_series(ds: Dataset, idx, var: int, kind: str = "raw", tmask=None, clim=None) -> np.ndarray:
    """Return (n, T_sel) float64 series for pixels `idx` (slice or sorted index array).

    kind = 'raw'   : physical values
           'anom'  : value - train-period calendar-month climatology
           'zanom' : anomaly / std of the pixel's train-period anomalies
    """
    x = np.asarray(ds.cube[idx, :, var], dtype=np.float64)
    if kind != "raw":
        if clim is None:
            raise ValueError("clim is required for anomaly series")
        mu = np.asarray(clim["mu"][idx, :, var], dtype=np.float64)
        x = x - mu[:, ds.cal_month - 1]
        if kind == "zanom":
            sd = np.asarray(clim["anom_std"][idx, var], dtype=np.float64)
            sd = np.where(sd > 1e-9, sd, np.nan)
            x = x / sd[:, None]
    if tmask is not None:
        x = x[:, tmask]
    return x


def stratified_sample(zones: np.ndarray, n_per_zone: int | None = None, seed: int | None = None,
                      valid: np.ndarray | None = None) -> np.ndarray:
    """Sorted pixel indices, `n_per_zone` drawn uniformly at random within each zone."""
    n_per_zone = n_per_zone or CONFIG["n_sample_per_zone"]
    rng = np.random.default_rng(CONFIG["random_state"] if seed is None else seed)
    out = []
    for z in ZONE_ORDER:
        cand = np.where((zones == z) & (True if valid is None else valid))[0]
        k = min(n_per_zone, cand.size)
        if k:
            out.append(rng.choice(cand, k, replace=False))
    return np.sort(np.concatenate(out)) if out else np.array([], dtype=np.int64)


# ── Row-wise statistics ──────────────────────────────────────────────────────
def rowwise_pearson(a: np.ndarray, b: np.ndarray, min_n: int | None = None) -> np.ndarray:
    """NaN-aware Pearson r between matching rows of a and b, each (n, T)."""
    min_n = min_n or CONFIG["min_valid"]
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = np.where(m, a, 0).sum(1) / n
        mb = np.where(m, b, 0).sum(1) / n
        da = np.where(m, a - ma[:, None], 0.0)
        db = np.where(m, b - mb[:, None], 0.0)
        r = (da * db).sum(1) / np.sqrt((da ** 2).sum(1) * (db ** 2).sum(1))
    r[n < min_n] = np.nan
    return r


def acf_nan(a: np.ndarray, nlags: int) -> np.ndarray:
    """Biased (positive-definite) autocorrelation of each row, NaN-aware. (n, T) -> (n, nlags+1)."""
    m = np.isfinite(a)
    n_t = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(m, a, 0).sum(1) / n_t
        d = np.where(m, a - mean[:, None], 0.0)
        T = a.shape[1]
        nfft = int(2 ** np.ceil(np.log2(2 * T)))
        F = np.fft.rfft(d, nfft, axis=1)
        acov = np.fft.irfft(F * np.conj(F), nfft, axis=1)[:, :nlags + 1] / n_t[:, None]
        acf = acov / acov[:, :1]
    acf[n_t < CONFIG["min_valid"]] = np.nan
    return acf


def pacf_from_acf(r: np.ndarray) -> np.ndarray:
    """Durbin-Levinson recursion, vectorised over rows. r: (n, K+1) with r[:,0]=1."""
    n, K1 = r.shape
    nlags = K1 - 1
    pacf = np.zeros_like(r)
    pacf[:, 0] = 1.0
    phi = np.zeros((n, K1))
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in range(1, nlags + 1):
            if k == 1:
                a = r[:, 1].copy()
            else:
                num = r[:, k] - np.sum(phi[:, 1:k] * r[:, k - 1:0:-1], axis=1)
                den = 1.0 - np.sum(phi[:, 1:k] * r[:, 1:k], axis=1)
                a = num / den
            new = phi.copy()
            new[:, k] = a
            if k > 1:
                new[:, 1:k] = phi[:, 1:k] - a[:, None] * phi[:, k - 1:0:-1]
            phi = new
            pacf[:, k] = a
    return pacf


def spectral_forecastability(x: np.ndarray, nperseg: int = 120) -> np.ndarray:
    """Omega = 1 - normalised spectral entropy (Goerg 2013, ForeCA) per row of a gap-free (n, T) array.

    Omega ~ 1: power concentrated at few frequencies (e.g. a clean annual cycle) -> highly forecastable.
    Omega ~ 0: flat spectrum (white noise)                                         -> unforecastable.
    """
    from scipy import signal
    nperseg = min(nperseg, x.shape[1])
    _, P = signal.welch(x, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant", axis=-1)
    P = P[:, 1:]                                   # drop the DC bin
    tot = P.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = P / tot
        H = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
        omega = 1.0 - H / np.log(P.shape[1])
    omega[~np.isfinite(tot[:, 0]) | (tot[:, 0] <= 0)] = np.nan
    return omega


# ── kNN information-theoretic estimators ─────────────────────────────────────
def _as2d(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a[:, None] if a.ndim == 1 else a


def _copula(col: np.ndarray, rng) -> np.ndarray:
    """Empirical-copula transform with random tie-breaking (handles rainfall zeros)."""
    order = np.lexsort((rng.random(col.size), col))
    ranks = np.empty(col.size, dtype=np.float64)
    ranks[order] = np.arange(col.size)
    return (ranks + 1.0) / (col.size + 1.0)


def _prepare(arrs, rng):
    blocks = [_as2d(a) for a in arrs]
    joint = np.hstack(blocks)
    joint = joint[np.all(np.isfinite(joint), axis=1)]
    if joint.shape[0] == 0:
        return None, joint
    joint = np.column_stack([_copula(joint[:, j], rng) for j in range(joint.shape[1])])
    splits = np.cumsum([b.shape[1] for b in blocks])[:-1]
    return np.split(joint, splits, axis=1), joint


def _kth_neighbour_dist(joint: np.ndarray, k: int) -> np.ndarray:
    from sklearn.neighbors import KDTree
    d, _ = KDTree(joint, metric="chebyshev").query(joint, k=k + 1)
    return d[:, -1]


def _count_strictly_within(z: np.ndarray, eps: np.ndarray) -> np.ndarray:
    from sklearn.neighbors import KDTree
    r = np.nextafter(eps, 0)                      # strict inequality, as in KSG
    return KDTree(z, metric="chebyshev").query_radius(z, r=r, count_only=True) - 1


def ksg_mi(x, y, k: int | None = None, rng=None, min_n: int | None = None) -> float:
    """Kraskov et al. (2004) estimator #1 of I(X;Y) in nats, on copula-transformed data.

    MI is invariant to invertible per-coordinate transforms, so the copula transform
    leaves the target quantity unchanged while removing scale/tie problems.
    The raw estimate is returned (it can be slightly negative); use surrogates for bias.
    """
    k = k or CONFIG["ksg_k"]
    min_n = min_n or CONFIG["min_valid"]
    rng = rng if rng is not None else np.random.default_rng(0)
    parts, joint = _prepare([x, y], rng)
    n = joint.shape[0]
    if n < min_n:
        return np.nan
    xs, ys = parts
    eps = _kth_neighbour_dist(joint, k)
    nx = _count_strictly_within(xs, eps)
    ny = _count_strictly_within(ys, eps)
    return float(digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1)))


def ksg_cmi(x, y, z, k: int | None = None, rng=None, min_n: int | None = None) -> float:
    """Frenzel & Pompe (2007) kNN estimator of I(X;Y|Z) in nats (copula-transformed data)."""
    k = k or CONFIG["ksg_k"]
    min_n = min_n or CONFIG["min_valid"]
    rng = rng if rng is not None else np.random.default_rng(0)
    parts, joint = _prepare([x, y, z], rng)
    n = joint.shape[0]
    if n < min_n:
        return np.nan
    xs, ys, zs = parts
    eps = _kth_neighbour_dist(joint, k)
    nxz = _count_strictly_within(np.hstack([xs, zs]), eps)
    nyz = _count_strictly_within(np.hstack([ys, zs]), eps)
    nz = _count_strictly_within(zs, eps)
    return float(digamma(k) - np.mean(digamma(nxz + 1) + digamma(nyz + 1) - digamma(nz + 1)))


def info_coefficient(mi) -> np.ndarray:
    """Linfoot's informational coefficient of correlation r_I = sqrt(1 - exp(-2 MI)).

    Equals |Pearson r| for bivariate Gaussian data, so MI becomes comparable to correlation.
    """
    mi = np.clip(np.asarray(mi, dtype=np.float64), 0, None)
    return np.sqrt(1.0 - np.exp(-2.0 * mi))


def circular_shift(y: np.ndarray, rng, min_shift: int = 12, step: int = 1) -> np.ndarray:
    """Circularly shift a series along its last axis by a random offset.

    Keeps the full autocorrelation structure and marginal distribution of y while
    destroying its alignment with any other series. `step=12` restricts shifts to
    whole years, preserving the seasonal phase (null = 'only shared seasonality').
    """
    n = y.shape[-1]
    shifts = np.arange(min_shift, n - min_shift + 1)
    shifts = shifts[shifts % step == 0]
    return np.roll(y, int(rng.choice(shifts)), axis=-1)


def lag_matrix(x: np.ndarray, lags) -> np.ndarray:
    """(…, T) -> (…, T - maxlag, len(lags)); row r is time t = maxlag + r, column j = x[t - lags[j]]."""
    lags = list(lags)
    maxlag = max(lags)
    T = x.shape[-1]
    return np.stack([x[..., maxlag - l: T - l] for l in lags], axis=-1)


def target_vec(x: np.ndarray, maxlag: int) -> np.ndarray:
    return x[..., maxlag:]


# ── Batched nested OLS F-test (Granger causality) ────────────────────────────
def _rss(y0: np.ndarray, X0: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    P = X0.shape[2]
    XtX = np.einsum("nrp,nrq->npq", X0, X0) + ridge * np.eye(P)
    Xty = np.einsum("nrp,nr->np", X0, y0)
    beta = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    resid = y0 - np.einsum("nrp,np->nr", X0, beta)
    return (resid ** 2).sum(1)


def nested_ols_test(y: np.ndarray, X_restricted: np.ndarray, X_extra: np.ndarray, min_df: int = 20) -> dict:
    """Per-row nested OLS comparison (intercept added to both models).

    y: (n, R); X_restricted: (n, R, pr); X_extra: (n, R, pe). Rows (time steps) with any NaN are
    dropped per pixel (zero weight). Returns F, p (F-test), partial R^2 of the extra regressors and
    the Gaussian transfer entropy 0.5*ln(RSS_r / RSS_u) in nats (= Granger statistic / 2).
    `te_gauss_adj` uses unbiased residual variances, 0.5*ln[(RSS_r/(n-p_r)) / (RSS_u/(n-p_u))]:
    its expectation is ~0 when the extra regressors carry no information (no in-sample optimism),
    so it can be negative; use it for effect sizes and budgets, and `te_gauss` only for comparisons
    with kNN estimates that carry the same kind of bias.
    """
    n, R = y.shape
    Xr = np.concatenate([np.ones((n, R, 1)), X_restricted], axis=2)
    Xu = np.concatenate([Xr, X_extra], axis=2)
    w = np.isfinite(y) & np.all(np.isfinite(Xu), axis=2)
    y0 = np.where(w, y, 0.0)
    Xu0 = np.where(w[..., None], Xu, 0.0)
    Xr0 = Xu0[..., :Xr.shape[2]]
    rss_r = _rss(y0, Xr0)
    rss_u = _rss(y0, Xu0)
    n_eff = w.sum(1)
    q = Xu.shape[2] - Xr.shape[2]
    df2 = n_eff - Xu.shape[2]
    with np.errstate(invalid="ignore", divide="ignore"):
        F = ((rss_r - rss_u) / q) / (rss_u / df2)
        p = stats.f.sf(F, q, df2)
        pr2 = (rss_r - rss_u) / rss_r
        te = 0.5 * np.log(rss_r / rss_u)
        te_adj = 0.5 * np.log((rss_r / (n_eff - Xr.shape[2])) / (rss_u / df2))
    bad = (df2 < min_df) | ~np.isfinite(F)
    for a in (F, p, pr2, te, te_adj):
        a[bad] = np.nan
    return {"F": F, "p": p, "partial_r2": pr2, "te_gauss": te, "te_gauss_adj": te_adj,
            "n_eff": n_eff, "rss_r": rss_r, "rss_u": rss_u}


# ── Multiple testing / uncertainty ───────────────────────────────────────────
def bh_fdr(p, q: float | None = None) -> np.ndarray:
    """Benjamini-Hochberg: boolean array of rejected hypotheses (NaNs never rejected)."""
    q = q or CONFIG["fdr_q"]
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros(p.shape, dtype=bool)
    ok = np.isfinite(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return out
    order = np.argsort(pv)
    below = pv[order] <= q * np.arange(1, m + 1) / m
    if below.any():
        kmax = np.max(np.where(below)[0])
        rej = np.zeros(m, dtype=bool)
        rej[order[:kmax + 1]] = True
        out[ok] = rej
    return out


def bootstrap_ci(values, stat=np.median, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0,
                 max_n: int = 50_000):
    """Percentile bootstrap CI of `stat` over independent units (pixels)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    if v.size > max_n:
        v = rng.choice(v, max_n, replace=False)
    boots = np.array([stat(rng.choice(v, v.size, replace=True)) for _ in range(n_boot)])
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def surrogate_pvalue(obs: float, surr) -> float:
    surr = np.asarray(surr, dtype=np.float64)
    surr = surr[np.isfinite(surr)]
    if not np.isfinite(obs) or surr.size == 0:
        return np.nan
    return float((1 + np.sum(surr >= obs)) / (1 + surr.size))


def check_surrogates(n_surr: int | None = None, alpha: float = 0.05) -> None:
    n_surr = n_surr or CONFIG["n_surrogates"]
    if 1.0 / (n_surr + 1) > alpha + 1e-12:
        warnings.warn(f"n_surrogates={n_surr}: smallest attainable surrogate p-value is {1 / (n_surr + 1):.3f} > alpha={alpha}; "
                      f"significance fractions will be 0. Use >= {int(np.ceil(1 / alpha)) - 1} surrogates.")


def fraction_significant(pvals, alpha: float = 0.05) -> dict:
    """Share of pixels with p <= alpha and a one-sided binomial test against the null rate alpha."""
    p = np.asarray(pvals, dtype=np.float64)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return {"n": 0, "frac_sig": np.nan, "binom_p": np.nan}
    k = int(np.sum(p <= alpha + 1e-12))
    return {"n": int(p.size), "frac_sig": k / p.size,
            "binom_p": float(stats.binomtest(k, p.size, alpha, alternative="greater").pvalue)}


# ── Grid / raster helpers (same convention as ConvLSTM-V4.ipynb Section 2) ───
def build_grid(lat: np.ndarray, lon: np.ndarray, decimals: int | None = None) -> dict:
    decimals = decimals or CONFIG["grid_decimals"]
    lat_r = np.round(lat, decimals)
    lon_r = np.round(lon, decimals)
    ulat_asc = np.unique(lat_r)
    ulon = np.unique(lon_r)
    H, W = ulat_asc.size, ulon.size
    rows = (H - 1) - np.searchsorted(ulat_asc, lat_r)     # row 0 = northernmost
    cols = np.searchsorted(ulon, lon_r)                   # col 0 = westernmost
    valid = np.zeros((H, W), dtype=bool)
    valid[rows, cols] = True
    return {"rows": rows.astype(np.int64), "cols": cols.astype(np.int64),
            "grid_lats": ulat_asc[::-1].copy(), "grid_lons": ulon, "valid_mask": valid}


def grid_spacing_km(grid: dict) -> tuple:
    lats, lons = np.sort(grid["grid_lats"]), grid["grid_lons"]
    dlat = float(np.median(np.diff(lats))) if lats.size > 1 else np.nan
    dlon = float(np.median(np.diff(lons))) if lons.size > 1 else np.nan
    mean_lat = float(np.mean(lats))
    return 111.32 * dlat, 111.32 * dlon * np.cos(np.deg2rad(mean_lat))


def to_raster(values: np.ndarray, grid: dict, fill=np.nan) -> np.ndarray:
    H, W = grid["valid_mask"].shape
    r = np.full((H, W), fill, dtype=np.float64)
    r[grid["rows"], grid["cols"]] = values
    return r


def neighbour_mean(field: np.ndarray, valid_mask: np.ndarray, radius: int) -> np.ndarray:
    """Mean of valid, finite cells in the (2r+1)x(2r+1) window, excluding the centre cell."""
    valid = valid_mask & np.isfinite(field)
    f = np.where(valid, field, 0.0)
    size = 2 * radius + 1
    area = float(size * size)
    s = uniform_filter(f, size=size, mode="constant", cval=0.0) * area - f
    c = uniform_filter(valid.astype(np.float64), size=size, mode="constant", cval=0.0) * area - valid
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / c
    out[c < 0.5] = np.nan
    return out


def morans_i_at_lag(field: np.ndarray, valid_mask: np.ndarray, d: int) -> float:
    """Moran's I using pairs of cells separated by d grid steps along 4 directions (E, S, SE, SW)."""
    valid = valid_mask & np.isfinite(field)
    if valid.sum() < 3:
        return np.nan
    z = np.where(valid, field - field[valid].mean(), 0.0)
    H, W = z.shape
    num, wsum = 0.0, 0
    for dy, dx in [(0, d), (d, 0), (d, d), (d, -d)]:
        r0, r1 = max(0, -dy), H - max(0, dy)
        c0, c1 = max(0, -dx), W - max(0, dx)
        if r1 <= r0 or c1 <= c0:
            continue
        src, dst = z[r0:r1, c0:c1], z[r0 + dy:r1 + dy, c0 + dx:c1 + dx]
        m = valid[r0:r1, c0:c1] & valid[r0 + dy:r1 + dy, c0 + dx:c1 + dx]
        num += float(np.sum(src[m] * dst[m]))
        wsum += int(m.sum())
    if wsum == 0:
        return np.nan
    n = valid.sum()
    return float((n / wsum) * (num / np.sum(z[valid] ** 2)))


# ── Plotting / persistence ───────────────────────────────────────────────────
def plot_map(ax, values: np.ndarray, grid: dict, title: str = "", cmap: str = "viridis",
             vmin=None, vmax=None, diverging: bool = False, label: str = ""):
    """Raster map of a per-pixel array (N,) using the reconstructed grid."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    r = to_raster(values, grid)
    finite = r[np.isfinite(r)]
    norm = None
    if diverging and finite.size:
        lim = float(np.nanpercentile(np.abs(finite), 98)) or 1.0
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
        vmin = vmax = None
    elif finite.size:
        vmin = float(np.nanpercentile(finite, 2)) if vmin is None else vmin
        vmax = float(np.nanpercentile(finite, 98)) if vmax is None else vmax
    extent = [grid["grid_lons"].min(), grid["grid_lons"].max(), grid["grid_lats"].min(), grid["grid_lats"].max()]
    im = ax.imshow(np.ma.masked_invalid(r), extent=extent, origin="upper", cmap=cmap,
                   vmin=vmin, vmax=vmax, norm=norm, interpolation="nearest", aspect="equal")
    north, steppe = CONFIG["zone_thresholds"]
    for y in (north, steppe):
        ax.axhline(y, color="#444444", lw=0.7, ls="--")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.colorbar(im, ax=ax, shrink=0.75, label=label)
    return im


def savefig(fig, path: Path, dpi: int = 200):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  saved -> {path}")


def save_json(obj, path: Path):
    def _default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)
    print(f"  saved -> {path}")


def zone_table(values: np.ndarray, zones: np.ndarray, name: str = "value") -> pd.DataFrame:
    """Median / IQR / mean of a per-pixel array per zone (+ 'All')."""
    rows = []
    for z in ZONE_ORDER + ["All"]:
        v = values if z == "All" else values[zones == z]
        v = v[np.isfinite(v)]
        if v.size == 0:
            rows.append({"zone": z, "n": 0})
            continue
        rows.append({"zone": z, "n": v.size, f"{name}_median": np.median(v),
                     f"{name}_q25": np.quantile(v, 0.25), f"{name}_q75": np.quantile(v, 0.75),
                     f"{name}_mean": v.mean()})
    return pd.DataFrame(rows)
