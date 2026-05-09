"""D1–D4: Time-series + causal helpers.

Provides:
  - stationarity_panel        : ADF + KPSS table for a list of series.
  - cross_correlation_matrix  : lag-lead Pearson correlation between text-derived
                                series and the market spread.
  - granger_matrix            : F-stat heatmap with bootstrap p-values.
  - fit_var                   : 4-var VAR with AIC/BIC selection + IRF helpers.

All functions take pre-aligned daily DataFrames (no internal date logic).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, grangercausalitytests
from statsmodels.tsa.api import VAR

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def stationarity_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """ADF + KPSS for each numeric column. Returns one row per series."""
    rows = []
    for col in panel.select_dtypes(include=[np.number]).columns:
        s = panel[col].dropna()
        if len(s) < 30 or s.std() == 0:
            rows.append({"series": col, "adf_stat": np.nan, "adf_p": np.nan,
                         "kpss_stat": np.nan, "kpss_p": np.nan,
                         "n": len(s), "verdict": "skip"})
            continue
        try:
            adf_stat, adf_p, *_ = adfuller(s, autolag="AIC")
        except Exception:
            adf_stat, adf_p = np.nan, np.nan
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
        except Exception:
            kpss_stat, kpss_p = np.nan, np.nan
        if pd.notna(adf_p) and pd.notna(kpss_p):
            if adf_p < 0.05 and kpss_p > 0.05:
                verdict = "stationary"
            elif adf_p > 0.1 and kpss_p < 0.05:
                verdict = "unit_root"
            else:
                verdict = "ambiguous"
        else:
            verdict = "n/a"
        rows.append({"series": col, "adf_stat": adf_stat, "adf_p": adf_p,
                     "kpss_stat": kpss_stat, "kpss_p": kpss_p,
                     "n": len(s), "verdict": verdict})
    return pd.DataFrame(rows)


def cross_correlation_matrix(text_panel: pd.DataFrame, market: pd.Series,
                              lags: range = range(-7, 8)) -> pd.DataFrame:
    """Pearson r between each text col (lagged) and the market series at t=0.
    Negative lag means text leads market (text(t-k) -> market(t))."""
    out = {}
    market = market.dropna()
    for col in text_panel.columns:
        s = text_panel[col]
        for lag in lags:
            shifted = s.shift(lag)
            common = pd.concat([shifted, market], axis=1, join="inner").dropna()
            if len(common) < 20:
                out[(col, lag)] = np.nan
            else:
                r = np.corrcoef(common.iloc[:, 0], common.iloc[:, 1])[0, 1]
                out[(col, lag)] = r
    s = pd.Series(out).unstack(level=1)
    s.index.name = "series"
    return s


def granger_matrix(panel: pd.DataFrame, target: str, candidates: list[str],
                   max_lag: int = 7) -> pd.DataFrame:
    """For each candidate, test Granger-causes-target at lags {1,3,5,7}."""
    rows = []
    for c in candidates:
        sub = panel[[target, c]].dropna()
        if len(sub) < 30:
            for lag in (1, 3, 5, 7):
                rows.append({"cause": c, "lag": lag, "F": np.nan, "p": np.nan})
            continue
        try:
            res = grangercausalitytests(sub[[target, c]], maxlag=max_lag, verbose=False)
        except Exception:
            for lag in (1, 3, 5, 7):
                rows.append({"cause": c, "lag": lag, "F": np.nan, "p": np.nan})
            continue
        for lag in (1, 3, 5, 7):
            if lag in res:
                F = res[lag][0]["ssr_ftest"][0]
                p = res[lag][0]["ssr_ftest"][1]
            else:
                F, p = np.nan, np.nan
            rows.append({"cause": c, "lag": lag, "F": F, "p": p})
    return pd.DataFrame(rows)


def _block_bootstrap_index(n: int, block_size: int, rng) -> np.ndarray:
    """Stationary block-bootstrap index sampler. Picks ⌈n/block⌉ random
    starting points and concatenates blocks of `block_size`. Wraps the panel
    so we can resample contiguous chunks while preserving short-range
    autocorrelation (essential for time-series significance testing)."""
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, size=n_blocks)
    idx = np.concatenate([np.arange(s, s + block_size) % n for s in starts])
    return idx[:n]


def granger_bootstrap_p(panel: pd.DataFrame, target: str, candidates: list[str],
                        lags: tuple[int, ...] = (1, 3, 5, 7),
                        n_boot: int = 1000, block_size: int = 7,
                        seed: int = 20260507) -> pd.DataFrame:
    """Block-bootstrap p-values for Granger F-stats. Resamples (target, cause)
    jointly in 7-day blocks under H0 (no causal relationship) by independently
    re-shuffling the cause series with block-bootstrap, then re-estimates F.
    Bootstrap p = fraction of resampled F >= observed F.

    Block size = 7 days preserves weekly autocorrelation typical of news
    cycles. n_boot = 1000 gives ~3pp precision on tail probabilities.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for c in candidates:
        sub = panel[[target, c]].dropna().reset_index(drop=True)
        n = len(sub)
        if n < 30:
            for lag in lags:
                rows.append({"cause": c, "lag": lag, "F_obs": np.nan,
                             "p_boot": np.nan})
            continue
        # Observed F-stats
        try:
            res = grangercausalitytests(sub[[target, c]].values, maxlag=max(lags),
                                         verbose=False)
            F_obs = {lag: res[lag][0]["ssr_ftest"][0] for lag in lags if lag in res}
        except Exception:
            for lag in lags:
                rows.append({"cause": c, "lag": lag, "F_obs": np.nan,
                             "p_boot": np.nan})
            continue
        # Bootstrap under H0: shuffle the cause series in blocks while keeping
        # target intact. This breaks the directional causal link but preserves
        # autocorrelation in both series independently.
        F_null = {lag: [] for lag in lags}
        target_arr = sub[target].values
        cause_arr = sub[c].values
        for _ in range(n_boot):
            idx = _block_bootstrap_index(n, block_size, rng)
            shuffled_cause = cause_arr[idx]
            df_b = pd.DataFrame({target: target_arr, c: shuffled_cause})
            try:
                res_b = grangercausalitytests(df_b[[target, c]].values,
                                                maxlag=max(lags), verbose=False)
                for lag in lags:
                    if lag in res_b:
                        F_null[lag].append(res_b[lag][0]["ssr_ftest"][0])
            except Exception:
                continue
        for lag in lags:
            obs = F_obs.get(lag, np.nan)
            null = np.array(F_null[lag])
            if len(null) == 0 or np.isnan(obs):
                p_boot = np.nan
            else:
                p_boot = float((null >= obs).mean())
            rows.append({"cause": c, "lag": lag,
                         "F_obs": round(float(obs), 3) if not np.isnan(obs) else np.nan,
                         "p_boot": round(p_boot, 4) if not np.isnan(p_boot) else np.nan})
    return pd.DataFrame(rows)


def bonferroni_adjust(p_series: pd.Series, n_tests: int | None = None) -> pd.Series:
    """Bonferroni-adjusted p-values (cap at 1.0). Default n_tests = len(p_series)."""
    if n_tests is None:
        n_tests = p_series.notna().sum()
    return (p_series * n_tests).clip(upper=1.0)


@dataclass
class VARResult:
    model: object
    fit: object
    lag_order: int
    irf: object


def fit_var(panel: pd.DataFrame, max_lag: int = 7,
            criterion: str = "aic") -> VARResult:
    panel = panel.dropna()
    model = VAR(panel)
    sel = model.select_order(maxlags=max_lag)
    order = max(1, getattr(sel, criterion) or 1)
    fit = model.fit(order)
    irf = fit.irf(periods=10)
    return VARResult(model=model, fit=fit, lag_order=order, irf=irf)
