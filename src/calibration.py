"""F1–F4: Election ground-truth calibration + post-mortem.

The 2026-04-12 election resolved with Magyar Péter's Tisza Party winning
(Polymarket spread converged to ~-99 cents on April 11–12, implying P(Tisza) ≈ 99%).
Realised path: y_true = 0 (Tisza wins) for every t in [campaign_start, election].

Functions:
  realised_path           : daily ground-truth label given the announced winner.
  brier_by_week           : Brier score of market spread vs realised path, by week.
  counterfactual_ensemble : Ridge-blend [market_prob, sentiment_prob_E] on first
                            70%, evaluate on last 30%.
  lead_time_chart         : when did each signal first cross 60% in favor of
                            the eventual winner?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss


def realised_path(dates: pd.Series, fidesz_won: bool = False) -> pd.Series:
    """Daily realised P(Fidesz wins)."""
    return pd.Series(np.full(len(dates), 1.0 if fidesz_won else 0.0),
                     index=dates.index)


def market_to_fidesz_prob(spread: pd.Series) -> pd.Series:
    """Map fidesz_tisza_spread (cents in [-100, 100]) onto P(Fidesz)."""
    return ((spread / 100.0) + 1.0) / 2.0


def brier_by_week(market_prob: pd.Series, realised: pd.Series,
                  date: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"date": pd.to_datetime(date), "p": market_prob,
                       "y": realised})
    df = df.dropna()
    df["iso_week"] = df["date"].dt.strftime("%G-W%V")
    rows = []
    for wk, sub in df.groupby("iso_week", sort=True):
        if len(sub) == 0:
            continue
        try:
            b = brier_score_loss(sub["y"].astype(int).values,
                                 sub["p"].clip(0, 1).values)
        except ValueError:
            sse = ((sub["p"] - sub["y"]) ** 2).mean()
            b = float(sse)
        rows.append({"iso_week": wk, "n": len(sub), "brier": b,
                     "mean_p": sub["p"].mean()})
    return pd.DataFrame(rows)


def counterfactual_ensemble(market_prob: pd.Series, sentiment_prob: pd.Series,
                            realised: pd.Series, train_frac: float = 0.7) -> dict:
    df = pd.DataFrame({"m": market_prob, "s": sentiment_prob,
                       "y": realised}).dropna()
    if len(df) < 30:
        return {"error": f"too few rows: {len(df)}"}
    cut = int(len(df) * train_frac)
    train, test = df.iloc[:cut], df.iloc[cut:]
    ridge = Ridge(alpha=1.0)
    ridge.fit(train[["m", "s"]].values, train["y"].values)
    pred_train = ridge.predict(train[["m", "s"]].values).clip(0, 1)
    pred_test = ridge.predict(test[["m", "s"]].values).clip(0, 1)
    return {
        "weights": dict(zip(["m", "s"], ridge.coef_.tolist())),
        "intercept": float(ridge.intercept_),
        "brier_train_market": brier_score_loss(train["y"].astype(int),
                                                train["m"].clip(0, 1)),
        "brier_train_sent": brier_score_loss(train["y"].astype(int),
                                              train["s"].clip(0, 1)),
        "brier_train_ens":  brier_score_loss(train["y"].astype(int), pred_train),
        "brier_test_market": brier_score_loss(test["y"].astype(int),
                                               test["m"].clip(0, 1)),
        "brier_test_sent":  brier_score_loss(test["y"].astype(int),
                                              test["s"].clip(0, 1)),
        "brier_test_ens":   brier_score_loss(test["y"].astype(int), pred_test),
        "n_train": len(train), "n_test": len(test),
    }


def counterfactual_ensemble_bootstrap_ci(
    market_prob: pd.Series, sentiment_prob: pd.Series, realised: pd.Series,
    train_frac: float = 0.7, n_boot: int = 1000, seed: int = 20260507,
) -> dict:
    """Bootstrap CI on the counterfactual ensemble's test-window Brier.

    Resamples test rows with replacement n_boot times; reports 5th/50th/95th
    percentile of the test-window Brier difference (market alone − ensemble).
    Positive ΔBrier = ensemble improves calibration over market alone.
    """
    df = pd.DataFrame({"m": market_prob, "s": sentiment_prob,
                       "y": realised}).dropna()
    if len(df) < 30:
        return {"error": f"too few rows: {len(df)}"}
    cut = int(len(df) * train_frac)
    train, test = df.iloc[:cut], df.iloc[cut:]
    ridge = Ridge(alpha=1.0)
    ridge.fit(train[["m", "s"]].values, train["y"].values)
    pred_test = ridge.predict(test[["m", "s"]].values).clip(0, 1)
    market_test = test["m"].clip(0, 1).values
    y_test = test["y"].astype(int).values

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(test), size=len(test))
        b_market = brier_score_loss(y_test[idx], market_test[idx])
        b_ens = brier_score_loss(y_test[idx], pred_test[idx])
        diffs.append(b_market - b_ens)
    diffs = np.array(diffs)
    return {
        "n_test": int(len(test)),
        "brier_market_pt": round(float(brier_score_loss(y_test, market_test)), 4),
        "brier_ens_pt":    round(float(brier_score_loss(y_test, pred_test)), 4),
        "delta_brier_median": round(float(np.median(diffs)), 4),
        "delta_brier_ci_5":   round(float(np.percentile(diffs, 5)), 4),
        "delta_brier_ci_95":  round(float(np.percentile(diffs, 95)), 4),
        "p_ens_better": round(float((diffs > 0).mean()), 4),
        "weights": dict(zip(["m", "s"], ridge.coef_.tolist())),
        "intercept": float(ridge.intercept_),
    }


def lead_time_directional_cross(
    prob_series: pd.Series,
    threshold: float = 0.6,
    fidesz_won: bool = False,
    baseline_days: int = 14,
    smoothing_window: int = 7,
) -> dict:
    """When did the signal *flip* to the eventual-winner side?

    `prob_series` should be P(eventual_winner). The `fidesz_won` flag is now
    accepted only for back-compat; the threshold semantics are always
    "cross UP across `threshold`", because the caller is responsible for
    feeding in the probability of the side that actually won.

    Distinguishes "started on the winning side" (no real lead-time) from
    "moved to the winning side". A cross only counts if the smoothed series
    was on the OTHER side of the threshold for at least `baseline_days`
    immediately before the cross.

    Returns: {regime: 'always_winner' | 'crossed' | 'never_crossed',
              first_date, days_before, baseline_mean}.
    """
    s = prob_series.copy().astype(float)
    if smoothing_window > 1:
        s = s.rolling(smoothing_window, min_periods=1).mean()

    on_winner = (s >= threshold).fillna(False)

    baseline = s.head(baseline_days).dropna()
    if len(baseline) == 0:
        baseline_mean = float("nan")
        baseline_on_winner = False
    else:
        baseline_mean = float(baseline.mean())
        baseline_on_winner = baseline_mean >= threshold

    if baseline_on_winner:
        return {
            "regime": "always_winner",
            "first_date": str(s.index[0].date()) if hasattr(s.index[0], "date") else str(s.index[0]),
            "days_before": None,
            "baseline_mean": round(baseline_mean, 3),
        }

    after_baseline = on_winner.iloc[baseline_days:]
    if not after_baseline.any():
        return {
            "regime": "never_crossed",
            "first_date": None,
            "days_before": None,
            "baseline_mean": round(baseline_mean, 3),
        }

    label = after_baseline.idxmax()
    first_date = (
        pd.Timestamp(label) if (isinstance(label, pd.Timestamp) or hasattr(label, "year"))
        else pd.to_datetime(label)
    )
    election = pd.Timestamp("2026-04-12")
    return {
        "regime": "crossed",
        "first_date": str(first_date.date()),
        "days_before": int((election - first_date).days),
        "baseline_mean": round(baseline_mean, 3),
    }


def lead_time_first_cross(prob_series: pd.Series, date: pd.Series | None = None,
                          threshold: float = 0.6,
                          fidesz_won: bool = False) -> dict:
    """When did P(eventual winner) first exceed `threshold`?

    `prob_series` should be P(eventual_winner). `fidesz_won` accepted only for
    back-compat — the cross is always "first time s >= threshold".
    `prob_series` may be indexed by datetime (preferred) or by integer position;
    `date` is optional — if absent we read the date directly from the series
    index. Either way we return an ISO date string.
    """
    crossed = (prob_series >= threshold).fillna(False)
    if not crossed.any():
        return {"crossed": False, "first_date": None, "days_before": None}
    label = crossed.idxmax()
    if isinstance(label, (pd.Timestamp,)) or hasattr(label, "year"):
        first_date = pd.Timestamp(label)
    elif date is not None and isinstance(label, (int, np.integer)):
        first_date = pd.to_datetime(date.iloc[int(label)])
    else:
        first_date = pd.to_datetime(label)
    election = pd.Timestamp("2026-04-12")
    return {"crossed": True, "first_date": str(first_date.date()),
            "days_before": int((election - first_date).days)}
