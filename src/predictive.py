"""E1–E5: Walk-forward predictive model for next-day spread direction.

Targets:
  y_dir   = sign(spread[t+1] - spread[t])       binary (+1/-1)
  y_mag   = spread[t+1] - spread[t]             continuous
  y_5d    = spread[t+5] - spread[t]             5-day cumulative move

Features:
  - per-source daily sentiment indices (sentiment_daily.csv)
  - daily news volume per source (n_docs)
  - populism / threat indices (frame_dict)
  - dominant topic prevalence (topics_doc.csv aggregated by date)
  - day-of-week, days-to-election
  - lagged spread (1, 3, 7 day lags)

Models (in complexity order):
  - tfidf_logreg       text-only TF-IDF -> Logistic Regression
  - sent_xgb           sentiment+volume -> XGBoost
  - full_xgb_shap      full feature stack -> XGBoost + SHAP

Walk-forward: train [start, t], predict t+1, refit weekly. Reports rolling
accuracy, log-loss, Brier, and information ratio vs buy-and-hold.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

warnings.filterwarnings("ignore", category=FutureWarning)


def build_panel(
    pm_wide: pd.DataFrame,
    sent_daily: pd.DataFrame,
    frame_daily: pd.DataFrame | None = None,
    topics_doc: pd.DataFrame | None = None,
    corpus: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Construct one-row-per-day modelling panel."""
    pm = pm_wide.copy()
    pm["date"] = pd.to_datetime(pm["date"])
    pm = pm.sort_values("date").set_index("date")
    pm["spread"] = pm["fidesz_tisza_spread"]
    pm["spread_ret_1d"] = pm["spread"].diff(1)
    pm["spread_ret_3d"] = pm["spread"].diff(3)
    pm["spread_ret_7d"] = pm["spread"].diff(7)

    sd = sent_daily.copy()
    sd["date"] = pd.to_datetime(sd["date"])
    overall = sd[sd["aspect"] == "overall"].pivot(
        index="date", columns="source", values="score"
    ).add_prefix("sent_")
    vol = sd[sd["aspect"] == "overall"].pivot(
        index="date", columns="source", values="n_docs"
    ).add_prefix("vol_").fillna(0)

    panel = pm.join(overall, how="left").join(vol, how="left")

    if frame_daily is not None:
        fd = frame_daily.copy()
        fd["date"] = pd.to_datetime(fd["date"])
        panel = panel.join(fd.set_index("date"), how="left")

    panel["dow"] = panel.index.dayofweek
    election = pd.Timestamp("2026-04-12")
    panel["days_to_election"] = (election - panel.index).days

    panel["y_dir_1d"] = np.sign(panel["spread"].shift(-1) - panel["spread"])
    panel["y_mag_1d"] = panel["spread"].shift(-1) - panel["spread"]
    panel["y_5d"] = panel["spread"].shift(-5) - panel["spread"]
    return panel.reset_index()


def walk_forward_logit(panel: pd.DataFrame, feature_cols: list[str],
                       refit_every_days: int = 7) -> dict:
    df = panel.dropna(subset=feature_cols + ["y_dir_1d"]).copy()
    df = df[df["y_dir_1d"] != 0].reset_index(drop=True)
    if len(df) < 60:
        return {"error": f"too few rows: {len(df)}"}
    init_n = max(40, len(df) // 4)
    preds, probs, ys, dates = [], [], [], []
    last_fit_idx = -1
    model = None
    for i in range(init_n, len(df)):
        if last_fit_idx < 0 or (i - last_fit_idx) >= refit_every_days:
            train = df.iloc[:i]
            X = train[feature_cols].values
            y = (train["y_dir_1d"] > 0).astype(int).values
            if y.sum() in (0, len(y)):
                continue
            model = LogisticRegression(max_iter=200, C=0.5)
            model.fit(X, y)
            last_fit_idx = i
        Xi = df.iloc[i][feature_cols].values.reshape(1, -1)
        p = float(model.predict_proba(Xi)[0, 1])
        probs.append(p)
        preds.append(int(p > 0.5))
        ys.append(int(df.iloc[i]["y_dir_1d"] > 0))
        dates.append(df.iloc[i]["date"])
    if not preds:
        return {"error": "no predictions"}
    ys_a = np.array(ys)
    probs_a = np.clip(np.array(probs), 1e-6, 1 - 1e-6)
    preds_a = np.array(preds)
    return {
        "n": len(preds),
        "acc": float(accuracy_score(ys_a, preds_a)),
        "logloss": float(log_loss(ys_a, probs_a, labels=[0, 1])),
        "brier": float(brier_score_loss(ys_a, probs_a)),
        "preds": preds_a, "probs": probs_a, "ys": ys_a, "dates": dates,
    }


def add_election_interactions(panel: pd.DataFrame,
                              source_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Add `<col> * days_to_election` interaction features for each col in
    source_cols. Captures the idea that sentiment / framing matters more as
    the election approaches (campaign-end heterogeneity).

    Returns (panel_with_interactions, list_of_new_col_names).
    """
    panel = panel.copy()
    new_cols = []
    if "days_to_election" not in panel.columns:
        return panel, new_cols
    dte = panel["days_to_election"]
    # Normalize so coefficients are interpretable: 1.0 at 100 days out
    dte_norm = dte / 100.0
    for c in source_cols:
        if c not in panel.columns:
            continue
        new_col = f"{c}_x_dte"
        panel[new_col] = panel[c] * dte_norm
        new_cols.append(new_col)
    return panel, new_cols


def naive_baselines(panel: pd.DataFrame, init_n_min: int = 40) -> list[dict]:
    """Compute naive baseline scores on the same out-of-sample window the
    walk-forward models use. Lets the paper say 'beats momentum by Xpp', not
    just 'beats coin-flip'.

    Baselines:
      - momentum     : predict same direction as previous day
      - mean_revert  : predict opposite of previous day
      - majority     : predict whichever direction was more common in training
      - toward_zero  : predict spread will move toward zero (Tisza-side
                       convergence given the actual outcome)
    """
    df = panel.dropna(subset=["y_dir_1d"]).copy()
    df = df[df["y_dir_1d"] != 0].reset_index(drop=True)
    if len(df) < 60:
        return [{"model": "baselines", "error": f"too few rows: {len(df)}"}]
    init_n = max(init_n_min, len(df) // 4)

    test = df.iloc[init_n:].copy()
    train = df.iloc[:init_n]
    ys = (test["y_dir_1d"] > 0).astype(int).values

    # momentum: previous day's direction
    prev_dir = (df["y_dir_1d"].shift(1) > 0).astype(int).iloc[init_n:].values
    # mean-revert: opposite of previous day
    mean_rev = 1 - prev_dir
    # majority: most common direction in training
    maj = int((train["y_dir_1d"] > 0).mean() > 0.5)
    majority = np.full(len(test), maj)
    # toward-zero: spread > 0 means predict down (toward 0); spread < 0 predict up
    toward_zero = (test["spread"] < 0).astype(int).values

    rows = []
    for name, preds in [
        ("baseline_momentum", prev_dir),
        ("baseline_mean_revert", mean_rev),
        ("baseline_majority", majority),
        ("baseline_toward_zero", toward_zero),
    ]:
        # Use 0.5 ± 0.4 as a soft prob proxy so Brier is comparable to the
        # logit/xgb models (which output continuous probs)
        probs = np.where(preds == 1, 0.55, 0.45)
        rows.append({
            "model": name, "n_pred": len(preds),
            "acc": round(float(accuracy_score(ys, preds)), 3),
            "logloss": round(float(log_loss(ys, np.clip(probs, 1e-6, 1 - 1e-6),
                                              labels=[0, 1])), 3),
            "brier": round(float(brier_score_loss(ys, probs)), 3),
        })
    return rows


def walk_forward_xgb(panel: pd.DataFrame, feature_cols: list[str],
                     refit_every_days: int = 7) -> dict:
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return {"error": "xgboost not installed"}
    df = panel.dropna(subset=feature_cols + ["y_dir_1d"]).copy()
    df = df[df["y_dir_1d"] != 0].reset_index(drop=True)
    if len(df) < 60:
        return {"error": f"too few rows: {len(df)}"}
    init_n = max(40, len(df) // 4)
    preds, probs, ys, dates = [], [], [], []
    last_fit_idx = -1
    model = None
    for i in range(init_n, len(df)):
        if last_fit_idx < 0 or (i - last_fit_idx) >= refit_every_days:
            train = df.iloc[:i]
            X = train[feature_cols].values
            y = (train["y_dir_1d"] > 0).astype(int).values
            if y.sum() in (0, len(y)):
                continue
            model = XGBClassifier(n_estimators=200, max_depth=4,
                                  learning_rate=0.05, random_state=20260507,
                                  use_label_encoder=False, eval_metric="logloss",
                                  verbosity=0)
            model.fit(X, y)
            last_fit_idx = i
        Xi = df.iloc[i][feature_cols].values.reshape(1, -1)
        p = float(model.predict_proba(Xi)[0, 1])
        probs.append(p)
        preds.append(int(p > 0.5))
        ys.append(int(df.iloc[i]["y_dir_1d"] > 0))
        dates.append(df.iloc[i]["date"])
    if not preds:
        return {"error": "no predictions"}
    return {
        "n": len(preds),
        "acc": float(accuracy_score(ys, preds)),
        "logloss": float(log_loss(ys, probs, labels=[0, 1])),
        "brier": float(brier_score_loss(ys, probs)),
        "preds": np.array(preds), "probs": np.array(probs),
        "ys": np.array(ys), "dates": dates,
    }
