"""Per-aspect lead-time analysis using ABSA daily indices.

Replaces the doc-level polarity → P(Tisza) mapping with a per-aspect mapping:
  - score_tisza_mp positive → pro-Tisza framing of Tisza/MP
  - score_fidesz_orban negative → anti-Fidesz framing of Fidesz/Orbán

The "pro-Tisza framing" composite per source-day:
    p_tisza_aspect = sigmoid_z( z(score_tisza_mp) - z(score_fidesz_orban) )
(positive on Tisza minus positive on Fidesz, both z-scored within source).

Outputs:
  tables/T_leadtime_aspect.csv  — directional cross + level cross per source per aspect
  tables/T_aspect_means.csv     — per-source per-aspect means (the headline H3 table)
  figures/fig11_aspect_leadtime.png/svg — per-aspect lead-time chart
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration import lead_time_directional_cross, lead_time_first_cross
from src.paths import DATA_CLEAN, ELECTION_DATE, FIGURES, TABLES


def _zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std() if s.std() > 0 else 1.0)


def _sigmoid(z: pd.Series) -> pd.Series:
    return 1.0 / (1.0 + np.exp(-z))


def main():
    sd = pd.read_csv(DATA_CLEAN / "sentiment_daily.csv")
    sd["date"] = pd.to_datetime(sd["date"])

    sources = ["kormanyinfo", "lazarinfo", "magyar_peter", "origo", "telex"]
    aspects = ["fidesz_orban", "tisza_mp"]

    # 1. Per-source per-aspect mean (the headline H3 table)
    means_rows = []
    for src in sources:
        for asp in aspects:
            sub = sd[(sd["source"] == src) & (sd["aspect"] == asp)]
            n_real = (sub["n_docs"] > 0).sum()
            means_rows.append({
                "source": src,
                "aspect": asp,
                "mean_score": round(float(sub["score"].mean()), 3),
                "median_score": round(float(sub["score"].median()), 3),
                "days_with_data": int(n_real),
            })
    means = pd.DataFrame(means_rows)
    means.to_csv(TABLES / "T_aspect_means.csv", index=False,
                 quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    print("\n=== T_aspect_means.csv ===")
    print(means.pivot(index="source", columns="aspect",
                      values="mean_score").round(3))

    # 2. Per-aspect lead-time: when did P(Tisza) cross 60% under each aspect-based mapping?
    p_tisza_records = {}
    for src in sources:
        sub = sd[sd["source"] == src].pivot(index="date", columns="aspect",
                                             values="score").sort_index()
        if "tisza_mp" not in sub.columns or "fidesz_orban" not in sub.columns:
            continue
        # Composite: z-score within source, then take diff (tisza_mp - fidesz_orban)
        z_tm = _zscore(sub["tisza_mp"])
        z_fo = _zscore(sub["fidesz_orban"])
        composite = z_tm - z_fo
        p_tisza_records[src] = _sigmoid(composite)

    lt_rows = []
    for src, p_tisza in p_tisza_records.items():
        # Smooth + cross detection
        direct = lead_time_directional_cross(
            p_tisza, threshold=0.6, baseline_days=14, smoothing_window=7,
        )
        level = lead_time_first_cross(
            p_tisza, p_tisza.index.to_series(), threshold=0.6,
        )
        lt_rows.append({
            "source": src,
            "baseline_p_tisza": direct.get("baseline_mean"),
            "directional_regime": direct.get("regime"),
            "directional_first_date": direct.get("first_date"),
            "directional_days_before": direct.get("days_before"),
            "level_first_date": level.get("first_date"),
            "level_days_before": level.get("days_before"),
        })
    lt = pd.DataFrame(lt_rows)
    lt.to_csv(TABLES / "T_leadtime_aspect.csv", index=False,
              quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    print("\n=== T_leadtime_aspect.csv (per-aspect, ABSA-derived) ===")
    print(lt.to_string(index=False))

    # 3. Figure: per-aspect P(Tisza) across all sources
    fig, ax = plt.subplots(figsize=(13, 5))
    colors = {"kormanyinfo": "#d62728", "lazarinfo": "#ff7f0e",
              "magyar_peter": "#9467bd", "origo": "#1f77b4", "telex": "#2ca02c"}
    for src, p_tisza in p_tisza_records.items():
        smooth = p_tisza.rolling(7, min_periods=3).mean()
        ax.plot(smooth.index, smooth, label=src, color=colors.get(src, "gray"),
                linewidth=1.6, alpha=0.9)
    ax.axhline(0.6, color="red", linestyle="--", alpha=0.5, label="60% threshold")
    ax.axvline(pd.Timestamp(ELECTION_DATE), color="red", linestyle="--", alpha=0.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(eventual winner = Tisza), aspect-derived (7-day MA)")
    ax.set_title("Fig 11 — Aspect-based lead-time: when did each source's "
                 "(z[tisza_mp] − z[fidesz_orban]) lean pro-Tisza?")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_aspect_leadtime.png", dpi=150)
    fig.savefig(FIGURES / "fig11_aspect_leadtime.svg")
    plt.close(fig)
    print(f"\nwrote figures/fig11_aspect_leadtime.png + .svg")


if __name__ == "__main__":
    main()
