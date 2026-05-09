"""D5 — frequentist Kalman-filter state-space replacement for the PyMC version.

Drops MCMC entirely. Strategy:
  1. Fit a univariate local-level model on the Polymarket spread (z-scored) via
     statsmodels.UnobservedComponents — gives a smoothed latent μ_t with a clean
     posterior mean + 90% CI from the Kalman smoother.
  2. For each per-source sentiment series y_{s,t}, OLS-regress on (1, μ_t) to
     extract α_s (intercept = source-specific bias), β_s (loading = how strongly
     source s tracks μ_t), and σ_s (RMSE = observation noise).
  3. Emit the same artifact set as the PyMC notebook so paper / appendix
     references don't break:
       figures/fig_d5_state_space.png + .svg
       tables/T_statespace_per_source.csv
       tables/T_statespace_summary.csv

This is the principled fallback the PyMC notebook docstring promised when chains
fail to mix. H2 evidence rests on Granger + VAR; this just gives the appendix
its diagnostic figure + per-source loadings without overstating precision.

Usage:  python -m src.state_space_kalman
"""
from __future__ import annotations

import csv
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.structural import UnobservedComponents

from src.paths import DATA_CLEAN, ELECTION_DATE, FIGURES, TABLES

warnings.filterwarnings("ignore")


def main():
    sd = pd.read_csv(DATA_CLEAN / "sentiment_daily.csv")
    sd["date"] = pd.to_datetime(sd["date"])
    pm = pd.read_csv(DATA_CLEAN / "polymarket_wide.csv")
    pm["date"] = pd.to_datetime(pm["date"])

    overall = (sd[sd["aspect"] == "overall"]
               .pivot(index="date", columns="source", values="score")
               .sort_index())
    spread_raw = pm.set_index("date")["fidesz_tisza_spread"]
    spread_z = (spread_raw - spread_raw.mean()) / spread_raw.std()
    spread_z = spread_z.reindex(overall.index).interpolate(limit=5)

    panel = overall.copy()
    panel["spread_z"] = spread_z
    panel = panel.dropna()
    T = len(panel)
    sources = [c for c in panel.columns if c != "spread_z"]
    print(f"panel: {panel.shape}  T={T}  sources={sources}")

    # 1. Fit local-level model (μ_t = μ_{t-1} + ε; spread_z = μ + η) on spread_z.
    mod = UnobservedComponents(panel["spread_z"].values, level="local level")
    res = mod.fit(disp=False)
    smoothed = res.smoother_results
    mu_post = smoothed.smoothed_state[0]
    mu_var = smoothed.smoothed_state_cov[0, 0]
    mu_lo = mu_post - 1.645 * np.sqrt(mu_var)
    mu_hi = mu_post + 1.645 * np.sqrt(mu_var)
    sigma_innov = np.sqrt(res.params[0])
    sigma_market = np.sqrt(res.params[1])
    print(f"Kalman fit: σ_innov={sigma_innov:.3f}  σ_market={sigma_market:.3f}  "
          f"loglik={res.llf:.1f}")

    # 2. Per-source OLS on (1, μ_t) → α_s, β_s, σ_s
    rows = []
    for s in sources:
        y = panel[s].values
        X = sm.add_constant(mu_post)
        ols = sm.OLS(y, X).fit()
        alpha, beta = ols.params
        sigma = np.sqrt(np.mean(ols.resid ** 2))
        rows.append({
            "source": s,
            "alpha_s": round(float(alpha), 3),
            "beta_s": round(float(beta), 3),
            "beta_se": round(float(ols.bse[1]), 3),
            "sigma_s": round(float(sigma), 3),
            "r_squared": round(float(ols.rsquared), 3),
        })
    src_table = pd.DataFrame(rows).sort_values("sigma_s")
    src_table.to_csv(TABLES / "T_statespace_per_source.csv", index=False,
                     quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    print("\nPer-source loadings (lower σ = lower noise; higher β = stronger μ tracking):")
    print(src_table.to_string(index=False))

    # 3. Summary parameter table (replaces PyMC T_statespace_summary.csv)
    summary = pd.DataFrame([
        {"param": "sigma_innov", "estimate": round(float(sigma_innov), 3),
         "interpretation": "innovation SD of latent μ random walk"},
        {"param": "sigma_market", "estimate": round(float(sigma_market), 3),
         "interpretation": "observation SD of spread_z given μ"},
        {"param": "loglik", "estimate": round(float(res.llf), 1),
         "interpretation": "Kalman filter log-likelihood"},
        {"param": "method", "estimate": "Kalman-smoother + OLS",
         "interpretation": "Replaces PyMC NUTS (chains did not mix in original run)"},
    ])
    summary.to_csv(TABLES / "T_statespace_summary.csv", index=False,
                   quoting=csv.QUOTE_MINIMAL, lineterminator="\n")

    # 4. Figure
    fig, ax1 = plt.subplots(figsize=(13, 5))
    ax1.fill_between(panel.index, mu_lo, mu_hi, alpha=0.2, color="#0072b2",
                      label="μ 90% CI (Kalman smoother)")
    ax1.plot(panel.index, mu_post, color="#0072b2", linewidth=2,
             label="smoothed μₜ")
    ax1.set_ylabel("Latent campaign mood μₜ (z-units)", color="#0072b2")
    ax1.axhline(0, color="gray", linestyle=":", alpha=0.5)
    ax1.axvline(pd.Timestamp(ELECTION_DATE), color="red", linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(panel.index, panel["spread_z"], color="black", alpha=0.6,
             label="spread (z)")
    ax2.set_ylabel("Polymarket Fidesz–Tisza spread (z-score)")

    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    plt.title("D5 — Latent campaign mood μₜ (frequentist Kalman smoother) vs spread")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_d5_state_space.png", dpi=150)
    fig.savefig(FIGURES / "fig_d5_state_space.svg")
    plt.close(fig)
    print(f"\nwrote figures/fig_d5_state_space.png + .svg")
    print(f"wrote tables/T_statespace_summary.csv + T_statespace_per_source.csv")


if __name__ == "__main__":
    main()
