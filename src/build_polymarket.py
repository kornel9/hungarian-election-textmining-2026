"""A4: Build unified Polymarket panels.

Inputs:
  data_raw/Polymarket.xlsx
    Sheet 'Sheet1': PLYMC5XK (Orban) + PLYMC5XL (Magyar) daily
                    2025-07-28 -> 2026-04-17, 264 trading rows
  TM_Project_Polymarket_Data.xlsx (project root, NOT in zip)
    DK = Dobrev (PLYMC5XM), MP = Magyar (PLYMC5XL),
    OV = Orban (PLYMC5XK),  TL = Toroczkai (PLYMC5XN)
                    2025-07-28 -> 2026-03-13, 229 trading rows each

Outputs:
  data_clean/polymarket_panel.csv  long form: date, candidate, ticker, px_last, px_bid
  data_clean/polymarket_wide.csv   wide + derived columns:
        px_last_orban, px_last_magyar, px_last_dobrev, px_last_toroczkai,
        fidesz_tisza_spread = px_last_orban - px_last_magyar
        fidesz_share        = px_last_orban / (px_last_orban + px_last_magyar)

Reconciliation:
  For Orban + Magyar prefer Polymarket.xlsx (more recent, through 2026-04-17).
  For Dobrev + Toroczkai use TM_Project (only source); forward-fill last
  observation through election day 2026-04-12 to give a continuous index.
"""
import csv
import pandas as pd

from src.paths import CAMPAIGN_END, CAMPAIGN_START, DATA_CLEAN, DATA_RAW, PROJECT_ROOT

CANDIDATES = {
    "PLYMC5XK": "orban",
    "PLYMC5XL": "magyar",
    "PLYMC5XM": "dobrev",
    "PLYMC5XN": "toroczkai",
}


def _read_two_col_block(df, date_col, last_col, bid_col):
    """Slice the data block out of a Bloomberg-formatted sheet."""
    out = df[[date_col, last_col, bid_col]].copy()
    out.columns = ["date", "px_last", "px_bid"]
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"])
    out["px_last"] = pd.to_numeric(out["px_last"], errors="coerce")
    out["px_bid"] = pd.to_numeric(out["px_bid"], errors="coerce")
    out = out.dropna(subset=["px_last"])
    out = out.sort_values("date").reset_index(drop=True)
    return out


def load_polymarket_xlsx() -> dict:
    """Returns {candidate: DataFrame[date, px_last, px_bid]}."""
    fp = DATA_RAW / "Polymarket.xlsx"
    sheet = pd.read_excel(fp, sheet_name="Sheet1", header=None)
    sheet.columns = [
        "_orban_date_lbl", "orban_last", "orban_bid",
        "_pad", "_magyar_date_lbl", "magyar_last", "magyar_bid",
    ]
    orban = _read_two_col_block(
        sheet, "_orban_date_lbl", "orban_last", "orban_bid",
    )
    magyar = _read_two_col_block(
        sheet, "_magyar_date_lbl", "magyar_last", "magyar_bid",
    )
    return {"orban": orban, "magyar": magyar}


def load_tm_project_xlsx() -> dict:
    """The 4-candidate file uses inconsistent date encoding across sheets:
    DK has true datetime cells, MP/OV/TL use Excel serial integers. Detect
    per row to be robust.
    """
    fp = PROJECT_ROOT / "TM_Project_Polymarket_Data.xlsx"
    out = {}
    sheet_to_cand = {"DK": "dobrev", "MP": "magyar", "OV": "orban", "TL": "toroczkai"}
    for sheet, cand in sheet_to_cand.items():
        df = pd.read_excel(fp, sheet_name=sheet, header=None)
        df = df.iloc[6:, :3].copy()
        df.columns = ["date", "px_last", "px_bid"]

        def to_date(v):
            if pd.isna(v):
                return pd.NaT
            if hasattr(v, "year"):
                return pd.Timestamp(v)
            try:
                n = float(v)
                return pd.Timestamp("1899-12-30") + pd.Timedelta(days=n)
            except (TypeError, ValueError):
                return pd.NaT

        df["date"] = df["date"].map(to_date)
        df = df.dropna(subset=["date"])
        df["px_last"] = pd.to_numeric(df["px_last"], errors="coerce")
        df["px_bid"] = pd.to_numeric(df["px_bid"], errors="coerce")
        df = df.dropna(subset=["px_last"]).sort_values("date").reset_index(drop=True)
        out[cand] = df
    return out


def build():
    pm = load_polymarket_xlsx()
    tm = load_tm_project_xlsx()

    pm_orban = pm["orban"]
    pm_magyar = pm["magyar"]
    tm_dobrev = tm["dobrev"]
    tm_toroczkai = tm["toroczkai"]

    panels = []
    panels.append(pm_orban.assign(candidate="orban", ticker="PLYMC5XK"))
    panels.append(pm_magyar.assign(candidate="magyar", ticker="PLYMC5XL"))
    panels.append(tm_dobrev.assign(candidate="dobrev", ticker="PLYMC5XM"))
    panels.append(tm_toroczkai.assign(candidate="toroczkai", ticker="PLYMC5XN"))

    long_df = pd.concat(panels, ignore_index=True)
    long_df["date"] = long_df["date"].dt.strftime("%Y-%m-%d")
    long_df = long_df.sort_values(["candidate", "date"]).reset_index(drop=True)
    long_df = long_df[["date", "candidate", "ticker", "px_last", "px_bid"]]

    out_long = DATA_CLEAN / "polymarket_panel.csv"
    long_df.to_csv(out_long, index=False, quoting=csv.QUOTE_MINIMAL,
                   lineterminator="\n", encoding="utf-8")

    full_idx = pd.date_range(CAMPAIGN_START, CAMPAIGN_END, freq="D")
    wide = pd.DataFrame({"date": full_idx})

    def reindex_ffill(panel: pd.DataFrame, col_prefix: str) -> pd.DataFrame:
        p = panel.copy()
        p["date"] = pd.to_datetime(p["date"])
        p = p.set_index("date").sort_index()
        last = p["px_last"].reindex(full_idx).ffill()
        bid = p["px_bid"].reindex(full_idx).ffill()
        return pd.DataFrame({
            f"px_last_{col_prefix}": last.values,
            f"px_bid_{col_prefix}": bid.values,
        })

    wide = pd.concat([
        wide,
        reindex_ffill(pm_orban, "orban").reset_index(drop=True),
        reindex_ffill(pm_magyar, "magyar").reset_index(drop=True),
        reindex_ffill(tm_dobrev, "dobrev").reset_index(drop=True),
        reindex_ffill(tm_toroczkai, "toroczkai").reset_index(drop=True),
    ], axis=1)

    wide["fidesz_tisza_spread"] = wide["px_last_orban"] - wide["px_last_magyar"]
    denom = wide["px_last_orban"] + wide["px_last_magyar"]
    wide["fidesz_share"] = wide["px_last_orban"] / denom.where(denom > 0)
    wide["date"] = wide["date"].dt.strftime("%Y-%m-%d")

    out_wide = DATA_CLEAN / "polymarket_wide.csv"
    wide.to_csv(out_wide, index=False, quoting=csv.QUOTE_MINIMAL,
                lineterminator="\n", encoding="utf-8")

    return out_long, out_wide, long_df, wide


if __name__ == "__main__":
    out_long, out_wide, long_df, wide = build()
    print(f"wrote {out_long} ({long_df.shape})")
    print(f"  candidates: {long_df['candidate'].value_counts().to_dict()}")
    print(f"  date range: {long_df['date'].min()} -> {long_df['date'].max()}")
    print(f"wrote {out_wide} ({wide.shape})")
    print(f"  date range: {wide['date'].min()} -> {wide['date'].max()}")
    print(f"  spread range: [{wide['fidesz_tisza_spread'].min():.1f}, {wide['fidesz_tisza_spread'].max():.1f}]")
    print(f"  fidesz_share range: [{wide['fidesz_share'].min():.3f}, {wide['fidesz_share'].max():.3f}]")
