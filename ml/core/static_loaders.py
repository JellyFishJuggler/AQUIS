"""Optional static loader: CGWB district extraction assessments.

A missing CSV yields an empty frame so the feature builder can skip the
feature instead of failing. (Soil/LULC loaders were removed in the
tone-down: soil features were gated off and LULC was never merged.)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
STATIC_DIR = BASE / "data" / "soil"
EXTRACTION_CSV = STATIC_DIR / "cgwb_extraction_district.csv"

EXTRACTION_COLS = ["ann_gw_draft_mcm", "gw_stage_dev_pct"]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_extraction() -> pd.DataFrame:
    """District x year CGWB assessment (district | year | draft | stage)."""
    df = _read_csv(EXTRACTION_CSV)
    if not df.empty:
        df["district"] = df["district"].astype(str).str.upper().str.strip()
        df["year"] = df["year"].astype(int)
    return df


def extraction_year_grid(assess: pd.DataFrame, years: pd.Series) -> pd.DataFrame:
    """Carry each assessment forward until the next one for its district."""
    if assess.empty:
        return pd.DataFrame()
    all_years = sorted(set(years.astype(int).tolist()))
    grid = pd.DataFrame(
        [(d, y) for d in assess["district"].unique() for y in all_years],
        columns=["district", "row_year"],
    )
    merged = grid.merge(assess, on="district", how="left")
    merged = merged[merged["year"] <= merged["row_year"]]
    keep = (merged.sort_values("row_year")
            .groupby(["district", "row_year"], as_index=False).last())
    return keep.rename(columns={"row_year": "year"})
