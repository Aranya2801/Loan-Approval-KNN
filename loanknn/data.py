"""Loading + sanity checks for the loan workbook.

The original Excel file has three sheets. Sheets 1 and 3 are identical
(226 rows). Sheet 2 ("Loan Distribution") is an older working copy: its
"Credit Score" column is actually the score on a different scale
(5,000-50,000, r = 0.99999 with the real score), the last 24 rows of that
column are empty, and it has 223 rows instead of 226 with some labels that
don't agree with sheet 1. So I treat sheet 1 as the source of truth and only use sheet 2 in
the audit.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / "data" / "raw" / "Loan_Approval_KNN.xlsx"
CSV = ROOT / "data" / "loans.csv"

FEATURES = ["existing_loans", "credit_score"]
TARGET = "loan_given"

_RENAME = {
    "Existing Loans": "existing_loans",
    "Credit Score": "credit_score",
    "Loan Given": "loan_given",
}


def load_raw(sheet=0):
    return pd.read_excel(XLSX, sheet_name=sheet)


def load(path=None):
    """Return the clean dataframe (226 rows, 3 int columns)."""
    path = Path(path) if path else CSV
    if path.exists():
        df = pd.read_csv(path)
    else:
        df = load_raw(0).rename(columns=_RENAME)
    df = df[FEATURES + [TARGET]].astype(int)
    _validate(df)
    return df


def _validate(df):
    assert df.notna().all().all(), "missing values"
    assert set(df[TARGET].unique()) <= {0, 1}
    assert df["existing_loans"].between(0, 10).all()
    assert df["credit_score"].between(0, 1000).all()


def xy(df):
    return df[FEATURES].to_numpy(dtype=float), df[TARGET].to_numpy()


def point_groups(df):
    """Integer id per unique (existing_loans, credit_score) point.

    42% of rows (96/226) are exact duplicates of another row's features, so a plain
    KFold puts the same applicant profile in train and test. Using these ids
    with GroupKFold stops that.
    """
    return df.groupby(FEATURES, sort=False).ngroup().to_numpy()


def audit(df=None):
    """Numbers quoted in the README's data section."""
    df = load() if df is None else df
    raw2 = load_raw(1)
    s1 = load_raw(0)
    s3 = load_raw(2)

    g = df.groupby(FEATURES)[TARGET]
    conflicting = int((g.nunique() > 1).sum())

    # rescaled column in sheet 2
    both = raw2.dropna(subset=["Credit Score"])
    r = float(np.corrcoef(both["Credit Score"], both["Credit Score.1"])[0, 1])

    return {
        "rows": len(df),
        "unique_feature_points": int(g.ngroups),
        "duplicate_rows": int(df.duplicated(subset=FEATURES).sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "points_with_conflicting_labels": conflicting,
        "approval_rate": round(float(df[TARGET].mean()), 4),
        "sheet1_equals_sheet3": bool(s1.equals(s3)),
        "sheet2_rows": len(raw2),
        "sheet2_missing_credit_col": int(raw2["Credit Score"].isna().sum()),
        "sheet2_rescaled_corr": round(r, 6),
        "credit_score_range": [int(df.credit_score.min()), int(df.credit_score.max())],
        "existing_loans_range": [int(df.existing_loans.min()), int(df.existing_loans.max())],
    }


def export_csv():
    df = load_raw(0).rename(columns=_RENAME)[FEATURES + [TARGET]].astype(int)
    df.to_csv(CSV, index=False)
    return CSV
