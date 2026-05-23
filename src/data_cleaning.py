"""
data_cleaning.py
-----------------
Loads the raw dataset, cleans it, engineers features, and saves a
processed version ready for ML and Power BI.
"""

import pandas as pd
import numpy as np
import os

# ── Ordinal maps ─────────────────────────────────────────────────────────────
COMM_MAP = {"Poor": 0, "Average": 1, "Good": 2, "Excellent": 3}
YN_MAP   = {"Yes": 1, "No": 0}


def load_raw(path: str = "dataset/placement_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"📥  Loaded {len(df)} rows × {df.shape[1]} cols from '{path}'")
    return df


def report_issues(df: pd.DataFrame) -> None:
    print("\n── Missing values ──────────────────────────────────────")
    mv = df.isnull().sum()
    print(mv[mv > 0].to_string() if mv.any() else "   None")
    print(f"\n── Duplicates: {df.duplicated().sum()} rows")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop full duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"🧹  Dropped {before - len(df)} duplicate rows")

    # Salary is legitimately NaN for non-placed → keep as-is
    # Fill any accidental NaN in numeric cols with median
    num_cols = df.select_dtypes(include=np.number).columns.difference(["Salary_LPA"])
    for col in num_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    # Fill any accidental NaN in categorical cols with mode
    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    # Normalise string casing
    for col in cat_cols:
        df[col] = df[col].str.strip()

    print("✅  Cleaning complete")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Encode ordinal / binary cols (keep originals for Power BI)
    df["Communication_Score"] = df["Communication"].map(COMM_MAP)
    for col in ["Python", "SQL", "Machine_Learning", "Java", "Cloud", "Internship"]:
        df[f"{col}_Enc"] = df[col].map(YN_MAP)

    # Skill count (how many tech skills does student have)
    skill_enc_cols = ["Python_Enc", "SQL_Enc", "Machine_Learning_Enc",
                      "Java_Enc", "Cloud_Enc"]
    df["Skill_Count"] = df[skill_enc_cols].sum(axis=1)

    # CGPA band
    df["CGPA_Band"] = pd.cut(
        df["CGPA"],
        bins=[0, 5.9, 6.9, 7.9, 8.9, 10],
        labels=["<6", "6-7", "7-8", "8-9", "9-10"]
    ).astype(str)

    # Experience proxy
    df["Experience_Score"] = (
        df["Internship_Enc"] * 3
        + df["Projects"]
        + df["Communication_Score"]
    )

    print("✅  Feature engineering complete")
    print(f"   New columns: Communication_Score, *_Enc, Skill_Count, CGPA_Band, Experience_Score")
    return df


def save_processed(df: pd.DataFrame,
                   path: str = "dataset/placement_data_processed.csv") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n💾  Processed dataset saved → {path}")


def run_pipeline(raw_path: str = "dataset/placement_data.csv") -> pd.DataFrame:
    df = load_raw(raw_path)
    report_issues(df)
    df = clean(df)
    df = engineer_features(df)
    save_processed(df)
    return df


if __name__ == "__main__":
    run_pipeline()
