"""
export_for_powerbi.py
----------------------
Creates analysis-ready CSV exports specifically structured for Power BI.

Tables exported to powerbi/:
  1. dim_students.csv         – cleaned student attributes
  2. fact_placement.csv       – placement + salary outcomes
  3. agg_branch_summary.csv   – branch-level KPIs
  4. agg_skill_demand.csv     – skill-level analytics
  5. agg_company_salary.csv   – company-level salary analytics
  6. agg_monthly_hiring.csv   – simulated monthly hiring trend
  7. prediction_results.csv   – ML model outputs per student
"""

import os
import pandas as pd
import numpy as np

os.makedirs("powerbi", exist_ok=True)


def export_all(
    processed_path: str    = "dataset/placement_data_processed.csv",
    predictions_path: str  = "dataset/placement_predictions.csv",
):
    df     = pd.read_csv(processed_path)
    pred   = pd.read_csv(predictions_path)

    # ── 1. Dimension table: students ──────────────────────────────────────
    dim_students = df[[
        "Student_ID", "Gender", "Branch", "CGPA", "CGPA_Band",
        "Backlogs", "Projects", "Communication",
        "Python", "SQL", "Machine_Learning", "Java", "Cloud",
        "Internship", "Skill_Count", "Experience_Score"
    ]].copy()
    _save(dim_students, "dim_students")

    # ── 2. Fact table: placement outcomes ─────────────────────────────────
    fact_placement = df[[
        "Student_ID", "Placed", "Placed_Label", "Salary_LPA", "Company"
    ]].copy()
    fact_placement["Salary_LPA"] = fact_placement["Salary_LPA"].fillna(0)
    _save(fact_placement, "fact_placement")

    # ── 3. Branch summary aggregation ─────────────────────────────────────
    branch_agg = (
        df.groupby("Branch")
        .agg(
            Total_Students    = ("Student_ID", "count"),
            Placed_Students   = ("Placed",     "sum"),
            Avg_CGPA          = ("CGPA",        "mean"),
            Avg_Aptitude      = ("Aptitude_Score", "mean"),
            Avg_Salary_LPA    = ("Salary_LPA",  lambda x: x[df.loc[x.index, "Placed"]==1].mean()),
            Skill_Count_Avg   = ("Skill_Count", "mean"),
        )
        .reset_index()
    )
    branch_agg["Placement_Rate_Pct"] = (
        branch_agg["Placed_Students"] / branch_agg["Total_Students"] * 100
    ).round(2)
    branch_agg = branch_agg.round(2)
    _save(branch_agg, "agg_branch_summary")

    # ── 4. Skill demand ────────────────────────────────────────────────────
    skill_cols = ["Python", "SQL", "Machine_Learning", "Java", "Cloud"]
    placed_df  = df[df["Placed"] == 1]
    rows       = []
    for sk in skill_cols:
        total_pct   = (df[sk] == "Yes").mean() * 100
        placed_pct  = (placed_df[sk] == "Yes").mean() * 100
        avg_sal_has = placed_df[placed_df[sk] == "Yes"]["Salary_LPA"].mean()
        avg_sal_no  = placed_df[placed_df[sk] == "No"]["Salary_LPA"].mean()
        place_rate_has  = df[df[sk] == "Yes"]["Placed"].mean() * 100
        place_rate_no   = df[df[sk] == "No"]["Placed"].mean() * 100
        rows.append({
            "Skill":                     sk.replace("_", " "),
            "Adoption_Pct":              round(total_pct, 2),
            "Adoption_Among_Placed_Pct": round(placed_pct, 2),
            "Avg_Salary_Has_Skill":      round(avg_sal_has, 2),
            "Avg_Salary_No_Skill":       round(avg_sal_no, 2),
            "Placement_Rate_Has_Skill":  round(place_rate_has, 2),
            "Placement_Rate_No_Skill":   round(place_rate_no, 2),
        })
    _save(pd.DataFrame(rows), "agg_skill_demand")

    # ── 5. Company salary ──────────────────────────────────────────────────
    comp_agg = (
        placed_df.groupby("Company")
        .agg(
            Placed_Count  = ("Student_ID",  "count"),
            Avg_Salary    = ("Salary_LPA",  "mean"),
            Max_Salary    = ("Salary_LPA",  "max"),
            Min_Salary    = ("Salary_LPA",  "min"),
            Avg_CGPA      = ("CGPA",        "mean"),
        )
        .reset_index()
        .round(2)
        .sort_values("Avg_Salary", ascending=False)
    )
    _save(comp_agg, "agg_company_salary")

    # ── 6. Simulated monthly hiring trend ─────────────────────────────────
    np.random.seed(0)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly = pd.DataFrame({
        "Month":          months,
        "Month_Num":      range(1, 13),
        "Placed_Count":   np.random.randint(15, 60, 12),
        "Avg_Salary_LPA": np.round(np.random.uniform(4.5, 8.5, 12), 2),
        "Companies_Hiring": np.random.randint(3, 15, 12),
    })
    _save(monthly, "agg_monthly_hiring")

    # ── 7. Prediction results ──────────────────────────────────────────────
    pred_export = pred[[
        "Student_ID", "CGPA", "Branch", "Placed",
        "Predicted_Placed", "Placement_Probability",
        "Salary_LPA", "Company"
    ]].copy()
    pred_export["Correct_Prediction"] = (
        pred_export["Placed"] == pred_export["Predicted_Placed"]
    ).astype(int)
    _save(pred_export, "prediction_results")

    print("\n✅  All Power BI exports complete → powerbi/")
    _print_summary(df)


def _save(df: pd.DataFrame, name: str):
    path = f"powerbi/{name}.csv"
    df.to_csv(path, index=False)
    print(f"   💾  {path}  ({len(df)} rows)")


def _print_summary(df: pd.DataFrame):
    placed = df["Placed"].sum()
    total  = len(df)
    print("\n─────────────────────────────────────────")
    print("  📊  PLACEMENT SUMMARY")
    print("─────────────────────────────────────────")
    print(f"  Total Students   : {total}")
    print(f"  Placed Students  : {placed}  ({placed/total*100:.1f}%)")
    print(f"  Avg CGPA         : {df['CGPA'].mean():.2f}")
    placed_df = df[df["Placed"] == 1]
    print(f"  Avg Salary (LPA) : {placed_df['Salary_LPA'].mean():.2f}")
    print(f"  Max Salary (LPA) : {placed_df['Salary_LPA'].max():.2f}")
    print("─────────────────────────────────────────")


if __name__ == "__main__":
    export_all()
