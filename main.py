"""
main.py
--------
Master pipeline — runs every module in the correct sequence.

Usage:
    python main.py                  # run full pipeline
    python main.py --predict-only   # load model & predict one student (demo)
"""

import sys
import os

# Make sure we can import from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.generate_dataset   import generate_dataset
from src.data_cleaning       import run_pipeline  as clean_pipeline
from src.eda                 import run_eda
from src.ml_model            import train_and_evaluate, predict_student
from src.skill_analytics     import run_skill_analytics
from src.export_for_powerbi  import export_all


BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║      AI PLACEMENT ANALYTICS & PREDICTION SYSTEM                 ║
║      Python + Machine Learning + Power BI                        ║
╚══════════════════════════════════════════════════════════════════╝
"""


def run_full_pipeline():
    print(BANNER)

    print("\n" + "="*60)
    print("  STEP 1 / 6 — GENERATE DATASET")
    print("="*60)
    generate_dataset()

    print("\n" + "="*60)
    print("  STEP 2 / 6 — DATA CLEANING & FEATURE ENGINEERING")
    print("="*60)
    clean_pipeline()

    print("\n" + "="*60)
    print("  STEP 3 / 6 — EXPLORATORY DATA ANALYSIS")
    print("="*60)
    run_eda()

    print("\n" + "="*60)
    print("  STEP 4 / 6 — MACHINE LEARNING MODEL TRAINING")
    print("="*60)
    train_and_evaluate()

    print("\n" + "="*60)
    print("  STEP 5 / 6 — SKILL ANALYTICS")
    print("="*60)
    run_skill_analytics()

    print("\n" + "="*60)
    print("  STEP 6 / 6 — EXPORT FOR POWER BI")
    print("="*60)
    export_all()

    print("\n" + "="*60)
    print("  🎉  PIPELINE COMPLETE")
    print("="*60)
    print("""
Outputs:
  dataset/placement_data.csv           ← Raw dataset
  dataset/placement_data_processed.csv ← Cleaned + features
  dataset/placement_predictions.csv    ← ML predictions
  dataset/top_performers.csv           ← Top 10 placed students

  models/placement_model.pkl           ← Trained Random Forest

  charts/eda/                          ← EDA charts (6 images)
  charts/ml/                           ← ML charts (ROC, CM, FI)
  charts/skills/                       ← Skill analytics (4 images)

  powerbi/                             ← 7 CSVs ready for Power BI
    dim_students.csv
    fact_placement.csv
    agg_branch_summary.csv
    agg_skill_demand.csv
    agg_company_salary.csv
    agg_monthly_hiring.csv
    prediction_results.csv
""")


def demo_single_prediction():
    """Demonstrate the predict_student() function with a sample student."""
    print(BANNER)
    print("  📌  SINGLE STUDENT PREDICTION DEMO\n")

    student = {
        "cgpa":          8.2,
        "aptitude":      78,
        "communication": "Good",
        "python":        True,
        "sql":           True,
        "ml":            False,
        "java":          True,
        "cloud":         False,
        "internship":    True,
        "projects":      3,
        "backlogs":      0,
    }

    print("  Student Profile:")
    for k, v in student.items():
        print(f"    {k:20s}: {v}")

    result = predict_student(**student)
    print(f"""
  ─────────────────────────────────────────
  🎯  PREDICTION RESULT
  ─────────────────────────────────────────
  Status          : {result['Status']}
  Probability     : {result['Probability']:.2f}%
  Confidence      : {result['Confidence_Level']}
  ─────────────────────────────────────────
""")


if __name__ == "__main__":
    if "--predict-only" in sys.argv:
        demo_single_prediction()
    else:
        run_full_pipeline()
