"""
generate_dataset.py
--------------------
Generates a realistic synthetic placement dataset of 500 students.
Run this once to create dataset/placement_data.csv
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 500

def generate_dataset():
    cgpa = np.round(np.random.normal(7.5, 0.9, N).clip(4.0, 10.0), 2)
    aptitude = np.random.randint(40, 100, N)
    communication = np.random.choice(["Poor", "Average", "Good", "Excellent"], N,
                                     p=[0.10, 0.30, 0.40, 0.20])
    python_skill   = np.random.choice(["Yes", "No"], N, p=[0.65, 0.35])
    sql_skill      = np.random.choice(["Yes", "No"], N, p=[0.55, 0.45])
    ml_skill       = np.random.choice(["Yes", "No"], N, p=[0.40, 0.60])
    java_skill     = np.random.choice(["Yes", "No"], N, p=[0.50, 0.50])
    cloud_skill    = np.random.choice(["Yes", "No"], N, p=[0.30, 0.70])
    internship     = np.random.choice(["Yes", "No"], N, p=[0.55, 0.45])
    projects       = np.random.randint(0, 6, N)
    backlogs       = np.random.choice([0, 1, 2, 3], N, p=[0.65, 0.20, 0.10, 0.05])
    branch         = np.random.choice(
        ["CSE", "ECE", "IT", "EEE", "MECH", "CIVIL"], N,
        p=[0.30, 0.20, 0.20, 0.10, 0.10, 0.10]
    )
    gender         = np.random.choice(["Male", "Female"], N, p=[0.55, 0.45])

    # ── Placement logic (rule-based so data is realistic) ──────────────────
    comm_score = {"Poor": 0, "Average": 1, "Good": 2, "Excellent": 3}
    score = (
        (cgpa - 4) / 6 * 30
        + (aptitude - 40) / 60 * 25
        + np.array([comm_score[c] for c in communication]) / 3 * 20
        + (python_skill == "Yes").astype(int) * 5
        + (sql_skill == "Yes").astype(int)    * 4
        + (ml_skill == "Yes").astype(int)     * 4
        + (internship == "Yes").astype(int)   * 8
        + projects * 2
        - backlogs * 4
        + np.random.normal(0, 5, N)           # noise
    )
    placed_prob   = 1 / (1 + np.exp(-0.12 * (score - 45)))
    placed        = (np.random.rand(N) < placed_prob).astype(int)

    # ── Salary only for placed students ──────────────────────────────────
    base_salary = (
        3.0
        + (cgpa - 4) * 0.8
        + (aptitude - 40) * 0.04
        + (python_skill == "Yes").astype(int) * 1.2
        + (ml_skill == "Yes").astype(int)     * 1.5
        + (internship == "Yes").astype(int)   * 1.0
        + np.random.normal(0, 0.8, N)
    ).clip(2.5, 18.0)
    salary = np.where(placed, np.round(base_salary, 2), np.nan)

    companies = [
        "TCS", "Infosys", "Wipro", "Cognizant", "Accenture",
        "HCL", "Tech Mahindra", "Capgemini", "IBM", "Amazon",
        "Microsoft", "Google", "Zoho", "Hexaware", "Mphasis"
    ]
    company_assigned = np.where(
        placed,
        np.random.choice(companies, N),
        "Not Placed"
    )

    df = pd.DataFrame({
        "Student_ID":    [f"STU{1000+i}" for i in range(N)],
        "Gender":        gender,
        "Branch":        branch,
        "CGPA":          cgpa,
        "Backlogs":      backlogs,
        "Aptitude_Score": aptitude,
        "Communication": communication,
        "Python":        python_skill,
        "SQL":           sql_skill,
        "Machine_Learning": ml_skill,
        "Java":          java_skill,
        "Cloud":         cloud_skill,
        "Internship":    internship,
        "Projects":      projects,
        "Placed":        placed,
        "Placed_Label":  np.where(placed, "Yes", "No"),
        "Salary_LPA":    salary,
        "Company":       company_assigned,
    })

    os.makedirs("dataset", exist_ok=True)
    df.to_csv("dataset/placement_data.csv", index=False)
    print(f"✅  Dataset saved → dataset/placement_data.csv  ({N} rows)")
    return df


if __name__ == "__main__":
    generate_dataset()
