# 🎓 AI Placement Analytics & Prediction System

> **Python + Machine Learning + Power BI**  
> Analyze student placement data, predict placement chances, and visualize insights.

---

## 📌 Project Overview

This system analyzes college placement data to:
- **Predict** whether a student gets placed (ML model with ~85% accuracy)
- **Analyze** skill demand, salary trends, and hiring patterns
- **Visualize** everything in a Power BI dashboard

---

## 🏗️ Project Structure

```
placement-ai/
├── main.py                        ← Master pipeline runner
├── requirements.txt
├── src/
│   ├── generate_dataset.py        ← Synthetic dataset (500 students)
│   ├── data_cleaning.py           ← Cleaning + feature engineering
│   ├── eda.py                     ← 6 EDA charts
│   ├── ml_model.py                ← Train RF / LR / GBT + predict
│   ├── skill_analytics.py         ← Skill demand + combination charts
│   └── export_for_powerbi.py      ← 7 Power BI-ready CSVs
├── notebooks/
│   └── placement_analysis.ipynb   ← Interactive walkthrough
├── dataset/                       ← Generated after running pipeline
├── models/                        ← Saved ML model (.pkl)
├── charts/                        ← All saved chart images
│   ├── eda/
│   ├── ml/
│   └── skills/
└── powerbi/                       ← CSVs for Power BI
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run full pipeline
```bash
python main.py
```

### 3. Predict a single student
```bash
python main.py --predict-only
```

### 4. Or use the Jupyter notebook
```bash
jupyter notebook notebooks/placement_analysis.ipynb
```

---

## 🤖 Machine Learning

### Models Trained
| Model               | CV Accuracy (est.) | Notes                       |
|---------------------|--------------------|-----------------------------|
| Logistic Regression | ~78%               | Fast, interpretable         |
| Random Forest       | ~85%               | **Primary model (saved)**   |
| Gradient Boosting   | ~84%               | Close competitor             |

### Features Used
| Feature             | Description                       |
|---------------------|-----------------------------------|
| CGPA                | Academic performance (4.0–10.0)   |
| Aptitude_Score      | Test score (40–100)               |
| Communication_Score | Encoded: Poor=0 … Excellent=3     |
| Python/SQL/ML/Java/Cloud | Binary skill flags           |
| Internship          | Has internship experience         |
| Projects            | Number of projects done           |
| Backlogs            | Number of academic backlogs       |
| Skill_Count         | Total technical skills            |
| Experience_Score    | Composite internship+projects+comm|

---

## 📊 Power BI Dashboard Guide

### Import CSVs
Open Power BI Desktop → **Get Data → Text/CSV** → import all files from `powerbi/`:

| File                    | Use For                           |
|-------------------------|-----------------------------------|
| `dim_students.csv`      | Student dimension table           |
| `fact_placement.csv`    | Placement outcomes                |
| `agg_branch_summary.csv`| Branch-level KPI cards            |
| `agg_skill_demand.csv`  | Skills bar/column charts          |
| `agg_company_salary.csv`| Company salary visuals            |
| `agg_monthly_hiring.csv`| Monthly trend line charts         |
| `prediction_results.csv`| ML prediction accuracy visuals    |

### Relationships
```
dim_students.Student_ID  ──►  fact_placement.Student_ID
dim_students.Student_ID  ──►  prediction_results.Student_ID
```

### Suggested Dashboard Pages

#### Page 1 — Placement Overview
- **KPI Cards**: Total Students, Placed %, Avg CGPA, Avg Salary
- **Pie Chart**: `fact_placement` → Placed_Label
- **Bar Chart**: `agg_branch_summary` → Branch vs Placement_Rate_Pct

#### Page 2 — Skill Analysis
- **Clustered Bar**: `agg_skill_demand` → Skill vs Placement_Rate_Has/No_Skill
- **Column Chart**: Skill vs Avg_Salary_Has_Skill
- **Table**: Skill adoption rates

#### Page 3 — Salary Dashboard
- **Bar Chart**: `agg_company_salary` → Company vs Avg_Salary
- **Line Chart**: `agg_monthly_hiring` → Month vs Avg_Salary_LPA
- **Matrix**: Branch × Company salary breakdown

#### Page 4 — Prediction Dashboard
- **Gauge**: Overall prediction accuracy
- **Scatter**: CGPA vs Placement_Probability
- **Table**: Student predictions with Correct_Prediction flag

---

## 🔮 Single Student Prediction (Python)

```python
from src.ml_model import predict_student

result = predict_student(
    cgpa=8.2,
    aptitude=78,
    communication="Good",   # "Poor" | "Average" | "Good" | "Excellent"
    python=True,
    sql=True,
    ml=False,
    java=True,
    cloud=False,
    internship=True,
    projects=3,
    backlogs=0
)

print(result)
# {'Placed': True, 'Status': '✅ PLACED', 'Probability': 87.34, 'Confidence_Level': 'High'}
```

---

## 📈 Key Insights (from synthetic data)

- Students with **Python + SQL** have ~15% higher placement rates
- **Internship experience** adds ~8–10% placement probability boost
- Students with **backlogs ≥ 2** have significantly lower placement rates
- **CGPA > 8.0** combined with good communication achieves ~90% placement
- **ML + Cloud skills** command the highest average salaries


## 🚀 Optional Enhancements

- [ ] Company recommendation based on skill profile
- [ ] Skill gap analysis (what to learn to get placed)
- [ ] Resume score predictor
- [ ] SHAP values for explainable AI
- [ ] Streamlit web UI for live predictions
