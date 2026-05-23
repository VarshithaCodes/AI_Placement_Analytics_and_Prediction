"""
ml_model.py
------------
Trains, evaluates, and saves the placement prediction model.

Models trained:
  1. Logistic Regression  (interpretable baseline)
  2. Random Forest        (high-accuracy ensemble) ← saved as primary

Outputs:
  models/placement_model.pkl          – trained Random Forest pipeline
  models/label_encoders.pkl           – any extra encoders
  dataset/placement_predictions.csv   – dataset with prediction column
  charts/ml/                          – model evaluation charts
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from sklearn.model_selection  import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline         import Pipeline
from sklearn.preprocessing    import StandardScaler
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics          import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, ConfusionMatrixDisplay
)

os.makedirs("models",    exist_ok=True)
os.makedirs("charts/ml", exist_ok=True)

FEATURES = [
    "CGPA", "Aptitude_Score", "Communication_Score",
    "Python_Enc", "SQL_Enc", "Machine_Learning_Enc",
    "Java_Enc", "Cloud_Enc", "Internship_Enc",
    "Projects", "Backlogs", "Skill_Count", "Experience_Score"
]
TARGET = "Placed"


# ── helpers ──────────────────────────────────────────────────────────────────
def _save_chart(fig, name: str):
    path = f"charts/ml/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   💾  {path}")


def load_data(path: str = "dataset/placement_data_processed.csv"):
    df = pd.read_csv(path)
    X  = df[FEATURES]
    y  = df[TARGET]
    return df, X, y


# ── Confusion matrix chart ─────────────────────────────────────────────────
def plot_confusion(y_test, y_pred, model_name: str):
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0D1117")
    ax.set_facecolor("#161B22")
    cm  = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not Placed", "Placed"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix – {model_name}", color="white", fontsize=13)
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    for text in ax.texts:
        text.set_color("black")
    _save_chart(fig, f"confusion_{model_name.lower().replace(' ', '_')}")


# ── ROC curve chart ────────────────────────────────────────────────────────
def plot_roc(y_test, models_proba: dict):
    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0D1117")
    ax.set_facecolor("#161B22")
    colors = ["#2196F3", "#FF5722", "#4CAF50"]

    for (name, proba), color in zip(models_proba.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "w--", lw=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", color="white")
    ax.set_ylabel("True Positive Rate", color="white")
    ax.set_title("ROC Curve Comparison", color="white", fontsize=14)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#161B22", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    _save_chart(fig, "roc_curve")


# ── Feature importance chart ───────────────────────────────────────────────
def plot_feature_importance(rf_model, feature_names: list):
    importances = rf_model.named_steps["clf"].feature_importances_
    idx         = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(9, 6), facecolor="#0D1117")
    ax.set_facecolor("#161B22")
    bars = ax.barh(
        np.array(feature_names)[idx],
        importances[idx],
        color="#2196F3", edgecolor="#0D1117"
    )
    ax.set_xlabel("Importance", color="white")
    ax.set_title("Random Forest – Feature Importance", color="white", fontsize=14)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    for bar, val in zip(bars, importances[idx]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", color="white", fontsize=8)
    _save_chart(fig, "feature_importance")


# ── Cross-validation bar chart ─────────────────────────────────────────────
def plot_cv_scores(cv_results: dict):
    names  = list(cv_results.keys())
    means  = [v["mean"] for v in cv_results.values()]
    stds   = [v["std"]  for v in cv_results.values()]

    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0D1117")
    ax.set_facecolor("#161B22")
    x   = np.arange(len(names))
    bars = ax.bar(x, means, yerr=stds, capsize=5,
                  color=["#2196F3", "#FF5722", "#4CAF50"][:len(names)],
                  edgecolor="#0D1117", width=0.4, error_kw=dict(ecolor="white"))
    ax.set_xticks(x)
    ax.set_xticklabels(names, color="white")
    ax.set_ylabel("CV Accuracy", color="white")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("5-Fold Cross Validation Accuracy", color="white", fontsize=14)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                f"{val:.3f}", ha="center", color="white", fontsize=10)
    _save_chart(fig, "cv_scores")


# ── Main training function ─────────────────────────────────────────────────
def train_and_evaluate(data_path: str = "dataset/placement_data_processed.csv"):
    df, X, y = load_data(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"📊  Train: {len(X_train)} | Test: {len(X_test)}")

    # ── Define pipelines ──────────────────────────────────────────────────
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",   LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",   RandomForestClassifier(
                n_estimators=200, max_depth=8,
                min_samples_leaf=4, random_state=42, n_jobs=-1
            ))
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",   GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.1,
                max_depth=5, random_state=42
            ))
        ]),
    }

    # ── Cross-validation ──────────────────────────────────────────────────
    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_res  = {}
    print("\n── Cross-Validation Results ──────────────────────────────")
    for name, pipe in models.items():
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        cv_res[name] = {"mean": scores.mean(), "std": scores.std()}
        print(f"   {name:25s}  {scores.mean():.4f} ± {scores.std():.4f}")
    plot_cv_scores(cv_res)

    # ── Train & evaluate on test set ──────────────────────────────────────
    print("\n── Test-Set Evaluation ───────────────────────────────────")
    proba_dict = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred  = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        acc     = accuracy_score(y_test, y_pred)
        proba_dict[name] = y_proba
        print(f"\n  [{name}]  Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred,
              target_names=["Not Placed", "Placed"]))
        plot_confusion(y_test, y_pred, name)

    plot_roc(y_test, proba_dict)

    # ── Best model = Random Forest ─────────────────────────────────────────
    best_pipe = models["Random Forest"]
    best_pipe.fit(X, y)                          # retrain on full data
    plot_feature_importance(best_pipe, FEATURES)

    # ── Save model ─────────────────────────────────────────────────────────
    joblib.dump(best_pipe, "models/placement_model.pkl")
    print("\n✅  Model saved → models/placement_model.pkl")

    # ── Add predictions to dataset ─────────────────────────────────────────
    df["Predicted_Placed"]      = best_pipe.predict(X)
    df["Placement_Probability"] = (best_pipe.predict_proba(X)[:, 1] * 100).round(2)
    df["Placement_Probability"] = df["Placement_Probability"].astype(str) + "%"
    df.to_csv("dataset/placement_predictions.csv", index=False)
    print("✅  Predictions saved → dataset/placement_predictions.csv")

    return best_pipe


# ── Single-student prediction helper ──────────────────────────────────────
def predict_student(
    cgpa: float,
    aptitude: int,
    communication: str,   # "Poor" | "Average" | "Good" | "Excellent"
    python: bool,
    sql: bool,
    ml: bool,
    java: bool,
    cloud: bool,
    internship: bool,
    projects: int,
    backlogs: int,
    model_path: str = "models/placement_model.pkl"
) -> dict:
    """
    Predict placement for a single student.
    Returns a dict with Placed (bool) and Probability (float 0-100).
    """
    comm_map = {"Poor": 0, "Average": 1, "Good": 2, "Excellent": 3}
    skill_count = sum([python, sql, ml, java, cloud])
    exp_score   = (int(internship) * 3) + projects + comm_map.get(communication, 1)

    row = pd.DataFrame([{
        "CGPA":                  cgpa,
        "Aptitude_Score":        aptitude,
        "Communication_Score":   comm_map.get(communication, 1),
        "Python_Enc":            int(python),
        "SQL_Enc":               int(sql),
        "Machine_Learning_Enc":  int(ml),
        "Java_Enc":              int(java),
        "Cloud_Enc":             int(cloud),
        "Internship_Enc":        int(internship),
        "Projects":              projects,
        "Backlogs":              backlogs,
        "Skill_Count":           skill_count,
        "Experience_Score":      exp_score,
    }])

    model    = joblib.load(model_path)
    placed   = bool(model.predict(row)[0])
    prob     = float(model.predict_proba(row)[0][1]) * 100

    result = {
        "Placed":            placed,
        "Status":            "✅ PLACED" if placed else "❌ NOT PLACED",
        "Probability":       round(prob, 2),
        "Confidence_Level":  (
            "High"   if prob > 75 else
            "Medium" if prob > 50 else
            "Low"
        )
    }
    return result


if __name__ == "__main__":
    train_and_evaluate()
