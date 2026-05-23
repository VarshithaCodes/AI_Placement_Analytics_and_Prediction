"""
eda.py
-------
Full Exploratory Data Analysis:
  • Placement overview
  • Branch & gender breakdown
  • Skills analysis
  • Salary insights
  • Correlation heatmap
All charts are saved to charts/eda/
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import os

CHART_DIR = "charts/eda"
PALETTE   = ["#2196F3", "#FF5722", "#4CAF50", "#FFC107", "#9C27B0",
             "#00BCD4", "#E91E63", "#8BC34A", "#FF9800", "#3F51B5"]
PLACED_COLOR  = "#27AE60"
UNPLACED_COLOR = "#E74C3C"

os.makedirs(CHART_DIR, exist_ok=True)

def _save(fig, name: str):
    path = f"{CHART_DIR}/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   💾  {path}")


# ── 1. Overview ───────────────────────────────────────────────────────────────
def plot_placement_overview(df: pd.DataFrame):
    placed_count   = df["Placed"].sum()
    unplaced_count = len(df) - placed_count
    pct            = placed_count / len(df) * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="#0D1117")
    fig.suptitle("Placement Overview", fontsize=18, color="white",
                 fontweight="bold", y=1.02)

    # Pie
    ax = axes[0]
    ax.set_facecolor("#0D1117")
    wedges, texts, autotexts = ax.pie(
        [placed_count, unplaced_count],
        labels=["Placed", "Not Placed"],
        colors=[PLACED_COLOR, UNPLACED_COLOR],
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops=dict(edgecolor="#0D1117", linewidth=2)
    )
    for t in texts + autotexts:
        t.set_color("white")
    ax.set_title("Placement Distribution", color="white", fontsize=13)

    # Bar: Branch-wise
    ax2 = axes[1]
    ax2.set_facecolor("#161B22")
    branch_placed = df.groupby("Branch")["Placed"].mean() * 100
    branch_placed = branch_placed.sort_values(ascending=True)
    bars = ax2.barh(branch_placed.index, branch_placed.values,
                    color=PALETTE[:len(branch_placed)])
    ax2.set_xlabel("Placement Rate (%)", color="white")
    ax2.set_title("Branch-wise Placement Rate", color="white", fontsize=13)
    ax2.tick_params(colors="white")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for spine in ["bottom", "left"]:
        ax2.spines[spine].set_color("#30363D")
    for bar, val in zip(bars, branch_placed.values):
        ax2.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", color="white", fontsize=9)
    fig.patch.set_facecolor("#0D1117")
    _save(fig, "01_placement_overview")


# ── 2. CGPA distribution ──────────────────────────────────────────────────────
def plot_cgpa_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#0D1117")
    ax.set_facecolor("#161B22")

    for label, color, data in [
        ("Placed",    PLACED_COLOR,  df[df["Placed"] == 1]["CGPA"]),
        ("Not Placed", UNPLACED_COLOR, df[df["Placed"] == 0]["CGPA"]),
    ]:
        ax.hist(data, bins=20, alpha=0.7, color=color, label=label, edgecolor="#0D1117")

    ax.set_xlabel("CGPA", color="white")
    ax.set_ylabel("Count", color="white")
    ax.set_title("CGPA Distribution by Placement Status", color="white", fontsize=14)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#161B22", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    _save(fig, "02_cgpa_distribution")


# ── 3. Skills analysis ────────────────────────────────────────────────────────
def plot_skills_analysis(df: pd.DataFrame):
    skill_cols   = ["Python", "SQL", "Machine_Learning", "Java", "Cloud"]
    skill_labels = ["Python", "SQL", "Machine\nLearning", "Java", "Cloud"]

    placed_rates   = []
    unplaced_rates = []
    for sk in skill_cols:
        has     = df[df[sk] == "Yes"]
        hasnot  = df[df[sk] == "No"]
        placed_rates.append(has["Placed"].mean() * 100)
        unplaced_rates.append(hasnot["Placed"].mean() * 100)

    x  = np.arange(len(skill_cols))
    w  = 0.35

    fig, ax = plt.subplots(figsize=(11, 5), facecolor="#0D1117")
    ax.set_facecolor("#161B22")

    b1 = ax.bar(x - w/2, placed_rates,   w, label="Has Skill",    color="#2196F3", edgecolor="#0D1117")
    b2 = ax.bar(x + w/2, unplaced_rates, w, label="Lacks Skill",  color="#FF9800", edgecolor="#0D1117")

    ax.set_xticks(x)
    ax.set_xticklabels(skill_labels, color="white")
    ax.set_ylabel("Placement Rate (%)", color="white")
    ax.set_title("Placement Rate: Skill Presence vs Absence", color="white", fontsize=14)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#161B22", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.0f}%", ha="center", color="white", fontsize=8)
    _save(fig, "03_skills_analysis")


# ── 4. Salary insights ────────────────────────────────────────────────────────
def plot_salary_insights(df: pd.DataFrame):
    placed = df[df["Placed"] == 1].copy()

    fig = plt.figure(figsize=(14, 6), facecolor="#0D1117")
    gs  = GridSpec(1, 2, figure=fig, wspace=0.35)

    # Box plot: salary by branch
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#161B22")
    branches       = sorted(placed["Branch"].unique())
    branch_salaries = [placed[placed["Branch"] == b]["Salary_LPA"].dropna().values
                       for b in branches]
    bp = ax1.boxplot(branch_salaries, labels=branches, patch_artist=True,
                     medianprops=dict(color="white", linewidth=2))
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax1.set_ylabel("Salary (LPA)", color="white")
    ax1.set_title("Salary by Branch", color="white", fontsize=13)
    ax1.tick_params(colors="white")
    for spine in ax1.spines.values():
        spine.set_color("#30363D")

    # Bar: top-10 company avg salary
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#161B22")
    comp_sal = (placed.groupby("Company")["Salary_LPA"]
                .mean()
                .sort_values(ascending=False)
                .head(10))
    bars = ax2.barh(comp_sal.index, comp_sal.values,
                    color=PALETTE[:len(comp_sal)])
    ax2.set_xlabel("Avg Salary (LPA)", color="white")
    ax2.set_title("Top Companies by Avg Salary", color="white", fontsize=13)
    ax2.tick_params(colors="white")
    for spine in ax2.spines.values():
        spine.set_color("#30363D")
    for bar, val in zip(bars, comp_sal.values):
        ax2.text(val + 0.05, bar.get_y() + bar.get_height()/2,
                 f"{val:.2f}", va="center", color="white", fontsize=8)
    _save(fig, "04_salary_insights")


# ── 5. Correlation heatmap ─────────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame):
    num_df = df[[
        "CGPA", "Aptitude_Score", "Communication_Score",
        "Python_Enc", "SQL_Enc", "Machine_Learning_Enc",
        "Java_Enc", "Cloud_Enc", "Internship_Enc",
        "Projects", "Backlogs", "Skill_Count",
        "Experience_Score", "Placed"
    ]].copy()

    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(12, 10), facecolor="#0D1117")
    ax.set_facecolor("#0D1117")

    import matplotlib.colors as mcolors
    cmap = plt.cm.RdYlGn

    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax).ax.yaxis.set_tick_params(color="white")
    plt.colorbar(im, ax=ax).ax.tick_params(labelcolor="white")

    labels = corr.columns.tolist()
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", color="white", fontsize=9)
    ax.set_yticklabels(labels, color="white", fontsize=9)

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}",
                    ha="center", va="center",
                    color="black" if abs(corr.values[i, j]) > 0.4 else "white",
                    fontsize=7)

    ax.set_title("Feature Correlation Heatmap", color="white", fontsize=15, pad=15)
    _save(fig, "05_correlation_heatmap")


# ── 6. Gender analysis ─────────────────────────────────────────────────────────
def plot_gender_analysis(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="#0D1117")

    for ax in axes:
        ax.set_facecolor("#161B22")
        for spine in ax.spines.values():
            spine.set_color("#30363D")
        ax.tick_params(colors="white")

    # Placement rate by gender
    g_rate = df.groupby("Gender")["Placed"].mean() * 100
    axes[0].bar(g_rate.index, g_rate.values,
                color=["#2196F3", "#E91E63"], edgecolor="#0D1117", width=0.4)
    axes[0].set_ylabel("Placement Rate (%)", color="white")
    axes[0].set_title("Placement Rate by Gender", color="white", fontsize=13)
    for i, (idx, val) in enumerate(g_rate.items()):
        axes[0].text(i, val + 0.5, f"{val:.1f}%", ha="center", color="white")

    # Avg salary by gender
    placed = df[df["Placed"] == 1]
    g_sal = placed.groupby("Gender")["Salary_LPA"].mean()
    axes[1].bar(g_sal.index, g_sal.values,
                color=["#2196F3", "#E91E63"], edgecolor="#0D1117", width=0.4)
    axes[1].set_ylabel("Avg Salary (LPA)", color="white")
    axes[1].set_title("Average Salary by Gender (Placed)", color="white", fontsize=13)
    for i, (idx, val) in enumerate(g_sal.items()):
        axes[1].text(i, val + 0.05, f"{val:.2f}", ha="center", color="white")

    _save(fig, "06_gender_analysis")


# ── Runner ─────────────────────────────────────────────────────────────────────
def run_eda(processed_path: str = "dataset/placement_data_processed.csv"):
    df = pd.read_csv(processed_path)
    print("\n🔍  Running EDA …")
    plot_placement_overview(df)
    plot_cgpa_distribution(df)
    plot_skills_analysis(df)
    plot_salary_insights(df)
    plot_correlation_heatmap(df)
    plot_gender_analysis(df)
    print("\n✅  All EDA charts saved to charts/eda/")


if __name__ == "__main__":
    run_eda()
