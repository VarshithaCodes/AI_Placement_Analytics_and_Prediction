"""
skill_analytics.py
-------------------
Deep-dive skill analysis:
  • Skill demand (% of placed students)
  • Skill combinations with highest placement rates
  • Skill vs Salary
  • Aptitude score ranges
  • Top performers profiling

All charts → charts/skills/
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import combinations

os.makedirs("charts/skills", exist_ok=True)

SKILL_COLS = ["Python", "SQL", "Machine_Learning", "Java", "Cloud"]
PALETTE    = ["#2196F3", "#FF5722", "#4CAF50", "#FFC107", "#9C27B0"]


def _save(fig, name: str):
    path = f"charts/skills/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   💾  {path}")


# ── 1. Skill demand among placed students ──────────────────────────────────
def plot_skill_demand(df: pd.DataFrame):
    placed = df[df["Placed"] == 1]
    demand = {sk: (placed[sk] == "Yes").mean() * 100 for sk in SKILL_COLS}
    demand = dict(sorted(demand.items(), key=lambda x: x[1], reverse=True))

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="#0D1117")
    ax.set_facecolor("#161B22")

    bars = ax.bar(demand.keys(), demand.values(),
                  color=PALETTE, edgecolor="#0D1117", width=0.5)
    ax.set_ylabel("% of Placed Students", color="white")
    ax.set_title("Skill Demand Among Placed Students", color="white", fontsize=14)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    for bar, val in zip(bars, demand.values()):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.5,
                f"{val:.1f}%", ha="center", color="white", fontsize=10)
    _save(fig, "01_skill_demand")


# ── 2. Skill combination analysis ──────────────────────────────────────────
def plot_skill_combinations(df: pd.DataFrame):
    results = []
    for r in [2, 3]:
        for combo in combinations(SKILL_COLS, r):
            mask = np.ones(len(df), dtype=bool)
            for sk in combo:
                mask &= (df[sk] == "Yes")
            sub  = df[mask]
            if len(sub) < 10:
                continue
            rate = sub["Placed"].mean() * 100
            results.append({
                "Combination": " + ".join(c.replace("_", " ") for c in combo),
                "Count":        len(sub),
                "Placement_Rate": rate
            })

    res_df = (pd.DataFrame(results)
              .sort_values("Placement_Rate", ascending=False)
              .head(10))

    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#0D1117")
    ax.set_facecolor("#161B22")

    bars = ax.barh(res_df["Combination"], res_df["Placement_Rate"],
                   color="#2196F3", edgecolor="#0D1117")
    ax.set_xlabel("Placement Rate (%)", color="white")
    ax.set_title("Top Skill Combinations by Placement Rate", color="white", fontsize=14)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    for bar, val in zip(bars, res_df["Placement_Rate"]):
        ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", color="white", fontsize=9)
    _save(fig, "02_skill_combinations")


# ── 3. Skill vs Salary ─────────────────────────────────────────────────────
def plot_skill_vs_salary(df: pd.DataFrame):
    placed = df[df["Placed"] == 1]

    skill_sal_has    = []
    skill_sal_hasnot = []
    for sk in SKILL_COLS:
        has    = placed[placed[sk] == "Yes"]["Salary_LPA"].mean()
        hasnot = placed[placed[sk] == "No"]["Salary_LPA"].mean()
        skill_sal_has.append(has)
        skill_sal_hasnot.append(hasnot)

    x = np.arange(len(SKILL_COLS))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#0D1117")
    ax.set_facecolor("#161B22")

    b1 = ax.bar(x - w/2, skill_sal_has,    w, label="Has Skill",   color="#27AE60", edgecolor="#0D1117")
    b2 = ax.bar(x + w/2, skill_sal_hasnot, w, label="Lacks Skill", color="#E74C3C", edgecolor="#0D1117")

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in SKILL_COLS], color="white")
    ax.set_ylabel("Avg Salary (LPA)", color="white")
    ax.set_title("Skill Impact on Salary", color="white", fontsize=14)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#161B22", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    for bar, val in zip(list(b1)+list(b2), skill_sal_has+skill_sal_hasnot):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.05,
                f"{val:.2f}", ha="center", color="white", fontsize=7)
    _save(fig, "03_skill_vs_salary")


# ── 4. Aptitude score bands ────────────────────────────────────────────────
def plot_aptitude_bands(df: pd.DataFrame):
    df = df.copy()
    df["Aptitude_Band"] = pd.cut(
        df["Aptitude_Score"],
        bins=[39, 55, 65, 75, 85, 100],
        labels=["40-55", "56-65", "66-75", "76-85", "86-100"]
    )
    band_rate = df.groupby("Aptitude_Band", observed=True)["Placed"].mean() * 100

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="#0D1117")
    ax.set_facecolor("#161B22")

    bars = ax.bar(band_rate.index.astype(str), band_rate.values,
                  color=PALETTE, edgecolor="#0D1117", width=0.5)
    ax.set_xlabel("Aptitude Score Band", color="white")
    ax.set_ylabel("Placement Rate (%)", color="white")
    ax.set_title("Aptitude Score Band vs Placement Rate", color="white", fontsize=14)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    for bar, val in zip(bars, band_rate.values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.5,
                f"{val:.1f}%", ha="center", color="white", fontsize=10)
    _save(fig, "04_aptitude_bands")


# ── 5. Top performers profile ──────────────────────────────────────────────
def top_performers_report(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    placed = df[df["Placed"] == 1].copy()
    top    = (placed.sort_values(["Salary_LPA", "CGPA"], ascending=False)
              .head(n)[["Student_ID", "Branch", "Gender", "CGPA",
                         "Aptitude_Score", "Communication",
                         "Python", "SQL", "Machine_Learning",
                         "Internship", "Projects", "Salary_LPA", "Company"]])
    top.to_csv("dataset/top_performers.csv", index=False)
    print(f"\n🏆  Top {n} performers saved → dataset/top_performers.csv")
    return top


# ── Runner ─────────────────────────────────────────────────────────────────
def run_skill_analytics(processed_path: str = "dataset/placement_data_processed.csv"):
    df = pd.read_csv(processed_path)
    print("\n🔍  Running Skill Analytics …")
    plot_skill_demand(df)
    plot_skill_combinations(df)
    plot_skill_vs_salary(df)
    plot_aptitude_bands(df)
    top_performers_report(df)
    print("\n✅  Skill analytics complete → charts/skills/")


if __name__ == "__main__":
    run_skill_analytics()
