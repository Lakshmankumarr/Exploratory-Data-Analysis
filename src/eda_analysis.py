"""
Elevate Labs AI & ML Internship - Task 2: Exploratory Data Analysis (EDA)
Dataset: Titanic Dataset (Titanic-Dataset.csv)
Tools: Pandas, Matplotlib, Seaborn, Plotly (optional interactive HTML)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Titanic-Dataset.csv")
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def generate_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Step 1: Compute and save descriptive statistics (mean, median, std, skewness, nulls)."""
    print("=" * 65)
    print("STEP 1: SUMMARY STATISTICS")
    print("=" * 65)
    print(f"Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")

    num_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    stats = df[num_cols].describe().T
    stats["median"] = df[num_cols].median()
    stats["skewness"] = df[num_cols].skew()
    stats["kurtosis"] = df[num_cols].kurtosis()
    stats["missing_count"] = df[num_cols].isnull().sum()

    stats = stats[
        ["count", "missing_count", "mean", "median", "std", "min", "25%", "50%", "75%", "max", "skewness", "kurtosis"]
    ].round(3)
    print("\nNumeric Summary Statistics:")
    print(stats.to_string())

    stats.to_csv(os.path.join(OUTPUTS_DIR, "summary_statistics.csv"))

    print("\nCategorical Value Counts:")
    for col in ["Sex", "Embarked", "Pclass"]:
        print(f"\n--- {col} ---")
        print(df[col].value_counts(dropna=False).to_string())

    return stats


def plot_histograms_and_boxplots(df: pd.DataFrame) -> None:
    """Step 2: Create histograms and boxplots for numeric features."""
    print("\n" + "=" * 65)
    print("STEP 2: HISTOGRAMS & BOXPLOTS FOR NUMERIC FEATURES")
    print("=" * 65)
    num_features = ["Age", "Fare", "SibSp", "Parch"]

    # Histograms with KDE, mean, and median
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes.flat, num_features):
        data = df[col].dropna()
        sns.histplot(data, kde=True, ax=ax, color="#4C72B0", bins=25)
        mean_v = data.mean()
        med_v = data.median()
        ax.axvline(mean_v, color="#C44E52", linestyle="--", linewidth=1.6, label=f"Mean: {mean_v:.2f}")
        ax.axvline(med_v, color="#55A868", linestyle="-", linewidth=1.6, label=f"Median: {med_v:.2f}")
        ax.set_title(f"{col} Distribution (Skew: {data.skew():.2f})", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8.5)
    plt.suptitle("Histograms of Numeric Features (Titanic Dataset)", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "histograms_numeric.png"))
    plt.close()

    # Boxplots
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    colors = ["#4C72B0", "#55A868", "#DD8452", "#8172B3"]
    for ax, col, color in zip(axes.flat, num_features, colors):
        sns.boxplot(x=df[col].dropna(), ax=ax, color=color, width=0.45)
        ax.set_title(f"{col} Boxplot", fontweight="bold")
        ax.set_xlabel(col)
    plt.suptitle("Boxplots of Numeric Features (Outlier & Spread Inspection)", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "boxplots_numeric.png"))
    plt.close()
    print("Saved histograms_numeric.png and boxplots_numeric.png")


def plot_relationships(df: pd.DataFrame) -> pd.DataFrame:
    """Step 3: Create correlation matrix heatmap and pairplot for feature relationships."""
    print("\n" + "=" * 65)
    print("STEP 3: CORRELATION MATRIX & PAIRPLOT")
    print("=" * 65)
    corr_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    corr_matrix = df[corr_cols].corr().round(3)
    print("\nCorrelation Matrix:")
    print(corr_matrix.to_string())
    corr_matrix.to_csv(os.path.join(OUTPUTS_DIR, "correlation_matrix.csv"))

    # Correlation Heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix Heatmap (Numeric Features)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "correlation_heatmap.png"))
    plt.close()

    # Pairplot colored by Survived
    pair_df = df[["Survived", "Pclass", "Age", "Fare", "SibSp"]].dropna().copy()
    pair_df["Survived"] = pair_df["Survived"].map({0: "Did Not Survive", 1: "Survived"})
    pair_grid = sns.pairplot(
        pair_df,
        hue="Survived",
        palette={"Did Not Survive": "#C44E52", "Survived": "#4C72B0"},
        diag_kind="kde",
        plot_kws={"alpha": 0.6, "s": 25},
    )
    pair_grid.fig.suptitle("Pairplot of Key Features by Survival Status", fontweight="bold", y=1.02)
    pair_grid.savefig(os.path.join(SCREENSHOTS_DIR, "pairplot_features.png"))
    plt.close()
    print("Saved correlation_heatmap.png and pairplot_features.png")
    return corr_matrix


def analyze_patterns_and_anomalies(df: pd.DataFrame) -> None:
    """Step 4 & 5: Identify patterns, trends, anomalies, and feature-level inferences."""
    print("\n" + "=" * 65)
    print("STEP 4 & 5: PATTERNS, TRENDS, ANOMALIES & INFERENCES")
    print("=" * 65)

    overall_survival = df["Survived"].mean() * 100
    sex_survival = (df.groupby("Sex")["Survived"].mean() * 100).round(2)
    pclass_survival = (df.groupby("Pclass")["Survived"].mean() * 100).round(2)
    embarked_survival = (df.groupby("Embarked")["Survived"].mean() * 100).round(2)

    print(f"Overall Survival Rate: {overall_survival:.2f}%")
    print("\nSurvival Rate by Sex (%):")
    print(sex_survival.to_string())
    print("\nSurvival Rate by Pclass (%):")
    print(pclass_survival.to_string())
    print("\nSurvival Rate by Embarked (%):")
    print(embarked_survival.to_string())

    # Anomalies check
    zero_fare_count = (df["Fare"] == 0).sum()
    max_fare = df["Fare"].max()
    cabin_missing_pct = df["Cabin"].isnull().mean() * 100
    age_missing_pct = df["Age"].isnull().mean() * 100
    print("\nDetected Anomalies:")
    print(f"- Zero-fare tickets (Fare == 0): {zero_fare_count} passengers")
    print(f"- Extreme Fare outlier: max = {max_fare:.2f} (median = {df['Fare'].median():.2f})")
    print(f"- High missingness in Cabin: {cabin_missing_pct:.2f}%, Age: {age_missing_pct:.2f}%")

    # Multi-panel survival pattern plot
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # Panel 1: Survival by Sex
    sns.barplot(x="Sex", y="Survived", data=df, ax=axes[0, 0], palette=["#4C72B0", "#DD8452"], errorbar=None)
    axes[0, 0].set_title("Survival Rate by Sex", fontweight="bold")
    axes[0, 0].set_ylabel("Survival Rate")
    axes[0, 0].set_ylim(0, 1)
    for p in axes[0, 0].patches:
        axes[0, 0].annotate(f"{p.get_height()*100:.1f}%", (p.get_x() + p.get_width() / 2, p.get_height() + 0.02), ha="center", fontsize=9)

    # Panel 2: Survival by Pclass
    sns.barplot(x="Pclass", y="Survived", data=df, ax=axes[0, 1], palette="Blues_d", errorbar=None)
    axes[0, 1].set_title("Survival Rate by Passenger Class (Pclass)", fontweight="bold")
    axes[0, 1].set_ylabel("Survival Rate")
    axes[0, 1].set_ylim(0, 1)
    for p in axes[0, 1].patches:
        axes[0, 1].annotate(f"{p.get_height()*100:.1f}%", (p.get_x() + p.get_width() / 2, p.get_height() + 0.02), ha="center", fontsize=9)

    # Panel 3: Survival by Embarked
    sns.barplot(x="Embarked", y="Survived", data=df, ax=axes[1, 0], palette="Set2", errorbar=None)
    axes[1, 0].set_title("Survival Rate by Embarkation Port", fontweight="bold")
    axes[1, 0].set_ylabel("Survival Rate")
    axes[1, 0].set_ylim(0, 1)
    for p in axes[1, 0].patches:
        axes[1, 0].annotate(f"{p.get_height()*100:.1f}%", (p.get_x() + p.get_width() / 2, p.get_height() + 0.02), ha="center", fontsize=9)

    # Panel 4: Age Distribution by Survival
    sns.kdeplot(data=df, x="Age", hue="Survived", fill=True, common_norm=False, palette={0: "#C44E52", 1: "#4C72B0"}, ax=axes[1, 1])
    axes[1, 1].set_title("Age Density by Survival Status", fontweight="bold")
    axes[1, 1].set_xlabel("Age")

    plt.suptitle("Key Survival Patterns & Feature-Level Inferences", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "survival_patterns.png"))
    plt.close()
    print("Saved survival_patterns.png")


def generate_optional_plotly_charts(df: pd.DataFrame) -> None:
    """Optional: Generate interactive Plotly HTML charts when Plotly is installed."""
    try:
        import plotly.express as px

        fig_fare = px.box(
            df,
            x="Pclass",
            y="Fare",
            color="Survived",
            title="Interactive Fare Distribution by Passenger Class and Survival",
        )
        fig_fare.write_html(os.path.join(OUTPUTS_DIR, "interactive_fare_pclass.html"))

        fig_age = px.histogram(
            df.dropna(subset=["Age"]),
            x="Age",
            color="Survived",
            nbins=30,
            barmode="overlay",
            title="Interactive Age Distribution by Survival",
        )
        fig_age.write_html(os.path.join(OUTPUTS_DIR, "interactive_age_survival.html"))
        print("Saved interactive Plotly HTML charts in outputs/")
    except ImportError:
        print("Note: Plotly is not installed in this environment; skipped optional HTML charts.")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    generate_summary_statistics(df)
    plot_histograms_and_boxplots(df)
    plot_relationships(df)
    analyze_patterns_and_anomalies(df)
    generate_optional_plotly_charts(df)
    print("\nEDA PIPELINE COMPLETE!")


if __name__ == "__main__":
    main()
