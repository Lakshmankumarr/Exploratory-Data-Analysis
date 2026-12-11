# Task 2: Exploratory Data Analysis (EDA) — Titanic Dataset

**Elevate Labs — AI & ML Internship**

## Objective
Understand raw data using descriptive statistics, visualizations, correlation analysis, and pattern/anomaly detection before modeling.

## Tools & Libraries
- **Python 3**
- **Pandas & NumPy** — Summary statistics, skewness, grouping, and correlation matrices
- **Matplotlib & Seaborn** — Histograms, boxplots, heatmaps, pairplots, and survival pattern charts
- **Plotly** — Optional interactive HTML charts when installed locally

## Repository Structure
```
elevate-labs-task2-eda/
├── data/
│   └── Titanic-Dataset.csv
├── outputs/
│   ├── summary_statistics.csv
│   └── correlation_matrix.csv
├── screenshots/
│   ├── histograms_numeric.png
│   ├── boxplots_numeric.png
│   ├── correlation_heatmap.png
│   ├── pairplot_features.png
│   └── survival_patterns.png
├── src/
│   └── eda_analysis.py
├── requirements.txt
└── README.md
```

## Key Findings & Feature-Level Inferences

1. **Summary Statistics & Skewness**
   - **Dataset Size:** `891` passengers across `12` columns. Overall survival rate is `38.38%`.
   - **`Age`:** Mean `29.70`, Median `28.00`, Std `14.53`, mild positive skew (`0.39`), with `177` missing values (`19.87%`).
   - **`Fare`:** Mean `32.20`, Median `14.45`, Std `49.69`, heavily right-skewed (`4.79`), ranging from `0.00` to `512.33`.
   - **`SibSp` & `Parch`:** Strongly right-skewed (`3.70` and `2.75`), showing most passengers traveled alone (`median = 0`).

   ![Numeric Histograms](screenshots/histograms_numeric.png)
   ![Numeric Boxplots](screenshots/boxplots_numeric.png)

2. **Feature Relationships (Correlation & Pairplot)**
   - **`Pclass` vs. `Fare` (`r = -0.55`):** Strongest linear relationship—1st-class tickets cost substantially more than 3rd-class tickets.
   - **`Pclass` vs. `Survived` (`r = -0.34`) & `Fare` vs. `Survived` (`r = +0.26`):** Higher-class and higher-fare passengers had noticeably higher survival rates.
   - **`SibSp` vs. `Parch` (`r = +0.42`):** Larger sibling/spouse groups tended to travel with parents/children as families.

   ![Correlation Heatmap](screenshots/correlation_heatmap.png)
   ![Pairplot of Features](screenshots/pairplot_features.png)

3. **Patterns, Trends & Anomalies**
   - **Gender Gap:** Female survival was `74.20%` vs. `18.89%` for males.
   - **Class Gradient:** Survival dropped sharply by class—1st Class (`62.96%`), 2nd Class (`47.28%`), 3rd Class (`24.24%`).
   - **Embarkation Port:** Passengers embarking at Cherbourg (`C`) survived at `55.36%` compared to Queenstown (`Q`: `38.96%`) and Southampton (`S`: `33.70%`), reflecting higher 1st-class representation at `C`.
   - **Anomalies:** `15` passengers recorded a `Fare` of `0.00`, `Fare` has an extreme upper outlier of `512.33`, and `Cabin` is `77.10%` missing (`687` nulls).

   ![Survival Patterns](screenshots/survival_patterns.png)

## How to Run
```bash
pip install -r requirements.txt
python src/eda_analysis.py
```

---

## Interview Questions & Answers

1. **What is the purpose of EDA?**
   - EDA (Exploratory Data Analysis) summarizes the main characteristics of a dataset using statistics and visuals to understand distributions, uncover relationships, spot missing values or anomalies, and guide feature engineering and model selection.

2. **How do boxplots help in understanding a dataset?**
   - Boxplots display the five-number summary (minimum, Q1, median, Q3, maximum), interquartile spread (`IQR = Q3 - Q1`), skewness (asymmetry around the median), and individual outliers beyond `1.5 × IQR` at a glance.

3. **What is correlation and why is it useful?**
   - Correlation measures the strength and direction of a linear relationship between two numeric variables (ranging from `-1` to `+1`). It helps identify predictive features for the target and detect redundant, highly correlated predictors.

4. **How do you detect skewness in data?**
   - **Visually:** Histograms, KDE plots, and boxplots (long tail or off-center median).
   - **Numerically:** Computing `.skew()` (values near `0` are symmetric; `> +1` or `< -1` indicate strong skew) and comparing mean vs. median (`mean > median` suggests right skew).

5. **What is multicollinearity?**
   - Multicollinearity occurs when two or more independent features are strongly correlated with each other (e.g., high VIF or `|r| > 0.8`), making linear model coefficients unstable and harder to interpret.

6. **What tools do you use for EDA?**
   - **Python:** `Pandas` and `NumPy` for aggregations and statistics; `Matplotlib` and `Seaborn` for static plots; `Plotly` for interactive visualizations.

7. **Can you explain a time when EDA helped you find a problem?**
   - During Titanic EDA, inspecting `Fare` histograms and boxplots revealed extreme right-skewness (`skew = 4.79`), an outlier at `512.33`, and `15` passengers with `Fare = 0.00`, while missingness checks flagged `77.10%` nulls in `Cabin`—preventing unscaled or noisy features from distorting downstream models.

8. **What is the role of visualization in ML?**
   - Visualization makes complex patterns, class imbalances, non-linear relationships, outliers, and model errors immediately interpretable, ensuring data quality before training and clear communication of results afterward.
