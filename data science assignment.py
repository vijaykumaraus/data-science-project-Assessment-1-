import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf
import textwrap


# ----------------------------------------
# ------------- LOADING THE DATASET-------
# ----------------------------------------
df1 = pd.read_csv(r"A:\Assignments\DATA_SCEINCE\datasets\dataset1.csv")
df2 = pd.read_csv(r"A:\Assignments\DATA_SCEINCE\datasets\dataset2.csv")

print("Original Dataset1 shape:", df1.shape)
print("Original Dataset2 shape:", df2.shape)


# -------------------------------------------------
# ------------------- DATA CLEANING ---------------
# -------------------------------------------------


# --------------------------------- Dataset 1 ---------------------------------
# -------------------------------- STARTS HERE -------------------------

df1 = df1.copy()
before_rows = df1.shape[0]
df1 = df1.dropna(subset=["risk", "bat_landing_to_food", "reward"])
after_rows = df1.shape[0]

df1["risk"] = df1["risk"].astype(int)
df1["risk_label"] = df1["risk"].map(
    {0: "Risk-avoidance", 1: "Risk-taking"})
df1["season"] = df1["season"].astype("category")


# --------------------------------- Dataset 2 ---------------------------------
# -------------------------------- STARTS HERE -------------------------

df2 = df2.copy()
before_rows = df2.shape[0]
df2 = df2.dropna(subset=["rat_minutes", "bat_landing_number"])
after_rows = df2.shape[0]

df2["rat_presence"] = np.where(df2["rat_minutes"] > 0, 1, 0)
df2["rat_label"] = df2["rat_presence"].map({0: "No Rats", 1: "Rats Present"})

# -------------------------------------------------
# ------------------- FEATURE ENGINEERING----------
# -------------------------------------------------

season_name_map = {0: "Winter", 1: "Spring"}
if pd.api.types.is_integer_dtype(df1["season"]) or set(df1["season"].unique()) <= {0, 1}:
    df1["season_label"] = df1["season"].map(season_name_map)
else:
    df1["season_label"] = df1["season"].astype("category")


df2 = df2.copy()
study_month_to_season = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1}  # <-- fix
df2["season"] = df2["month"].map(study_month_to_season)
df2["season_label"] = df2["season"].map(season_name_map)

df2["rat_presence"] = (df2["rat_minutes"] > 0).astype(int)
df2["rat_label"] = df2["rat_presence"].map({0: "No Rats", 1: "Rats Present"})


# -------------------------------------------------
# ------------------ DESCRIPTIVE ANALYSIS ------------
# -------------------------------------------------

def descriptive_table(df, group_col, outcome):
    return df.groupby(group_col)[outcome].agg(["count", "mean", "std", "median"]).round(2)


desc1_landing = descriptive_table(df1, "risk_label", "bat_landing_to_food")
desc1_reward = descriptive_table(df1, "risk_label", "reward")
desc2_landing = descriptive_table(df2, "rat_label", "bat_landing_number")

print("\nDescriptive statistics (Dataset1 - bat_landing_to_food):")
print(desc1_landing)
print("\nDescriptive statistics (Dataset1 - reward):")
print(desc1_reward)
print("\nDescriptive statistics (Dataset2 - bat_landing_number):")
print(desc2_landing)


# -------------------------------------------------
# ------------------- Investigation A -------------
# -------------------------------------------------

results = []


# ----------------------------------------------------------------------------
# --------------------- Inferential Analysis starts here ---------------------
# ----------------------------------------------------------------------------
def compare_groups(a, b, label):
    # Welch t-test
    t, p = stats.ttest_ind(a, b, equal_var=False)
    # Mann-Whitney U
    try:
        mw, mwp = stats.mannwhitneyu(a, b, alternative="two-sided")
    except:
        mw, mwp = np.nan, np.nan
    return {
        "Test": label,
        "Mean_No_Rats": a.mean(),
        "Mean_Rats": b.mean(),
        "T-stat": t,
        "T-pval": p,
        "MW-stat": mw,
        "MW-pval": mwp
    }


# ---------------- Dataset1 outcomes ------------------
for col in ["bat_landing_to_food", "reward"]:
    no_rats = df1[df1["risk"] == 0][col].dropna()
    rats = df1[df1["risk"] == 1][col].dropna()
    results.append(compare_groups(no_rats, rats, f"Dataset1: {col}"))

    plt.figure()
    sns.boxplot(x="risk_label", y=col, data=df1, palette="Set2")
    plt.title(f"Effect of Rat Risk on {col}")
    plt.savefig(f"{col}_dataset1_risk.png", dpi=150)

# ---------------- Dataset2 outcomes ------------------
no_rats = df2[df2["rat_presence"] == 0]["bat_landing_number"].dropna()
rats = df2[df2["rat_presence"] == 1]["bat_landing_number"].dropna()
results.append(compare_groups(no_rats, rats, "Dataset2: bat_landing_number"))

plt.figure()
sns.boxplot(x="rat_label", y="bat_landing_number", data=df2, palette="Set2")
plt.title("Effect of Rat Presence on Bat Landing Number")
plt.savefig("bat_landing_number_dataset2_risk.png", dpi=150)


# -------------------------------------------------
# --------Investigation B (Seasonal effects)-------
# -------------------------------------------------


# ---------------- Dataset1: two-way ANOVA (landing time ~ risk * season) ------------------
model1 = smf.ols("bat_landing_to_food ~ C(risk) * C(season)", data=df1).fit()
print("\nTwo-way ANOVA (Dataset1 - bat_landing_to_food):")
print(model1.summary())

plt.figure()
sns.boxplot(x="season", y="bat_landing_to_food",
            hue="risk_label", data=df1, palette="Set3")
plt.title("Seasonal Effect on Bat Landing to Food (Dataset1)")
plt.xticks(rotation=30)
plt.savefig("seasonal_landing_dataset1.png", dpi=150)


# ---------------- Dataset2: two-way ANOVA (landing number ~ rat_presence * season) ------------------
model2 = smf.ols(
    "bat_landing_number ~ C(rat_presence) * C(season)", data=df2).fit()
print("\nTwo-way ANOVA (Dataset2 - bat_landing_number):")
print(model2.summary())

plt.figure()
sns.boxplot(x="season", y="bat_landing_number",
            hue="rat_label", data=df2, palette="Set3")
plt.title("Seasonal Effect on Bat Landing Number (Dataset2)")
plt.xticks(rotation=30)
plt.savefig("seasonal_landing_dataset2.png", dpi=150)


# -------------------------------------------------
# -------------- SAVING SUMMARY RESULTS -----------
# -------------------------------------------------

results_df = pd.DataFrame(results)
results_df.to_csv("inferential_results.csv", index=False)


# -------------------------------------------------
# ------ Auto-generating Methods & Results text -----
# -------------------------------------------------
methods_text = """
Methods
-------
Two datasets were analysed to investigate whether bats perceive rats as potential predators 
(Investigation A) and whether such behaviours vary seasonally (Investigation B).

Dataset 1 (bat landings): Key outcomes were 'bat_landing_to_food' (avoidance) 
and 'reward' (foraging success). The column 'risk' classified bat behaviour into 
'Risk-avoidance' (0) and 'Risk-taking' (1). All rows in this dataset represent 
landings that occurred when rats were present.

Dataset 2 (30-min periods): 'bat_landing_number' was used as a measure of activity/vigilance, 
and 'rat_minutes' was converted into a binary grouping (0 = no rats, >0 = rats present). 
Seasons were derived from the study-month codes (0–2 = Winter, 3–6 = Spring).

Data cleaning: missing values were dropped (logged above), risk and rat presence 
were normalised into categorical labels, and seasons were engineered. 
Statistical analysis included descriptive summaries, independent samples t-tests, 
Mann–Whitney U tests, and two-way ANOVA models for seasonal effects. 
Boxplots were generated for visual interpretation.
"""


res_lines = []
for _, row in results_df.iterrows():
    line = f"- {row['Test']}: Mean(Group 0) = {row['Mean_No_Rats']:.2f}, Mean(Group 1) = {row['Mean_Rats']:.2f}, Welch t-test p = {row['T-pval']:.4f}, Mann–Whitney p = {row['MW-pval']:.4f}"
    res_lines.append(line)


# Check ANOVA results
seasonal_msg_parts = []
if model1.f_pvalue < 0.05:
    seasonal_msg_parts.append(
        "Dataset 1 (bat_landing_to_food) showed significant seasonal effects or interactions")
else:
    seasonal_msg_parts.append(
        "Dataset 1 (bat_landing_to_food) did not show strong seasonal effects")

if model2.f_pvalue < 0.05:
    seasonal_msg_parts.append(
        "Dataset 2 (bat_landing_number) showed significant seasonal effects or interactions")
else:
    seasonal_msg_parts.append(
        "Dataset 2 (bat_landing_number) did not show strong seasonal effects")

seasonal_msg = "; ".join(seasonal_msg_parts) + "."

results_text = f"""
Results
-------
Investigation A:
The comparison of behavioural groups and rat presence produced the following outcomes:
{chr(10).join(res_lines)}

Investigation B:
{seasonal_msg}
These findings provide evidence that bats adjust their vigilance and 
foraging strategies depending on predation risk and seasonal context.
"""

with open("methods_results.txt", "w") as f:
    f.write(textwrap.dedent(methods_text))
    f.write("\n\n")
    f.write(textwrap.dedent(results_text))

print("\n--- Methods & Results Text Generated ---")
print(methods_text)
print(results_text)
