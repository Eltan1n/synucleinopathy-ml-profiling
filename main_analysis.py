
#%%

import pandas as pd

# Örnek olarak Mitophagy klasöründeki bir dosyayı okutalım.
# DİKKAT: Aşağıdaki dosya adını ve uzantısını kendi dosyana göre güncellemelisin.
dosya_yolu = "Tabular_lysoXmito(Mitophagy)/DOSYA_ADI_BURAYA.csv" 

# Dosyayı oku (Eğer dosya Excel ise read_csv yerine read_excel kullanmalısın)
df = pd.read_csv(dosya_yolu)

# Verisetinin genel yapısını ve sütun isimlerini görelim
print("--- Veri Seti Bilgileri ---")
print(df.info())

print("\n--- İlk 5 Satır ---")
print(df.head())

#%%
"""
Step 1 - Exploratory Data Analysis
Dataset: Single-cell high-content imaging data, alpha-synuclein aggregation model
Conditions: CONTROL vs 3xSNCA (SNCA triplication) vs OLIGOMER (exogenous a-syn PFF treatment)
Plates: 1, 2, 3

Update DATA_DIR below to point at the folder containing your 9 .xlsx files
and the legend file.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 200)

# ---------------------------------------------------------------------------
# 1. CONFIG - map each file to its (Plate, Condition) label
# ---------------------------------------------------------------------------
DATA_DIR = Path(".")  # <-- change to wherever your files live

FILES = {
    "AggregationPLATE1_livecell_CONTROL.xlsx":  (1, "CONTROL"),
    "AggregationPLATE1_livecell_3xSNCA.xlsx":   (1, "3xSNCA"),
    "AggregationPLATE1_livecell_OLIGOMER.xlsx": (1, "OLIGOMER"),
    "AggregationPLATE2_livecell_CONTROL.xlsx":  (2, "CONTROL"),
    "AggregationPLATE2_livecell_3xSNCA.xlsx":   (2, "3xSNCA"),
    "AggregationPLATE2_livecell_OLIGOMER.xlsx": (2, "OLIGOMER"),
    "AggregationPLATE3_livecell_CONTROL.xlsx":  (3, "CONTROL"),
    "AggregationPLATE3_livecell_3xSNCA.xlsx":   (3, "3xSNCA"),
    "AggregationPLATE3_livecell_OLIGOMER.xlsx": (3, "OLIGOMER"),
}

LEGEND_FILE = "legend_anal1_aggregate.xlsx"

# ---------------------------------------------------------------------------
# 2. LOAD + TAG each file, then concatenate into one single-cell master table
# ---------------------------------------------------------------------------
frames = []
for fname, (plate, condition) in FILES.items():
    fpath = DATA_DIR / fname
    df = pd.read_excel(fpath)
    df["Condition"] = condition          # <-- this becomes our ML target
    df["Plate"] = plate                  # <-- keep as a batch/blocking variable
    df["SourceFile"] = fname
    frames.append(df)

data = pd.concat(frames, ignore_index=True)
print(f"Master table shape: {data.shape}")
print(f"Total single cells: {len(data):,}  |  Files merged: {len(frames)}")

# Sanity check: are the 58 original columns identical across all 9 files?
col_sets = [set(pd.read_excel(DATA_DIR / f).columns) for f in FILES]
print("All files share identical columns:", all(cs == col_sets[0] for cs in col_sets))

# ---------------------------------------------------------------------------
# 3. STRUCTURE: dtypes, id vs. feature columns
# ---------------------------------------------------------------------------
print("\n--- Column dtypes ---")
print(data.dtypes.value_counts())

# Columns that are experimental metadata / identifiers, NOT biological features.
# These should be excluded from the ML feature matrix in Step 2.
META_COLS = [
    "ScreenName", "ScreenID", "PlateName", "PlateID", "MeasurementDate",
    "MeasurementID", "WellName", "Timepoint", "Field", "Column", "Row",
    "Y", "X", "Bounding Box", "Object Number", "SourceFile", "Plate",
]
feature_cols = [c for c in data.columns if c not in META_COLS + ["Condition"]]
print(f"\n{len(feature_cols)} candidate biological feature columns "
      f"(out of {data.shape[1]} total columns).")

# 'Dead Cells' is worth flagging explicitly rather than silently dropping:
dead_vals = data["Live cells - Dead Cells"].unique()
print(f"\n'Live cells - Dead Cells' unique values: {dead_vals} "
      "-> constant column (these files are pre-gated to live cells only), "
      "so it carries no predictive information and will be dropped as a feature.")
feature_cols.remove("Live cells - Dead Cells")

# ---------------------------------------------------------------------------
# 4. TARGET VARIABLE
# ---------------------------------------------------------------------------
# There is no explicit "label" column in the raw data - Condition is derived
# from which file a cell came from. This is the natural target for a baseline
# classifier: predict a single cell's disease/treatment condition
# (CONTROL / 3xSNCA / OLIGOMER) from its morphological + intensity profile.
print("\n--- Target variable: Condition ---")
print(data["Condition"].value_counts())
print("\nCells per Plate x Condition (checking for batch imbalance):")
print(pd.crosstab(data["Plate"], data["Condition"]))

# ---------------------------------------------------------------------------
# 5. MISSING VALUES
# ---------------------------------------------------------------------------
missing = data[feature_cols].isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("\n--- Missing values (feature columns only) ---")
if missing.empty:
    print("No missing values in feature columns.")
else:
    print(missing)
    print(
        "\nNote: 'Relative Spot Intensity' columns are ratios computed only "
        "when a cell has >=1 detected mitochondrial/lysosomal spot. NaN here "
        "is biologically meaningful ('no spots detected'), not random noise - "
        "handle with a flag/indicator column or condition-aware imputation, "
        "not naive mean-fill."
    )

# ---------------------------------------------------------------------------
# 6. DESCRIPTIVE STATS BY CONDITION (grouped by biological category)
# ---------------------------------------------------------------------------
legend = pd.read_excel(DATA_DIR / LEGEND_FILE)
print("\n--- Feature categories (from legend file) ---")
print(legend["category"].value_counts())

key_features = [
    "Live cells - Intensity TMRM in Cytoplasm Alexa 568 Mean",   # mitochondrial membrane potential
    "Live cells - Number of Spots",                              # mitochondrial spot count
    "Live cells - Intensity Lysotracker in Cytoplasm  Mean",     # lysosomal activity
    "Live cells - Nucleus Area [µm²]",                           # nuclear morphology
    "Live cells - Sytox Green Mean",                             # membrane integrity / stress marker
]
print("\n--- Mean of key biological readouts, by Condition ---")
print(data.groupby("Condition")[key_features].mean().T)

# ---------------------------------------------------------------------------
# 7. VISUAL EDA
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid")

# 7a. Class balance
plt.figure(figsize=(5, 4))
sns.countplot(data=data, x="Condition", order=["CONTROL", "3xSNCA", "OLIGOMER"])
plt.title("Cell count per Condition")
plt.tight_layout()
plt.savefig("eda_class_balance.png", dpi=150)
plt.close()

# 7b. Distribution of key features across conditions
fig, axes = plt.subplots(len(key_features), 1, figsize=(7, 4 * len(key_features)))
for ax, feat in zip(axes, key_features):
    sns.violinplot(
        data=data, x="Condition", y=feat,
        order=["CONTROL", "3xSNCA", "OLIGOMER"], ax=ax
    )
    ax.set_title(feat)
plt.tight_layout()
plt.savefig("eda_key_feature_distributions.png", dpi=150)
plt.close()

# 7c. Correlation heatmap among numeric features (helps flag redundant/collinear features)
plt.figure(figsize=(14, 12))
corr = data[feature_cols].corr(numeric_only=True)
sns.heatmap(corr, cmap="coolwarm", center=0, xticklabels=False, yticklabels=False)
plt.title("Feature correlation matrix")
plt.tight_layout()
plt.savefig("eda_correlation_heatmap.png", dpi=150)
plt.close()

print("\nSaved: eda_class_balance.png, eda_key_feature_distributions.png, "
      "eda_correlation_heatmap.png")

# ---------------------------------------------------------------------------
# 8. Save merged master table for downstream steps (ML model, tuning, etc.)
# ---------------------------------------------------------------------------
data.to_csv("aggregation_master_singlecell.csv", index=False)
print("\nSaved merged dataset -> aggregation_master_singlecell.csv")
print(f"Final shape: {data.shape}")
# %%
