"""Day 2 - Task 2: Exploratory Data Visualizations"""

# %% [markdown]
# # Day 2 - Task 2: Exploratory Data Visualizations
# **Goal:** plot visual correlations, feature heatmaps and distribution curves, and save the charts as image files.
#
# Dataset: the classic **Wine** dataset that ships with scikit-learn (178 samples, 13 chemical features, 3 wine classes).

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine

sns.set_theme(style="whitegrid", context="notebook")
os.makedirs("charts", exist_ok=True)

wine = load_wine(as_frame=True)
df = wine.frame.copy()
df["target_name"] = df["target"].map(dict(enumerate(wine.target_names)))
print("Shape:", df.shape)
print("\nClass counts:\n", df["target_name"].value_counts())
print("\nMissing values:", int(df.isna().sum().sum()))
df[["alcohol", "malic_acid", "flavanoids", "color_intensity", "proline", "target_name"]].head(4)

# %%
df.drop(columns=["target", "target_name"]).describe().T.round(2).head(8)

# %% [markdown]
# ## 1. Distribution curves (histogram + KDE) per wine class

# %%
features = ["alcohol", "flavanoids", "color_intensity", "proline"]
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.ravel(), features):
    sns.histplot(data=df, x=col, hue="target_name", kde=True, stat="density",
                 common_norm=False, element="step", ax=ax)
    ax.set_title(f"Distribution of {col}")
plt.tight_layout()
plt.savefig("charts/01_distribution_curves.png", dpi=150)
plt.show()

# %% [markdown]
# ## 2. Correlation heatmap of all features

# %%
corr = df.drop(columns="target_name").corr()
mask = np.triu(np.ones(corr.shape, dtype=bool))
plt.figure(figsize=(10, 8))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            linewidths=0.5, annot_kws={"size": 7}, cbar_kws={"shrink": 0.8})
plt.title("Feature correlation heatmap (Wine dataset)")
plt.tight_layout()
plt.savefig("charts/02_correlation_heatmap.png", dpi=150)
plt.show()

# %%
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().dropna()
top_pairs = upper.reindex(upper.abs().sort_values(ascending=False).index).head(6)
print("Strongest feature-to-feature correlations:\n")
print(top_pairs.round(3).to_string())

# %% [markdown]
# ## 3. Which features relate most to the wine class?

# %%
target_corr = corr["target"].drop("target").sort_values()
plt.figure(figsize=(8, 5.5))
plt.barh(target_corr.index, target_corr.values,
         color=["tab:green" if v > 0 else "tab:red" for v in target_corr.values])
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Correlation of each feature with the wine class label (0, 1, 2)")
plt.xlabel("correlation coefficient")
plt.tight_layout()
plt.savefig("charts/03_correlation_with_target.png", dpi=150)
plt.show()
print("Highest positive:", target_corr.idxmax(), round(target_corr.max(), 3))
print("Highest negative:", target_corr.idxmin(), round(target_corr.min(), 3))

# %% [markdown]
# ## 4. Pair plot of the most informative features

# %%
g = sns.pairplot(df[features + ["target_name"]], hue="target_name", corner=True, height=2.2,
                 plot_kws={"s": 18, "alpha": 0.7})
g.figure.suptitle("Pair plot of four key features", y=1.02)
g.savefig("charts/04_pairplot.png", dpi=130)
plt.show()

# %% [markdown]
# ## 5. Box plots and a scatter plot with regression line

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, col in zip(axes, features):
    sns.boxplot(data=df, x="target_name", y=col, hue="target_name", legend=False, ax=ax)
    ax.set_title(col)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig("charts/05_boxplots_by_class.png", dpi=150)
plt.show()

# %%
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="flavanoids", y="total_phenols", hue="target_name", s=45)
sns.regplot(data=df, x="flavanoids", y="total_phenols", scatter=False, color="black",
            line_kws={"linewidth": 1.5, "linestyle": "--"})
r = df["flavanoids"].corr(df["total_phenols"])
plt.title(f"Flavanoids vs total phenols (r = {r:.2f})")
plt.tight_layout()
plt.savefig("charts/06_scatter_regression.png", dpi=150)
plt.show()
print("Class-wise feature means:\n")
print(df.groupby("target_name")[features].mean().round(2).to_string())

# %%
print("Charts saved in the charts/ folder:")
for f in sorted(os.listdir("charts")):
    print(" -", f, f"({os.path.getsize('charts/' + f) // 1024} KB)")

# %% [markdown]
# ## Insights
# - Flavanoids, total phenols and OD280 are strongly correlated with each other and with the wine class.
# - Proline and alcohol separate class_0 from the other two classes clearly.
# - Colour intensity separates class_1 from class_2.
# - The heatmap and pair plot show which features are redundant (high correlation), useful when selecting features for a model.
