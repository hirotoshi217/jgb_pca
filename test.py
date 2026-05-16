import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# =========================
# 1. CSV読み込み
# =========================

from pathlib import Path
import pandas as pd

# このPythonファイルが置かれているフォルダー
script_dir = Path(__file__).resolve().parent

# test.py と同じフォルダーにある jgbcm_all.csv を読む
file_path = script_dir / "jgbcm_all.csv"

print("Looking for CSV at:")
print(file_path)

df = pd.read_csv(file_path, encoding="cp932")
# 念のため、列名の前後スペースを削除
df.columns = df.columns.str.strip()

print("Raw data:")
print(df.head())
print("\nColumns:")
print(df.columns.tolist())


# =========================
# 2. 数値化
# =========================
# 文字列として読まれている場合に備えて、すべて数値に変換

df = df.apply(pd.to_numeric, errors="coerce")

# 欠損値がある行を落とす
df = df.dropna()

print("\nCleaned data shape:", df.shape)


# =========================
# 3. 単位変換
# =========================
# CSV内の 1.0 = 1% = 100bp
# したがって bp に直すなら ×100

dy_bp = df * 100

print("\nYield changes in bp:")
print(dy_bp.head())


# =========================
# 4. PCA
# =========================
# ここでは「標準化なし」でPCAを行う
# 理由：
# 債券カーブPCAでは、各年限のbp変化そのものの共分散構造を見ることが多いため。
# 標準化すると、各年限のボラ差を消して相関構造を見ることになる。

pca = PCA(n_components=3)
pc_scores = pca.fit_transform(dy_bp)

loadings = pd.DataFrame(
    pca.components_.T,
    index=dy_bp.columns,
    columns=["PC1_Level", "PC2_Slope", "PC3_Curvature"]
)

explained = pd.Series(
    pca.explained_variance_ratio_,
    index=["PC1_Level", "PC2_Slope", "PC3_Curvature"]
)

pc_scores_df = pd.DataFrame(
    pc_scores,
    columns=["PC1_Level", "PC2_Slope", "PC3_Curvature"],
    index=dy_bp.index
)


# =========================
# 5. 結果表示
# =========================

print("\nExplained variance ratio:")
print(explained)

print("\nCumulative explained variance:")
print(explained.cumsum())

print("\nLoadings:")
print(loadings)

print("\nPC scores:")
print(pc_scores_df.head())


# =========================
# 6. Loadingをグラフ化
# =========================

plt.figure(figsize=(10, 6))

for col in loadings.columns:
    plt.plot(loadings.index, loadings[col], marker="o", label=col)

plt.axhline(0, linewidth=0.8)
plt.title("PCA Loadings of JGB Yield Curve Changes")
plt.xlabel("Tenor")
plt.ylabel("Loading")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# =========================
# 7. Explained varianceをグラフ化
# =========================

plt.figure(figsize=(8, 5))
plt.bar(explained.index, explained.values)
plt.title("Explained Variance Ratio")
plt.ylabel("Explained Variance Ratio")
plt.grid(axis="y")
plt.tight_layout()
plt.show()


# =========================
# 8. PC Scoreをグラフ化
# =========================
# 下に行くほど現在に近いので、indexの小さい方が過去、大きい方が現在

plt.figure(figsize=(10, 6))

for col in pc_scores_df.columns:
    plt.plot(pc_scores_df.index, pc_scores_df[col], label=col)

plt.axhline(0, linewidth=0.8)
plt.title("PC Scores Over Time")
plt.xlabel("Time Index")
plt.ylabel("PC Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# =========================
# 9. CSVとして保存
# =========================

loadings.to_csv("jgb_pca_loadings.csv", encoding="utf-8-sig")
explained.to_csv("jgb_pca_explained_variance.csv", encoding="utf-8-sig")
pc_scores_df.to_csv("jgb_pca_scores.csv", encoding="utf-8-sig")

print("\nSaved files:")
print("jgb_pca_loadings.csv")
print("jgb_pca_explained_variance.csv")
print("jgb_pca_scores.csv")