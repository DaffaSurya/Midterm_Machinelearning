import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Baca dataset pakai pandas
data = pd.read_csv("train_dataset.csv")

# Buang kolom StudentID dan GradeClass (label)
X = data.drop(columns=["StudentID", "GradeClass"])

# Standarisasi
X_scaled = StandardScaler().fit_transform(X)

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Masukkan hasil PCA ke pandas DataFrame
pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
pca_df["GradeClass"] = data["GradeClass"]

# Visualisasi dengan matplotlib
plt.figure(figsize=(8,6))
for grade in pca_df["GradeClass"].unique():
    subset = pca_df[pca_df["GradeClass"] == grade]
    plt.scatter(subset["PC1"], subset["PC2"], label=f"Grade {grade}", alpha=0.6)

plt.title("PCA - Ekstraksi Fitur Dataset Student")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.show()