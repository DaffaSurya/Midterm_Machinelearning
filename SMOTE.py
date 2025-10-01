import pandas as pd
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt

data = pd.read_csv("train_dataset.csv")

X = data.drop("Gender", axis=1)
y = data["Gender"]

print("Sebelum SMOTE:", y.value_counts())

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print("Sesudah SMOTE:", y_resampled.value_counts())

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
y.value_counts().plot(kind="bar", ax=axs[0], title="Sebelum SMOTE")
y_resampled.value_counts().plot(kind="bar", ax=axs[1], title="Sesudah SMOTE")
plt.show()
