import pandas as pd
from sklearn.model_selection import train_test_split 

data = pd.read_csv("students_performance.csv")

x = data.drop("Gender", axis=1)
y = data["Gender"]

X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Gabungkan kembali fitur + label untuk data training
train_data = pd.concat([X_train, y_train], axis=1)

# 5. Simpan data training ke CSV baru
train_data.to_csv("train_dataset.csv", index=False)

print("Data training berhasil disimpan ke 'train_dataset.csv'")
print(train_data.head())    