import pandas as pd

# Load dataset
file_path = "train_dataset.csv"  
df = pd.read_csv(file_path)

# Cek jumlah missing value per kolom
missing_values = df.isnull().sum()

# Buat dataframe ringkasan
missing_values_df = pd.DataFrame({
    "Kolom": missing_values.index,
    "Jumlah Missing": missing_values.values,
    "Persentase Missing": (missing_values.values / len(df)) * 100
})

print(missing_values_df)
print("Total missing values:", df.isnull().sum().sum())
