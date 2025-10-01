import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Baca dataset
data = pd.read_csv('train_dataset.csv')

# Ambil kolom numerik
kolom_numerik = data.select_dtypes(include=np.number).columns.tolist()

# Copy data untuk cleaning
df_cleaned_iqr = data.copy()

# IQR Capping (handling outlier)
for col in kolom_numerik:
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1
    batas_bawah = Q1 - 1.5 * IQR
    batas_atas = Q3 + 1.5 * IQR
    df_cleaned_iqr[col] = np.where(df_cleaned_iqr[col] < batas_bawah, batas_bawah, df_cleaned_iqr[col])
    df_cleaned_iqr[col] = np.where(df_cleaned_iqr[col] > batas_atas, batas_atas, df_cleaned_iqr[col])

# --- Min-Max Scaling ---
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df_cleaned_iqr[kolom_numerik])

# Buat DataFrame hasil scaling
df_scaled = pd.DataFrame(scaled_data, columns=kolom_numerik)

# Gabungkan kembali dengan kolom non-numerik
df_final = pd.concat([df_scaled, df_cleaned_iqr.drop(columns=kolom_numerik)], axis=1)

print(df_final.describe())