import pandas as pd
import numpy as np
import pickle

# Load dataset
df = pd.read_csv("laptop_price.csv", encoding='latin1')

# =========================
# DATA PREPROCESSING
# =========================
df['Ram'] = df['Ram'].str.replace('GB', '').astype(int)
df['Weight'] = df['Weight'].str.replace('kg', '').astype(float)

df.drop(columns=['laptop_ID'], inplace=True)

# Feature Engineering
df['Cpu brand'] = df['Cpu'].apply(lambda x: x.split()[0])
df['Gpu brand'] = df['Gpu'].apply(lambda x: x.split()[0])

# Touchscreen & IPS
df['Touchscreen'] = df['ScreenResolution'].apply(lambda x: 1 if 'Touch' in x else 0)
df['Ips'] = df['ScreenResolution'].apply(lambda x: 1 if 'IPS' in x else 0)

# Resolution
df['X_res'] = df['ScreenResolution'].apply(lambda x: x.split()[-1].split('x')[0])
df['Y_res'] = df['ScreenResolution'].apply(lambda x: x.split()[-1].split('x')[1])
df['X_res'] = df['X_res'].astype(int)
df['Y_res'] = df['Y_res'].astype(int)

# PPI
df['ppi'] = ((df['X_res']**2 + df['Y_res']**2)**0.5) / df['Inches']

# Memory
df['SSD'] = df['Memory'].apply(lambda x: 1 if 'SSD' in x else 0)
df['HDD'] = df['Memory'].apply(lambda x: 1 if 'HDD' in x else 0)

# Drop unused
df.drop(columns=['Cpu','Gpu','ScreenResolution','Memory','Product'], inplace=True)

# Encoding
df_encoded = pd.get_dummies(df, drop_first=True)

# Split
X = df_encoded.drop(columns=['Price_euros'])
y = df_encoded['Price_euros']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Save model + columns
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(X.columns, open('columns.pkl', 'wb'))

print("✅ Model Saved Successfully") 