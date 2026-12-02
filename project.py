# ============================================================
# UNIVERSAL SUPERVISED MACHINE LEARNING PROJECT
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report,
    mean_absolute_error,mean_squared_error,r2_score)


file_path = input("Enter CSV file path: ")

if file_path.endswith(".csv"):
    df = pd.read_csv(file_path)
else:
    df = pd.read_excel(file_path)
print("=================")
print("First 5 Rows:")
print("=================")
print(df.head())

print("==================")
print("Dataset Shape:")
print("==================")
print(df.shape)

print("=================")
print("Data Types:")
print("=================")
print(df.dtypes)

print("===================")
print("Missing Values:")
print("===================")
print(df.isnull().sum())

print("================")
print("Summary:")
print("================")
print(df.describe())

numeric_data = df.select_dtypes(include=np.number)

plt.figure(figsize=(8, 6))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# =========================================
# STEP 4 - REMOVE DUPLICATES
# =========================================

df = df.drop_duplicates()

print("=======================================")
print("Shape after removing duplicates:")
print("========================================")
print(df.shape)

# =========================================
# STEP 5 - SELECT TARGET
# =========================================

print("======================")
print("Available Columns:")
print("=======================")
print(df.columns.tolist())

target = input("Enter the target column: ")

# =========================================
# STEP 6 - HANDLE MISSING VALUES
# =========================================

df = df.dropna(subset=[target])

for column in df.columns:
    if df[column].isnull().sum() > 0:
        if df[column].dtype == "object":
            df[column] = df[column].fillna(df[column].mode()[0])
        else:
            df[column] = df[column].fillna(df[column].mean())


# =========================================
# STEP 7 - CONVERT CATEGORICAL COLUMNS
# =========================================

df = pd.get_dummies(df, drop_first=True)

# =========================================
# STEP 8 - CREATE X AND y
# =========================================

x = df.drop(target, axis=1)

y = df[target]

print("X shape:", x.shape)
print("y shape:", y.shape)

# =========================================
# STEP 9 - TRAIN TEST SPLIT
# =========================================

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)

print("Training rows:", len(x_train))
print("Testing rows:", len(x_test))

# =========================================
# STEP 10 - SCALE DATA
# =========================================

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)

x_test = scaler.transform(x_test)

# =========================================
# STEP 11 - CREATE MODELS
# =========================================

models = {"Linear Regression": LinearRegression(),"Ridge": Ridge(alpha=1.0),
          "Lasso": Lasso(alpha=0.1),"Decision Tree": DecisionTreeRegressor(random_state=42),
          "Random Forest": RandomForestRegressor(n_estimators=100,random_state=42)}

# =========================================
# STEP 12 - TRAIN AND EVALUATE
# =========================================
results = []
for name, model in models.items():
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    results.append([name,mae,mse,rmse,r2])

# =========================================
# STEP 13 - SHOW RESULTS
# =========================================
results_df = pd.DataFrame(results,columns=["Model", "MAE", "MSE", "RMSE", "R2"])
results_df = results_df.sort_values(by="R2",ascending=False)

print("================================")
print("REGRESSION RESULTS")
print("================================")
print(results_df.to_string(index=False))


# =========================================
# STEP 14 - GET BEST MODEL
# =========================================

best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

print("Best Model:", best_model_name)


# =========================================
# STEP 15 - ACTUAL VS PREDICTED
# =========================================

y_pred = best_model.predict(x_test)
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted")
plt.show()


# =========================================
# STEP 16 - MODEL COMPARISON
# =========================================
plt.figure(figsize=(8, 5))
sns.barplot(data=results_df,x="R2",y="Model")
plt.title("R2 Score Comparison")
plt.show()