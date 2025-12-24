import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


try:
   
    data = pd.read_csv("housing.csv")
    print("Loaded housing.csv")

    if "median_house_value" in data.columns:
        target_col = "median_house_value"
    elif "MedHouseVal" in data.columns:
        target_col = "MedHouseVal"
    else:
        raise ValueError("Target column not found")

except:
    
    housing = fetch_california_housing(as_frame=True)
    data = housing.frame
    target_col = "MedHouseVal"
    print("Loaded sklearn California Housing dataset")



X = data.drop(columns=[target_col])
y = data[target_col]


for col in X.columns:
    if X[col].dtype == "object":
        X[col] = X[col].fillna(X[col].mode()[0])
    else:
        X[col] = X[col].fillna(X[col].mean())


if "ocean_proximity" in X.columns:
    X["ocean_proximity"] = X["ocean_proximity"].astype("category").cat.codes


correlation_matrix = pd.concat([X, y], axis=1).corr(numeric_only=True)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)




model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)




MAE = mean_absolute_error(y_test, y_pred)
RMSE = np.sqrt(mean_squared_error(y_test, y_pred))
R2 = r2_score(y_test, y_pred)


mean_price = y_test.mean()
MAE_percent = (MAE / mean_price) * 100

print("\n===== MODEL METRICS =====")
print(f"MAE  = {MAE:.2f} $")
print(f"RMSE = {RMSE:.2f} $")
print(f"R²   = {R2:.4f}")
print(f"MAE % = {MAE_percent:.2f} %")


coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Beta": model.coef_
}).sort_values(by="Beta", ascending=False)

intercept_df = pd.DataFrame({
    "Feature": ["Intercept (β0)"],
    "Beta": [model.intercept_]
})

coef_df = pd.concat([intercept_df, coef_df], ignore_index=True)

print("\n===== REGRESSION COEFFICIENTS =====")
print(coef_df)


coef_df.to_csv("coefficients.csv", index=False)
correlation_matrix.to_csv("correlation_matrix.csv")

metrics = {
    "MAE": MAE,
    "RMSE": RMSE,
    "R2": R2,
    "MAE_percent": MAE_percent
}

pd.DataFrame([metrics]).to_csv("metrics.csv", index=False)

print("\nFiles saved:")
print("- coefficients.csv")
print("- correlation_matrix.csv")
print("- metrics.csv")
