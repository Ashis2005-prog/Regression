# ============================================================
# SIMPLE LINEAR REGRESSION: Salary vs Years of Experience
# ============================================================


# ------------------------------------------------------------
# 1. Import libraries
# ------------------------------------------------------------
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.stats import variation
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# ------------------------------------------------------------
# 2. Load the dataset
# ------------------------------------------------------------
dataset = pd.read_csv(r"C:\Users\ASUS\Downloads\datasets\Salary_Data_30_Rows.csv")
print("Dataset Shape:", dataset.shape)  # (rows, columns)


# ------------------------------------------------------------
# 3. Select features
# ------------------------------------------------------------
x = dataset.iloc[:, :-1]  # Independent variable: years of experience
y = dataset.iloc[:, -1]   # Dependent variable: salary


# ------------------------------------------------------------
# 4. Split into training set (80%) and testing set (20%)
# ------------------------------------------------------------
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.20, random_state=0
)

# Convert the features to 2D NumPy arrays
x_train = x_train.values.reshape(-1, 1)
x_test = x_test.values.reshape(-1, 1)


# ------------------------------------------------------------
# 5. Training: fit the model on the training set
# ------------------------------------------------------------
regressor = LinearRegression()
regressor.fit(x_train, y_train)


# ------------------------------------------------------------
# 6. Testing: predict for the training and testing sets
# ------------------------------------------------------------
y_train_pred = regressor.predict(x_train)
y_test_pred = regressor.predict(x_test)

comparison = pd.DataFrame({"Actual": y_test, "Predicted": y_test_pred})
print("\nActual vs Predicted (Testing set):")
print(comparison)


# ------------------------------------------------------------
# 7. Visualise the training set
# ------------------------------------------------------------
plt.scatter(x_train, y_train, color="red")
plt.plot(x_train, y_train_pred, color="blue")
plt.title("Salary vs Experience (Training set)")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.show()


# ------------------------------------------------------------
# 8. Visualise the testing set
# ------------------------------------------------------------
plt.scatter(x_test, y_test, color="red")
plt.plot(x_train, y_train_pred, color="blue")  # Same regression line
plt.title("Salary vs Experience (Testing set)")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.show()


# ------------------------------------------------------------
# 9. Model equation: salary = slope * experience + intercept
# ------------------------------------------------------------
m_slope = regressor.coef_[0]
c_intercept = regressor.intercept_
print("\nModel:", regressor)
print("Slope (m):", m_slope)
print("Intercept (c):", c_intercept)


# ------------------------------------------------------------
# 10. Predict salary for 12 and 20 years of experience
# ------------------------------------------------------------
y_12, y_20 = regressor.predict([[12], [20]])
print(f"\nPredicted salary for 12 years: {y_12:.2f}")
print(f"Predicted salary for 20 years: {y_20:.2f}")


# ------------------------------------------------------------
# 11. Model performance: training and testing
# ------------------------------------------------------------
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

train_rmse = np.sqrt(train_mse)
test_rmse = np.sqrt(test_mse)

train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

print(f"\nTraining R2 Score: {train_r2:.2f}")
print(f"Testing R2 Score:  {test_r2:.2f}")
print(f"Training MSE:      {train_mse:.2f}")
print(f"Testing MSE:       {test_mse:.2f}")
print(f"Training RMSE:     {train_rmse:.2f}")
print(f"Testing RMSE:      {test_rmse:.2f}")
print(f"Training MAE:      {train_mae:.2f}")
print(f"Testing MAE:       {test_mae:.2f}")


# ------------------------------------------------------------
# 12. SSR, SSE, SST and R2 (training set, calculated manually)
# ------------------------------------------------------------
y_mean = y_train.mean()
ssr = np.sum((y_train_pred - y_mean) ** 2)    # Explained by the model
sse = np.sum((y_train - y_train_pred) ** 2)   # Error left over
sst = np.sum((y_train - y_mean) ** 2)         # Total variation
r_square = 1 - sse / sst

print(f"\nSSR: {ssr:.2f}")
print(f"SSE: {sse:.2f}")
print(f"SST: {sst:.2f}")
print(f"R2 (manual): {r_square:.2f}")


# ------------------------------------------------------------
# 13. Statistics for machine learning
# ------------------------------------------------------------
print("\nMean:\n", dataset.mean())
print("\nMedian:\n", dataset.median())
print("\nSalary mode:\n", dataset["Salary"].mode())
print("\nSummary:\n", dataset.describe())
print("\nVariance:\n", dataset.var())
print("\nStandard deviation:\n", dataset.std())

# Coefficient of variation
print("\nCoefficient of variation (all):", variation(dataset.values))
print("Coefficient of variation (Salary):", variation(dataset["Salary"].to_numpy()))

# Correlation
print("\nCorrelation:\n", dataset.corr())

# Skewness and standard error
print("\nSkewness:\n", dataset.skew())
print("\nStandard error:\n", dataset.sem())

# Z-score
print("\nZ-scores:\n", dataset.apply(stats.zscore))

# Degrees of freedom (rows - columns)
degree_of_freedom = dataset.shape[0] - dataset.shape[1]
print("\nDegrees of freedom:", degree_of_freedom)


# ------------------------------------------------------------
# 14. Save the trained model
# ------------------------------------------------------------
filename = "linear_regression_model.pkl"
with open(filename, "wb") as file:
    pickle.dump(regressor, file)
print(f"\nModel saved as {filename}")

import os
print(os.getcwd())  # Current working directory
