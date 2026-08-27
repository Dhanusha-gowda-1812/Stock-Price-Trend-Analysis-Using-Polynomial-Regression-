# Stock Price Trend Analysis with selectable dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# 1. Ask user which dataset to run
print("Available datasets: stock_data1.csv, stock_data2.csv, stock_data3.csv")
file_name = input("Enter CSV file name (with .csv): ")

# 2. Load the chosen CSV
try:
    data = pd.read_csv(file_name)
except FileNotFoundError:
    print(f"Error: {file_name} not found in project folder!")
    exit()

# 3. Prepare data
data['Date'] = pd.to_datetime(data['Date'])
data = data.reset_index(drop=True)
data['Days'] = np.arange(len(data))

X = data[['Days']]  # Feature
y = data['Close']   # Target

# 4. Polynomial Regression
degree = 4
poly = PolynomialFeatures(degree)
X_poly = poly.fit_transform(X)

# 5. Train the model
model = LinearRegression()
model.fit(X_poly, y)
y_pred = model.predict(X_poly)

# 6. Plot actual vs predicted
plt.figure(figsize=(10,5))
plt.scatter(X, y, color='blue', label='Actual Price')
plt.plot(X, y_pred, color='red', label='Polynomial Fit')
plt.title(f'Stock Price Trend Analysis - {file_name}')
plt.xlabel('Days')
plt.ylabel('Stock Price')
plt.legend()
plt.show()

# 7. Predict future prices (next 30 days)
future_days = np.arange(len(data), len(data) + 30).reshape(-1, 1)
future_days_poly = poly.transform(future_days)
future_pred = model.predict(future_days_poly)

# 8. Plot future prediction
plt.figure(figsize=(10,5))
plt.plot(X, y, label='Actual')
plt.plot(X, y_pred, label='Polynomial Fit')
plt.plot(future_days, future_pred, linestyle='dashed', label='Future Prediction')
plt.title(f'Future Stock Price Prediction - {file_name}')
plt.xlabel('Days')
plt.ylabel('Stock Price')
plt.legend()
plt.show()

print("Analysis completed successfully!")