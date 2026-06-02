import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Load dataset
data = pd.read_csv("Housing.csv")

# Dataset information
print("Dataset Shape:", data.shape)
print("\nFirst 5 Rows:")
print(data.head())

# Features and target
X = data[['area', 'bedrooms', 'bathrooms']]
y = data['price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# User input for prediction
area = float(input("\nEnter area: "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))

# New house data
new_house = pd.DataFrame({
    'area': [area],
    'bedrooms': [bedrooms],
    'bathrooms': [bathrooms]
})

# Predict price
predicted_price = model.predict(new_house)

print("\nPredicted House Price: ₹", round(predicted_price[0]))
print("Approximately:", round(predicted_price[0] / 100000, 2), "Lakhs")

# Predictions on test data
y_pred = model.predict(X_test)

# Model evaluation
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\nModel Performance")
print("R² Score:", round(r2, 4))
print("Mean Absolute Error:", round(mae, 2))

plt.figure(figsize=(12,5))

# First graph
plt.subplot(1,2,1)
plt.plot(y_test.values[:20], marker='o', label='Actual')
plt.plot(y_pred[:20], marker='s', label='Predicted')
plt.xlabel("House Number")
plt.ylabel("Price")
plt.title("House Price Prediction")
plt.legend()

# Second graph
plt.subplot(1,2,2)
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted")

plt.tight_layout()
plt.show()