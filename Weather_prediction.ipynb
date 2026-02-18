!pip install pandas numpy scikit-learn matplotlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import math
np.random.seed(42)
data_size = 1000
wind_speed = np.random.uniform(2, 12, data_size)
wind_direction = np.random.uniform(0, 360, data_size)
temperature = np.random.uniform(15, 35, data_size)
humidity = np.random.uniform(30, 80, data_size)
air_pressure = np.random.uniform(990, 1025, data_size)
power_output = 0.5 * wind_speed**3 + np.random.normal(0, 20, data_size)
df = pd.DataFrame({
    "wind_speed": wind_speed,
    "wind_direction": wind_direction,
    "temperature": temperature,
    "humidity": humidity,
    "air_pressure": air_pressure,
    "power_output": power_output
})
df.head()
df["wind_speed_squared"] = df["wind_speed"] ** 2
df["wind_speed_cubed"] = df["wind_speed"] ** 3
X = df.drop(columns=["power_output"])
y = df["power_output"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", math.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))
forecast_data = pd.DataFrame({
    "wind_speed": [6.5, 7.2, 8.0, 5.8, 4.5],
    "wind_direction": [180, 200, 190, 170, 160],
    "temperature": [26, 25, 24, 27, 28],
    "humidity": [58, 60, 63, 55, 52],
    "air_pressure": [1011, 1010, 1009, 1012, 1013]
})
forecast_data["wind_speed_squared"] = forecast_data["wind_speed"] ** 2
forecast_data["wind_speed_cubed"] = forecast_data["wind_speed"] ** 3
forecast_scaled = scaler.transform(forecast_data)
forecast_predictions = model.predict(forecast_scaled)
print("Scenario 1 - Forecasted Power Output:")
print(forecast_predictions)
print("Total Predicted Energy:", sum(forecast_predictions))
plt.figure()
plt.plot(forecast_predictions)
plt.title("Scenario 1 - Energy Forecast")
plt.xlabel("Hour")
plt.ylabel("Predicted Power (kW)")
plt.show()
maintenance_data = pd.DataFrame({
    "wind_speed": [3.8, 6.9, 7.8, 4.2],
    "wind_direction": [150, 180, 200, 170],
    "temperature": [22, 25, 27, 24],
    "humidity": [65, 60, 55, 70],
    "air_pressure": [1012, 1010, 1008, 1011]
})
maintenance_data["wind_speed_squared"] = maintenance_data["wind_speed"] ** 2
maintenance_data["wind_speed_cubed"] = maintenance_data["wind_speed"] ** 3
maintenance_scaled = scaler.transform(maintenance_data)
maintenance_predictions = model.predict(maintenance_scaled)
print("Scenario 2 - Predicted Power by Time Block:")
print(maintenance_predictions)
lowest_period = np.argmin(maintenance_predictions)
print("Recommended Maintenance Block:", lowest_period)
plt.figure()
plt.bar(range(len(maintenance_predictions)), maintenance_predictions)
plt.title("Scenario 2 - Maintenance Planning")
plt.xlabel("Time Block")
plt.ylabel("Predicted Power (kW)")
plt.show()
grid_data = pd.DataFrame({
    "wind_speed": [5.5, 6.8, 7.5, 8.2, 8.5],
    "wind_direction": [180, 190, 200, 210, 220],
    "temperature": [24, 25, 26, 27, 28],
    "humidity": [60, 62, 65, 63, 61],
    "air_pressure": [1011, 1010, 1009, 1008, 1007]
})
grid_data["wind_speed_squared"] = grid_data["wind_speed"] ** 2
grid_data["wind_speed_cubed"] = grid_data["wind_speed"] ** 3
grid_scaled = scaler.transform(grid_data)
grid_predictions = model.predict(grid_scaled)
grid_demand = np.array([900, 950, 1000, 1100, 1150])
other_sources_required = grid_demand - grid_predictions
print("Scenario 3 - Wind Output:")
print(grid_predictions)
print("Other Energy Required:")
print(other_sources_required)
plt.figure()
plt.plot(grid_predictions)
plt.title("Scenario 3 - Wind Output")
plt.xlabel("Hour")
plt.ylabel("Wind Power (kW)")
plt.show()
plt.figure()
plt.plot(other_sources_required)
plt.title("Scenario 3 - Other Energy Required")
plt.xlabel("Hour")
plt.ylabel("Power Needed (kW)")
plt.show()
print("Final Summary")
print("Total Forecast Energy:", sum(forecast_predictions))
print("Best Maintenance Block:", lowest_period)
print("Peak Wind Output:", max(grid_predictions))
