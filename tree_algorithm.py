import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

# Load dataset
data = pd.read_csv('CSVs/dataset.csv')

# Display structure
print(data.head())
print(data.info())

# Target variable
target = "healthRiskScore"
y = data[target]

# Select numeric predictor features
features = [
    col for col in data.select_dtypes(include=[np.number]).columns
    if col not in ['datetimeEpoch', target]
]

X = data[features]
y = data[target]

# Train - test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train decision tree regressor
dt_model = DecisionTreeRegressor(
    max_depth=6,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

dt_model.fit(X_train, y_train)

# Generate predictions
y_pred = dt_model.predict(X_test)

# Evaluation Metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = mean_absolute_percentage_error(y_test, y_pred)

print(f"Decision Tree RMSE: {rmse:.2f}")
print(f"Decision Tree MAPE: {mape:.2%}")
