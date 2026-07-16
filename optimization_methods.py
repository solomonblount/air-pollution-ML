import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.tree import DecisionTreeRegressor

# Load & prep data
data = pd.read_csv("CSVs/dataset.csv")
data.columns = data.columns.str.strip()

target = "healthRiskScore"

features = [
    c for c in data.select_dtypes(include=[np.number]).columns
    if c not in ["datetimeEpoch", target]
]

X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def evaluate_on_test(model, name):
    """Evaluate fitted model on the held-out test set with RMSE + MAPE."""
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # masking out y_test when it contains zeros
    mask = (y_test != 0)
    mape = mean_absolute_percentage_error(y_test[mask], y_pred[mask])

    print(f"{name} TEST RMSE: {rmse:.4f}")
    print(f"{name} TEST MAPE: {mape:.2%}\n")


# MODEL 1: Random Forest
rf = RandomForestRegressor(random_state=42, n_jobs=-1)

# Grid Search for Random Forest
rf_grid = {
    "n_estimators": [100, 300, 600],
    "max_depth": [None, 6, 12, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt", 0.7, 1.0]
}

rf_grid_search = GridSearchCV(
    estimator=rf,
    param_grid=rf_grid,
    scoring="neg_root_mean_squared_error",  # optimize for RMSE
    cv=5,
    n_jobs=-1,
    verbose=1
)

rf_grid_search.fit(X_train, y_train)
print("Random Forest (GridSearch) best params:", rf_grid_search.best_params_)
print("Random Forest (GridSearch) best CV RMSE:",
      -rf_grid_search.best_score_, "\n")
evaluate_on_test(rf_grid_search.best_estimator_, "Random Forest (GridSearch)")

# Randomized Search for Random Forest
rf_param_dist = {
    "n_estimators": np.arange(100, 1001, 50),
    "max_depth": [None] + list(np.arange(3, 31, 3)),
    "min_samples_split": np.arange(2, 21),
    "min_samples_leaf": np.arange(1, 11),
    "max_features": ["sqrt", 0.5, 0.7, 1.0]
}

rf_random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=rf_param_dist,
    n_iter=40,
    scoring="neg_root_mean_squared_error",
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

rf_random_search.fit(X_train, y_train)
print("Random Forest (RandomizedSearch) best params:", rf_random_search.best_params_)
print("Random Forest (RandomizedSearch) best CV RMSE:",
      -rf_random_search.best_score_, "\n")
evaluate_on_test(rf_random_search.best_estimator_, "Random Forest (RandomizedSearch)")


# MODEL 2: Bagging Regressor (base estimator = Decision Tree)
base_tree = DecisionTreeRegressor(random_state=42)

bag = BaggingRegressor(
    estimator=base_tree,
    random_state=42,
    n_jobs=-1
)

# Grid Search for Bagging
# Note: params for the base estimator are prefixed with "estimator__"
bag_grid = {
    "n_estimators": [100, 300, 600],
    "bootstrap": [True],
    "max_samples": [0.6, 0.8, 1.0],
    "max_features": [0.6, 0.8, 1.0],
    "estimator__max_depth": [None, 6, 12, 20],
    "estimator__min_samples_split": [2, 5, 10],
    "estimator__min_samples_leaf": [1, 2, 5],
}

bag_grid_search = GridSearchCV(
    estimator=bag,
    param_grid=bag_grid,
    scoring="neg_root_mean_squared_error",
    cv=5,
    n_jobs=-1,
    verbose=1
)

bag_grid_search.fit(X_train, y_train)
print("Bagging (GridSearch) best params:", bag_grid_search.best_params_)
print("Bagging (GridSearch) best CV RMSE:",
      -bag_grid_search.best_score_, "\n")
evaluate_on_test(bag_grid_search.best_estimator_, "Bagging (GridSearch)")

# Randomized Search for Bagging
bag_param_dist = {
    "n_estimators": np.arange(100, 1001, 50),
    "bootstrap": [True],
    "max_samples": np.linspace(0.5, 1.0, 6),
    "max_features": np.linspace(0.5, 1.0, 6),
    "estimator__max_depth": [None] + list(np.arange(3, 31, 3)),
    "estimator__min_samples_split": np.arange(2, 21),
    "estimator__min_samples_leaf": np.arange(1, 11),
}

bag_random_search = RandomizedSearchCV(
    estimator=bag,
    param_distributions=bag_param_dist,
    n_iter=40,
    scoring="neg_root_mean_squared_error",
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

bag_random_search.fit(X_train, y_train)
print("Bagging (RandomizedSearch) best params:", bag_random_search.best_params_)
print("Bagging (RandomizedSearch) best CV RMSE:",
      -bag_random_search.best_score_, "\n")
evaluate_on_test(bag_random_search.best_estimator_, "Bagging (RandomizedSearch)")
