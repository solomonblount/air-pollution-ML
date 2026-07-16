import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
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

def evaluate(name, model):
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # masks y_test if it contains zeros (to protect MAPE)
    mask = (y_test != 0)
    mape = mean_absolute_percentage_error(y_test[mask], y_pred[mask])

    print(f"{name} RMSE: {rmse:.4f}")
    print(f"{name} MAPE: {mape:.2%}\n")

# 1) FOUR optimized model configurations

# Random Forest optimized via GridSearch
rf_grid_best = {
    "max_depth": 12,
    "max_features": 0.7,
    "min_samples_leaf": 1,
    "min_samples_split": 5,
    "n_estimators": 100
}

# Random Forest optimized via RandomizedSearch
rf_rand_best = {
    "n_estimators": 200,
    "min_samples_split": 3,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "max_depth": 27
}

# Bagging optimized via GridSearch (FILL THESE IN from the results)
# Example placeholders:
bag_grid_best = {
    "n_estimators": 300,
    "bootstrap": True,
    "max_samples": 0.8,
    "max_features": 1.0,
    "estimator__max_depth": 12,
    "estimator__min_samples_split": 5,
    "estimator__min_samples_leaf": 1
}

# Bagging optimized via RandomizedSearch (FILL THESE IN from your results)
bag_rand_best = {
    "n_estimators": 400,
    "bootstrap": True,
    "max_samples": 0.9,
    "max_features": 0.9,
    "estimator__max_depth": 24,
    "estimator__min_samples_split": 3,
    "estimator__min_samples_leaf": 1
}

# 2) Apply TWO regularization methods to EACH optimized model:
#    - max_depth (limit tree depth)
#    - min_samples_leaf (increase minimum leaf size)

# These can be set based on how aggressive you want regularization to be:
REG_MAX_DEPTH = 10          # tighter than 12/27 etc.
REG_MIN_SAMPLES_LEAF = 3    # > 1 to reduce overfitting

# A) Random Forest (GridSearch optimized) + Regularization
rf_grid_model = RandomForestRegressor(random_state=42, n_jobs=-1, **rf_grid_best)
rf_grid_model.fit(X_train, y_train)
evaluate("RF Grid (Optimized)", rf_grid_model)

rf_grid_reg_params = rf_grid_best.copy()
rf_grid_reg_params["max_depth"] = min(rf_grid_reg_params.get("max_depth") or REG_MAX_DEPTH, REG_MAX_DEPTH)
rf_grid_reg_params["min_samples_leaf"] = max(rf_grid_reg_params.get("min_samples_leaf", 1), REG_MIN_SAMPLES_LEAF)

rf_grid_reg_model = RandomForestRegressor(random_state=42, n_jobs=-1, **rf_grid_reg_params)
rf_grid_reg_model.fit(X_train, y_train)
evaluate("RF Grid (Optimized + Regularized)", rf_grid_reg_model)

# B) Random Forest (Randomized optimized) + Regularization
rf_rand_model = RandomForestRegressor(random_state=42, n_jobs=-1, **rf_rand_best)
rf_rand_model.fit(X_train, y_train)
evaluate("RF Random (Optimized)", rf_rand_model)

rf_rand_reg_params = rf_rand_best.copy()
rf_rand_reg_params["max_depth"] = min(rf_rand_reg_params.get("max_depth") or REG_MAX_DEPTH, REG_MAX_DEPTH)
rf_rand_reg_params["min_samples_leaf"] = max(rf_rand_reg_params.get("min_samples_leaf", 1), REG_MIN_SAMPLES_LEAF)

rf_rand_reg_model = RandomForestRegressor(random_state=42, n_jobs=-1, **rf_rand_reg_params)
rf_rand_reg_model.fit(X_train, y_train)
evaluate("RF Random (Optimized + Regularized)", rf_rand_reg_model)

# C) Bagging (GridSearch optimized) + Regularization
#     NOTE: base estimator params use estimator
base_tree_grid = DecisionTreeRegressor(
    random_state=42,
    max_depth=bag_grid_best.get("estimator__max_depth"),
    min_samples_split=bag_grid_best.get("estimator__min_samples_split"),
    min_samples_leaf=bag_grid_best.get("estimator__min_samples_leaf")
)

bag_grid_model = BaggingRegressor(
    estimator=base_tree_grid,
    random_state=42,
    n_jobs=-1,
    n_estimators=bag_grid_best.get("n_estimators"),
    bootstrap=bag_grid_best.get("bootstrap"),
    max_samples=bag_grid_best.get("max_samples"),
    max_features=bag_grid_best.get("max_features"),
)
bag_grid_model.fit(X_train, y_train)
evaluate("Bagging Grid (Optimized)", bag_grid_model)

# Regularize base tree
base_tree_grid_reg = DecisionTreeRegressor(
    random_state=42,
    max_depth=min(bag_grid_best.get("estimator__max_depth") or REG_MAX_DEPTH, REG_MAX_DEPTH),
    min_samples_split=bag_grid_best.get("estimator__min_samples_split"),
    min_samples_leaf=max(bag_grid_best.get("estimator__min_samples_leaf", 1), REG_MIN_SAMPLES_LEAF)
)

bag_grid_reg_model = BaggingRegressor(
    estimator=base_tree_grid_reg,
    random_state=42,
    n_jobs=-1,
    n_estimators=bag_grid_best.get("n_estimators"),
    bootstrap=bag_grid_best.get("bootstrap"),
    max_samples=bag_grid_best.get("max_samples"),
    max_features=bag_grid_best.get("max_features"),
)
bag_grid_reg_model.fit(X_train, y_train)
evaluate("Bagging Grid (Optimized + Regularized)", bag_grid_reg_model)

# D) Bagging (Randomized optimized) + Regularization
base_tree_rand = DecisionTreeRegressor(
    random_state=42,
    max_depth=bag_rand_best.get("estimator__max_depth"),
    min_samples_split=bag_rand_best.get("estimator__min_samples_split"),
    min_samples_leaf=bag_rand_best.get("estimator__min_samples_leaf")
)

bag_rand_model = BaggingRegressor(
    estimator=base_tree_rand,
    random_state=42,
    n_jobs=-1,
    n_estimators=bag_rand_best.get("n_estimators"),
    bootstrap=bag_rand_best.get("bootstrap"),
    max_samples=bag_rand_best.get("max_samples"),
    max_features=bag_rand_best.get("max_features"),
)
bag_rand_model.fit(X_train, y_train)
evaluate("Bagging Random (Optimized)", bag_rand_model)

# Regularize base tree
base_tree_rand_reg = DecisionTreeRegressor(
    random_state=42,
    max_depth=min(bag_rand_best.get("estimator__max_depth") or REG_MAX_DEPTH, REG_MAX_DEPTH),
    min_samples_split=bag_rand_best.get("estimator__min_samples_split"),
    min_samples_leaf=max(bag_rand_best.get("estimator__min_samples_leaf", 1), REG_MIN_SAMPLES_LEAF)
)

bag_rand_reg_model = BaggingRegressor(
    estimator=base_tree_rand_reg,
    random_state=42,
    n_jobs=-1,
    n_estimators=bag_rand_best.get("n_estimators"),
    bootstrap=bag_rand_best.get("bootstrap"),
    max_samples=bag_rand_best.get("max_samples"),
    max_features=bag_rand_best.get("max_features"),
)
bag_rand_reg_model.fit(X_train, y_train)
evaluate("Bagging Random (Optimized + Regularized)", bag_rand_reg_model)
