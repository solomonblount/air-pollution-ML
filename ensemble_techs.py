import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.tree import DecisionTreeRegressor

# Load & prep data

data = pd.read_csv("CSVs/dataset.csv")
data.columns = data.columns.str.strip()

target = "healthRiskScore"
# numeric features only for consistency
features = [
    c for c in data.select_dtypes(include=[np.number]).columns
    if c not in ["datetimeEpoch", target]
]

X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # MAPE can be unstable if y_true has zeros, so I mask them out
    mask = (y_true != 0)
    mape = mean_absolute_percentage_error(y_true[mask], y_pred[mask])
    print(f"{name} RMSE: {rmse:.4f}")
    print(f"{name} MAPE: {mape:.2%}\n")

# Ensemble 1: Random Forest Regression
# (many trees + averaging -> reduces overfitting / variance)
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,          # let trees grow; RF averages to control variance
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
evaluate("Random Forest", y_test, rf_pred)

# Ensemble 2: Bagging Regression
# (bootstrap samples + many base trees -> stabilizes predictions)
base_tree = DecisionTreeRegressor(
    max_depth=6,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

bag = BaggingRegressor(
    estimator=base_tree,
    n_estimators=300,
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)
bag.fit(X_train, y_train)
bag_pred = bag.predict(X_test)
evaluate("Bagging", y_test, bag_pred)
