import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split


# Load the data, remove the index column, and discard invalid dimensions.
diamonds = pd.read_csv("diamonds.csv").drop(columns=["Unnamed: 0"])
valid_dimensions = (diamonds[["x", "y", "z"]] > 0).all(axis=1) & (
    diamonds[["x", "y", "z"]] <= 30
).all(axis=1)
diamonds = diamonds.loc[valid_dimensions].copy()

# One-hot encode the categorical predictors and separate features from price.
features = pd.get_dummies(
    diamonds[["carat", "cut", "color", "clarity"]],
    columns=["cut", "color", "clarity"],
    dtype=int,
)
feature_columns = features.columns.tolist()
target = diamonds["price"]

# Split the data into the requested training and test sets.
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)

# Compare each regressor using its R2 score on the test set.
models = {
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(random_state=42),
    "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
}
test_scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    test_scores[name] = r2_score(y_test, model.predict(X_test))
    print(f"{name} test R2: {test_scores[name]:.4f}")

# Tune the better tree-based model with a small, model-specific parameter grid.
best_name = max(
    ("RandomForestRegressor", "GradientBoostingRegressor"),
    key=test_scores.get,
)
parameter_grids = {
    "RandomForestRegressor": {
        "n_estimators": [50, 100],
        "max_depth": [10, 15],
        "min_samples_leaf": [5, 10],
    },
    "GradientBoostingRegressor": {
        "n_estimators": [100, 200],
        "max_depth": [2, 3],
    },
}
search = GridSearchCV(
    models[best_name],
    parameter_grids[best_name],
    cv=3,
    scoring="r2",
    n_jobs=-1,
)
search.fit(X_train, y_train)

# Evaluate the tuned estimator and persist it with its input feature columns.
final_model = search.best_estimator_
predictions = final_model.predict(X_test)
print(f"\nBest model: {best_name}")
print(f"Best parameters: {search.best_params_}")
print(f"Final test R2: {r2_score(y_test, predictions):.4f}")
print(f"Final test MAE: {mean_absolute_error(y_test, predictions):.2f}")

joblib.dump(
    {"model": final_model, "feature_columns": feature_columns},
    "model.joblib",
    compress=3,
)
