"""
California Housing Price Prediction — starter project.

What this does
--------------
Predicts the median house value for districts in California
using the classic California Housing dataset from scikit-learn.

Models compared
----------------
1. Linear Regression (baseline)
2. Random Forest Regressor

Both models are evaluated on the same held-out test set
with RMSE and R^2.

How to run
----------
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python main.py

The dataset is downloaded automatically by scikit-learn
the first time the script runs (internet access required).
No data files are committed to the repo.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_data() -> pd.DataFrame:
    """Load the California Housing dataset as a DataFrame."""
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    # Target column is called "MedHouseVal" (median house value,
    # in units of $100,000).
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a few simple, interpretable ratio features.

    These are standard for this dataset and use only columns
    that are already in the data:
      - rooms per household
      - bedrooms per room
      - population per household
    """
    df = df.copy()
    df["rooms_per_household"] = df["AveRooms"] / df["AveOccup"]
    df["bedrooms_per_room"] = df["AveBedrms"] / df["AveRooms"]
    df["population_per_household"] = df["Population"] / df["AveOccup"]
    return df


def evaluate(name: str, y_true, y_pred) -> dict:
    """Print and return RMSE and R^2 for one model."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    print(f"{name}: RMSE = {rmse:.4f}, R2 = {r2:.4f}")
    return {"model": name, "rmse": rmse, "r2": r2}


def main() -> None:
    # 1. Load data ------------------------------------------------------
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing values per column:\n{df.isna().sum()}")

    # 2. Feature engineering --------------------------------------------
    df = add_features(df)

    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]

    # 3. Train / test split (80% train, 20% test, fixed seed) -----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    results = []

    # 4. Model 1: Linear Regression --------------------------------------
    # Linear Regression is sensitive to feature scale, so the pipeline
    # imputes missing values (median) and standardises the features.
    linear_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )
    linear_pipeline.fit(X_train, y_train)
    results.append(
        evaluate("Linear Regression", y_test, linear_pipeline.predict(X_test))
    )

    # 5. Model 2: Random Forest -----------------------------------------
    # Tree models do not need feature scaling, but the imputer is kept
    # so the pipeline still handles any missing values.
    forest_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=100, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    forest_pipeline.fit(X_train, y_train)
    results.append(
        evaluate("Random Forest", y_test, forest_pipeline.predict(X_test))
    )

    # 6. Save the results -------------------------------------------------
    results_df = pd.DataFrame(results)
    results_df.to_csv("results.csv", index=False)
    print("\nResults saved to results.csv")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
