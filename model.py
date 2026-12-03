
"""
model.py - RePrice: Used Smartphone Price Estimator

Machine Learning implementation from scratch:
1. Dataset loading and cleaning
2. Train/test split
3. Preprocessing and encoding
4. Linear Regression - Normal Equation
5. Linear Regression - Gradient Descent
6. Evaluation metrics
7. Single phone price prediction

Dataset: Indian used smartphone dataset (3000 records)
Target: estimated_resale_price_inr
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# 1. CONSTANTS
# ----------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "indian_used_phones.csv"

TARGET = "estimated_resale_price_inr"

CATEGORICAL = [
    "brand",
    "model",
    "city",
    "seller_type",
    "processor",
    "condition",
    "scratches",
    "network",
    "repair_history",
]

BINARY = [
    "screen_crack",
    "box",
    "charger",
    "invoice",
    "warranty",
]

NUMERIC = [
    "launch_price_inr",
    "launch_year",
    "age_years",
    "ram_gb",
    "storage_gb",
    "display_hz",
    "battery_health_pct",
    "camera_mp",
]

ALL_COLUMNS = CATEGORICAL + BINARY + NUMERIC + [TARGET]

VALID_RANGES = {
    "launch_price_inr": (1, 500000),
    "launch_year": (2000, 2035),
    "age_years": (0, 30),
    "ram_gb": (1, 64),
    "storage_gb": (8, 4096),
    "display_hz": (30, 240),
    "battery_health_pct": (1, 100),
    "camera_mp": (1, 300),
}

POSITIVE_ONLY = {
    "launch_price_inr",
    "ram_gb",
    "storage_gb",
    "display_hz",
    "battery_health_pct",
    "camera_mp",
}

BINARY_MAP = {
    "yes": 1.0,
    "no": 0.0,
    "true": 1.0,
    "false": 0.0,
    "1": 1.0,
    "0": 0.0,
}

DEFAULT_LEARNING_RATE = 0.01
DEFAULT_ITERATIONS = 10000


# ----------------------------------------------------------------------------
# 2. LOADING AND CLEANING DATA
# ----------------------------------------------------------------------------

def load_data(path=DATA_PATH):
    """Load the CSV dataset and verify required columns."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. "
            "Place indian_used_phones.csv inside the data folder."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError("The dataset file is empty.")
    except pd.errors.ParserError as error:
        raise ValueError(f"Could not read dataset: {error}")

    missing = [col for col in ALL_COLUMNS if col not in df.columns]

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    if df.empty:
        raise ValueError("The dataset has no rows.")

    return df


def _clean_text(series, lower=False):
    """Remove extra spaces and convert empty strings into missing values."""

    values = series.astype("string").str.strip()
    values = values.replace("", pd.NA)

    if lower:
        values = values.str.lower()

    return values.astype(object).where(values.notna(), np.nan)


def clean_data(df):
    """Clean the dataset without filling feature values using test data."""

    report = {"rows_raw": int(len(df))}

    data = df[ALL_COLUMNS].copy()
    invalid_counts = {}

    # Clean categorical columns
    for col in CATEGORICAL:
        data[col] = _clean_text(data[col])

    # Convert Yes/No columns into 1 and 0
    for col in BINARY:
        text = _clean_text(data[col], lower=True)
        mapped = text.map(BINARY_MAP)

        invalid_counts[col] = int(
            (text.notna() & mapped.isna()).sum()
        )

        data[col] = mapped.astype(float)

    # Convert numeric columns and target
    for col in NUMERIC + [TARGET]:
        original = data[col]
        numbers = pd.to_numeric(original, errors="coerce")
        numbers = numbers.replace([np.inf, -np.inf], np.nan)

        invalid_counts[col] = int(
            (original.notna() & numbers.isna()).sum()
        )

        data[col] = numbers.astype(float)

    # Remove duplicate rows
    before = len(data)
    data = data.drop_duplicates()

    report["duplicates_removed"] = int(before - len(data))

    # Mark impossible numeric values as missing
    for col, (low, high) in VALID_RANGES.items():
        values = data[col]

        valid = (values >= low) & (values <= high)

        if col in POSITIVE_ONLY:
            valid = valid & (values > 0)

        invalid = values.notna() & ~valid

        invalid_counts[col] += int(invalid.sum())
        data.loc[invalid, col] = np.nan

    # Rows without target cannot be used for training
    before = len(data)
    data = data.dropna(subset=[TARGET])

    report["rows_dropped_missing_target"] = int(
        before - len(data)
    )

    if data.empty:
        raise ValueError("No usable rows remain after cleaning.")

    data = data.reset_index(drop=True)

    report["invalid_values_set_to_missing"] = {
        key: value
        for key, value in invalid_counts.items()
        if value > 0
    }

    report["missing_after_cleaning"] = {
        col: int(count)
        for col, count in data.isna().sum().items()
        if count > 0
    }

    report["rows_clean"] = int(len(data))

    return data, report


# ----------------------------------------------------------------------------
# 3. TRAIN TEST SPLIT
# ----------------------------------------------------------------------------

def train_test_split_df(df, test_size=0.2, seed=42):
    """Split data into training and testing sets."""

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if len(df) < 10:
        raise ValueError("At least 10 rows are required.")

    rng = np.random.default_rng(seed)

    indices = rng.permutation(len(df))

    n_test = max(1, int(round(len(df) * test_size)))

    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    train_df = df.iloc[train_indices].reset_index(drop=True)
    test_df = df.iloc[test_indices].reset_index(drop=True)

    return train_df, test_df


# ----------------------------------------------------------------------------
# 4. PREPROCESSING
# ----------------------------------------------------------------------------

class Preprocessor:
    """Handle missing values, encoding and feature scaling."""

    def __init__(self):
        self.numeric_cols = list(NUMERIC)
        self.is_fitted = False

    def _check_columns(self, df):
        needed = self.numeric_cols + BINARY + CATEGORICAL

        missing = [col for col in needed if col not in df.columns]

        if missing:
            raise ValueError(
                f"Missing columns for preprocessing: {missing}"
            )

    def fit(self, df):
        """Learn preprocessing values using training data only."""

        self._check_columns(df)

        if df.empty:
            raise ValueError("Cannot fit on an empty dataset.")

        # Numeric medians
        self.medians = {}

        for col in self.numeric_cols:
            median = pd.to_numeric(
                df[col], errors="coerce"
            ).median()

            if pd.isna(median):
                raise ValueError(
                    f"Column '{col}' has no valid numeric values."
                )

            self.medians[col] = float(median)

        # Binary column modes
        self.binary_fill = {}

        for col in BINARY:
            values = pd.to_numeric(
                df[col], errors="coerce"
            ).mode(dropna=True)

            self.binary_fill[col] = (
                float(values.iloc[0]) if len(values) else 0.0
            )

        # Categories
        self.categories = {}

        for col in CATEGORICAL:
            values = df[col].fillna("Unknown").astype(str)
            self.categories[col] = sorted(values.unique())

            if not self.categories[col]:
                self.categories[col] = ["Unknown"]

        # Fill numeric missing values
        filled = self._filled_numeric(df)

        # Standardization values
        self.means = {
            col: float(filled[col].mean())
            for col in self.numeric_cols
        }

        self.stds = {}

        for col in self.numeric_cols:
            std = float(filled[col].std(ddof=0))
            self.stds[col] = std if std > 0 else 1.0

        # Final feature names
        self.feature_names = list(self.numeric_cols) + list(BINARY)

        for col in CATEGORICAL:
            for category in self.categories[col][1:]:
                self.feature_names.append(
                    f"{col}={category}"
                )

        self.is_fitted = True

        return self

    def _filled_numeric(self, df):
        """Fill numeric missing values using learned medians."""

        result = pd.DataFrame(index=df.index)

        for col in self.numeric_cols:
            values = pd.to_numeric(df[col], errors="coerce")
            result[col] = values.fillna(self.medians[col]).astype(float)

        return result

    def transform(self, df):
        """Convert data into a numerical feature matrix."""

        if not self.is_fitted:
            raise ValueError("Fit the preprocessor before transforming.")

        self._check_columns(df)

        columns = []

        # Numeric scaling
        filled = self._filled_numeric(df)

        for col in self.numeric_cols:
            scaled = (
                filled[col] - self.means[col]
            ) / self.stds[col]

            columns.append(scaled.to_numpy(dtype=float))

        # Binary features
        for col in BINARY:
            values = pd.to_numeric(
                df[col], errors="coerce"
            ).fillna(self.binary_fill[col])

            columns.append(values.to_numpy(dtype=float))

        # One-hot categorical encoding
        for col in CATEGORICAL:
            values = df[col].fillna("Unknown").astype(str)

            for category in self.categories[col][1:]:
                encoded = (values == category).to_numpy(dtype=float)
                columns.append(encoded)

        return np.column_stack(columns)


# ----------------------------------------------------------------------------
# 5. LINEAR REGRESSION FROM SCRATCH
# ----------------------------------------------------------------------------

def add_bias(X):
    """Add intercept column to feature matrix."""

    return np.hstack([
        np.ones((X.shape[0], 1)),
        X
    ])


def _check_xy(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of rows.")

    if X.shape[0] == 0:
        raise ValueError("Training data cannot be empty.")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y cannot contain NaN or infinite values.")

    return X, y


def normal_equation_fit(X, y):
    """Train Linear Regression using the Normal Equation."""

    X, y = _check_xy(X, y)

    Xb = add_bias(X)

    theta = np.linalg.pinv(Xb) @ y

    return theta


def gradient_descent_fit(
    X,
    y,
    learning_rate=DEFAULT_LEARNING_RATE,
    iterations=DEFAULT_ITERATIONS
):
    """Train Linear Regression using Gradient Descent."""

    X, y = _check_xy(X, y)

    if learning_rate <= 0:
        raise ValueError("Learning rate must be greater than zero.")

    if int(iterations) < 1:
        raise ValueError("Iterations must be at least 1.")

    iterations = int(iterations)

    Xb = add_bias(X)

    m = Xb.shape[0]

    theta = np.zeros(Xb.shape[1])

    cost_history = []

    for _ in range(iterations):
        error = Xb @ theta - y

        cost = float(error @ error) / (2 * m)

        if not np.isfinite(cost):
            raise ValueError(
                "Gradient Descent diverged. Try a smaller learning rate."
            )

        cost_history.append(cost)

        gradient = (Xb.T @ error) / m

        theta = theta - learning_rate * gradient

    final_error = Xb @ theta - y
    final_cost = float(final_error @ final_error) / (2 * m)

    if not np.isfinite(final_cost):
        raise ValueError("Gradient Descent produced an invalid result.")

    cost_history.append(final_cost)

    return theta, np.array(cost_history)


def predict(X, theta):
    """Generate predictions using learned weights."""

    X = np.asarray(X, dtype=float)

    if X.shape[1] + 1 != len(theta):
        raise ValueError("Feature count does not match model weights.")

    return add_bias(X) @ theta


# ----------------------------------------------------------------------------
# 6. EVALUATION METRICS FROM SCRATCH
# ----------------------------------------------------------------------------

def _check_pair(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    if y_true.shape != y_pred.shape:
        raise ValueError("Actual and predicted values must have same length.")

    if y_true.size == 0:
        raise ValueError("Values cannot be empty.")

    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("Values cannot contain NaN or infinity.")

    return y_true, y_pred


def mae(y_true, y_pred):
    """Mean Absolute Error."""

    y_true, y_pred = _check_pair(y_true, y_pred)

    return float(np.mean(np.abs(y_true - y_pred)))


def mse(y_true, y_pred):
    """Mean Squared Error."""

    y_true, y_pred = _check_pair(y_true, y_pred)

    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true, y_pred):
    """Root Mean Squared Error."""

    return float(np.sqrt(mse(y_true, y_pred)))


def r2_score(y_true, y_pred):
    """R-squared score."""

    y_true, y_pred = _check_pair(y_true, y_pred)

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))

    if ss_tot == 0:
        return float("nan")

    return 1.0 - ss_res / ss_tot


def evaluate(y_true, y_pred):
    """Calculate all evaluation metrics."""

    return {
        "MAE": mae(y_true, y_pred),
        "MSE": mse(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


# ----------------------------------------------------------------------------
# 7. TRAIN BOTH MODELS
# ----------------------------------------------------------------------------

def training_ranges(df):
    """Get minimum and maximum values of numeric input features."""

    ranges = {}

    for col in NUMERIC:
        ranges[col] = (
            float(df[col].min()),
            float(df[col].max())
        )

    return ranges


def train_all(
    df,
    test_size=0.2,
    seed=42,
    learning_rate=DEFAULT_LEARNING_RATE,
    iterations=DEFAULT_ITERATIONS
):
    """Train and compare Normal Equation and Gradient Descent."""

    train_df, test_df = train_test_split_df(
        df,
        test_size=test_size,
        seed=seed
    )

    # Fit preprocessing only on training data
    preprocessor = Preprocessor().fit(train_df)

    X_train = preprocessor.transform(train_df)
    X_test = preprocessor.transform(test_df)

    # Target scaling helps Gradient Descent converge reliably
    y_train_raw = train_df[TARGET].to_numpy(dtype=float)
    y_test_raw = test_df[TARGET].to_numpy(dtype=float)

    target_mean = float(np.mean(y_train_raw))
    target_std = float(np.std(y_train_raw))

    if target_std == 0:
        target_std = 1.0

    y_train = (y_train_raw - target_mean) / target_std

    # Normal Equation
    theta_ne = normal_equation_fit(X_train, y_train)

    # Gradient Descent
    theta_gd, cost_history = gradient_descent_fit(
        X_train,
        y_train,
        learning_rate=learning_rate,
        iterations=iterations
    )

    # Predictions in scaled target units
    pred_train_ne_scaled = predict(X_train, theta_ne)
    pred_train_gd_scaled = predict(X_train, theta_gd)

    pred_test_ne_scaled = predict(X_test, theta_ne)
    pred_test_gd_scaled = predict(X_test, theta_gd)

    # Convert predictions back to INR
    pred_train_ne = pred_train_ne_scaled * target_std + target_mean
    pred_train_gd = pred_train_gd_scaled * target_std + target_mean

    pred_test_ne = pred_test_ne_scaled * target_std + target_mean
    pred_test_gd = pred_test_gd_scaled * target_std + target_mean

    return {
        "preprocessor": preprocessor,
        "theta_ne": theta_ne,
        "theta_gd": theta_gd,
        "cost_history": cost_history,
        "target_mean": target_mean,
        "target_std": target_std,
        "y_train": y_train_raw,
        "y_test": y_test_raw,
        "pred_test_ne": pred_test_ne,
        "pred_test_gd": pred_test_gd,
        "test_metrics_ne": evaluate(y_test_raw, pred_test_ne),
        "test_metrics_gd": evaluate(y_test_raw, pred_test_gd),
        "train_metrics_ne": evaluate(y_train_raw, pred_train_ne),
        "train_metrics_gd": evaluate(y_train_raw, pred_train_gd),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_features": int(X_train.shape[1]),
        "train_ranges": training_ranges(train_df),
        "settings": {
            "test_size": test_size,
            "seed": seed,
            "learning_rate": learning_rate,
            "iterations": int(iterations),
        },
    }


def coefficient_table(trained):
    """Display feature weights of both algorithms."""

    names = ["bias (intercept)"] + trained["preprocessor"].feature_names

    return pd.DataFrame({
        "feature": names,
        "normal_equation": trained["theta_ne"],
        "gradient_descent": trained["theta_gd"],
    })


# ----------------------------------------------------------------------------
# 8. INPUT VALIDATION AND SINGLE PHONE PREDICTION
# ----------------------------------------------------------------------------

def validate_inputs(inputs):
    """Validate user-provided smartphone details."""

    errors = []

    for col in CATEGORICAL:
        value = inputs.get(col)

        if value is None or str(value).strip() == "":
            errors.append(f"'{col}' is required.")

    for col in BINARY:
        value = str(inputs.get(col, "")).strip().lower()

        if value not in BINARY_MAP:
            errors.append(f"'{col}' must be Yes or No.")

    for col in NUMERIC:
        value = inputs.get(col)

        if value is None or isinstance(value, bool):
            errors.append(f"'{col}' must be a number.")
            continue

        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"'{col}' must be a number.")
            continue

        if not np.isfinite(number):
            errors.append(f"'{col}' must be finite.")
            continue

        if col in VALID_RANGES:
            low, high = VALID_RANGES[col]

            too_low = (
                number <= low
                if col in POSITIVE_ONLY
                else number < low
            )

            if too_low or number > high:
                errors.append(
                    f"'{col}' must be between {low} and {high}."
                )

    return errors


def out_of_range_warnings(inputs, ranges):
    """Warn when inputs are outside the training data range."""

    warnings = []

    for col, (low, high) in ranges.items():
        try:
            number = float(inputs[col])
        except (TypeError, ValueError, KeyError):
            continue

        if number < low or number > high:
            warnings.append(
                f"{col} = {number:g} is outside the training range "
                f"({low:g} to {high:g}). The estimate may be less reliable."
            )

    return warnings


def predict_one(trained, inputs):
    """Predict resale price in INR using both trained models."""

    errors = validate_inputs(inputs)

    if errors:
        raise ValueError(" ".join(errors))

    row = {}

    for col in CATEGORICAL:
        row[col] = str(inputs[col]).strip()

    for col in BINARY:
        value = str(inputs[col]).strip().lower()
        row[col] = BINARY_MAP[value]

    for col in NUMERIC:
        row[col] = float(inputs[col])

    X = trained["preprocessor"].transform(
        pd.DataFrame([row])
    )

    # Model predictions are converted back into INR
    prediction_ne = (
        predict(X, trained["theta_ne"])[0]
        * trained["target_std"]
        + trained["target_mean"]
    )

    prediction_gd = (
        predict(X, trained["theta_gd"])[0]
        * trained["target_std"]
        + trained["target_mean"]
    )

    return {
        "normal_equation": float(prediction_ne),
        "gradient_descent": float(prediction_gd),
    }
