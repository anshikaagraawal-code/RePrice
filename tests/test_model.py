"""
tests/test_model.py - automated tests for model.py

Run from the RePrice folder with:   python -m pytest -v

These tests use small, SYNTHETIC data created inside this file, so they run
quickly and do not depend on your real dataset. The last test checks the real
CSV if it exists (and is skipped if it does not).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make "import model" work no matter where pytest is started from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import model  # noqa: E402


def make_demo_df(n=400, seed=1):
    """Small SYNTHETIC DataFrame with the same columns as the real dataset."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "device_brand": rng.choice(["Samsung", "Apple", "Nokia", "Others"], n),
        "os": rng.choice(["Android", "iOS"], n, p=[0.8, 0.2]),
        "screen_size": rng.uniform(8, 20, n),
        "4g": rng.choice(["yes", "no"], n),
        "5g": rng.choice(["yes", "no"], n, p=[0.1, 0.9]),
        "rear_camera_mp": rng.choice([5.0, 8.0, 13.0, 16.0], n),
        "front_camera_mp": rng.choice([2.0, 5.0, 8.0], n),
        "internal_memory": rng.choice([16.0, 32.0, 64.0, 128.0], n),
        "ram": rng.choice([2.0, 3.0, 4.0, 6.0], n),
        "battery": rng.uniform(2000, 5000, n),
        "weight": rng.uniform(120, 250, n),
        "release_year": rng.integers(2014, 2021, n),
        "days_used": rng.integers(100, 1000, n),
    })
    df["normalized_new_price"] = 4 + 0.1 * df["ram"] + rng.normal(0, 0.3, n)
    df["normalized_used_price"] = (
        0.6 * df["normalized_new_price"] + 1.0
        - 0.0004 * df["days_used"] + rng.normal(0, 0.1, n)
    )
    return df


def valid_inputs():
    return {
        "device_brand": "Samsung", "os": "Android", "4g": "Yes", "5g": "No",
        "screen_size": 14.0, "rear_camera_mp": 13.0, "front_camera_mp": 5.0,
        "internal_memory": 64.0, "ram": 4.0, "battery": 3000.0, "weight": 180.0,
        "release_year": 2018, "days_used": 500, "normalized_new_price": 4.5,
    }


# ---------------------------- Normal Equation ------------------------------

def test_normal_equation_recovers_known_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    y = 2.0 + 3.0 * X[:, 0] - 1.5 * X[:, 1]       # exact line, no noise
    theta = model.normal_equation_fit(X, y)
    assert np.allclose(theta, [2.0, 3.0, -1.5], atol=1e-8)


def test_normal_equation_handles_duplicate_columns():
    # Two identical columns make X^T X non-invertible; pinv must still work.
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 1))
    X = np.hstack([a, a])
    y = 1.0 + 4.0 * a[:, 0]
    theta = model.normal_equation_fit(X, y)
    assert np.all(np.isfinite(theta))
    assert np.allclose(model.predict(X, theta), y, atol=1e-8)


def test_hand_example_from_mentor_briefing():
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([3.0, 5.0, 7.0])
    assert np.allclose(model.normal_equation_fit(X, y), [1.0, 2.0])


# ---------------------------- Gradient Descent -----------------------------

def test_gradient_descent_matches_normal_equation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = 1.0 + X @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 0.05, 200)
    theta_ne = model.normal_equation_fit(X, y)
    theta_gd, _ = model.gradient_descent_fit(X, y, learning_rate=0.1, iterations=3000)
    assert np.allclose(theta_ne, theta_gd, atol=1e-3)


def test_gradient_descent_cost_goes_down():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    y = 1.0 + X @ np.array([1.0, 2.0])
    _, history = model.gradient_descent_fit(X, y, learning_rate=0.05, iterations=200)
    assert len(history) == 201                     # one per iteration + final
    assert history[-1] < history[0]
    assert np.all(np.diff(history) <= 1e-12)       # never increases


def test_gradient_descent_too_large_learning_rate_raises():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    y = rng.normal(size=50)
    with pytest.raises(ValueError):
        model.gradient_descent_fit(X, y, learning_rate=1000.0, iterations=500)


def test_gradient_descent_rejects_bad_settings():
    X = np.ones((5, 1))
    y = np.ones(5)
    with pytest.raises(ValueError):
        model.gradient_descent_fit(X, y, learning_rate=0, iterations=10)
    with pytest.raises(ValueError):
        model.gradient_descent_fit(X, y, learning_rate=0.1, iterations=0)


def test_models_reject_nan_and_shape_mismatch():
    with pytest.raises(ValueError):
        model.normal_equation_fit(np.array([[1.0], [np.nan]]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        model.normal_equation_fit(np.ones((3, 1)), np.ones(2))


# ------------------------------- Metrics -----------------------------------

def test_metrics_with_hand_calculated_values():
    y_true = [3.0, 5.0, 7.0]
    y_pred = [2.0, 5.0, 9.0]       # errors: -1, 0, +2
    assert model.mae(y_true, y_pred) == pytest.approx(1.0)
    assert model.mse(y_true, y_pred) == pytest.approx(5 / 3)
    assert model.rmse(y_true, y_pred) == pytest.approx((5 / 3) ** 0.5)
    assert model.r2_score(y_true, y_pred) == pytest.approx(1 - 5 / 8)


def test_perfect_prediction_gives_r2_of_one():
    y = [1.0, 2.0, 3.0]
    assert model.r2_score(y, y) == pytest.approx(1.0)
    assert model.mae(y, y) == 0.0


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError):
        model.mae([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        model.mse([], [])
    with pytest.raises(ValueError):
        model.rmse([1.0, np.nan], [1.0, 2.0])


# ---------------------- Loading, cleaning and splitting --------------------

def test_load_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        model.load_data(tmp_path / "does_not_exist.csv")


def test_load_data_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        model.load_data(bad)


def test_load_data_ok(tmp_path):
    good = tmp_path / "good.csv"
    make_demo_df(30).to_csv(good, index=False)
    assert len(model.load_data(good)) == 30


def test_clean_data_handles_duplicates_missing_and_invalid():
    df = make_demo_df(50)
    df.loc[0, "days_used"] = -10                      # impossible value
    df.loc[1, "battery"] = 0                          # impossible value
    df.loc[2, "ram"] = np.nan                         # missing feature (kept)
    df.loc[3, "normalized_used_price"] = np.nan       # missing target (dropped)
    df.loc[4, "4g"] = "maybe"                         # invalid yes/no
    df = pd.concat([df, df.iloc[10:13]], ignore_index=True)   # 3 duplicates
    original = df.copy()

    clean, report = model.clean_data(df)

    assert report["duplicates_removed"] == 3
    assert report["rows_dropped_missing_target"] == 1
    assert report["invalid_values_set_to_missing"]["days_used"] == 1
    assert report["invalid_values_set_to_missing"]["battery"] == 1
    assert report["invalid_values_set_to_missing"]["4g"] == 1
    assert len(clean) == 50 - 1                       # 50 + 3 dup - 3 dup - 1 target
    assert clean["4g"].dropna().isin([0.0, 1.0]).all()
    assert clean[model.TARGET].notna().all()
    pd.testing.assert_frame_equal(df, original)       # input was not modified


def test_split_is_reproducible_and_has_no_overlap():
    df = make_demo_df(100)
    df["row_id"] = np.arange(100)
    train1, test1 = model.train_test_split_df(df, 0.2, seed=7)
    train2, test2 = model.train_test_split_df(df, 0.2, seed=7)
    assert len(test1) == 20 and len(train1) == 80
    assert set(train1["row_id"]).isdisjoint(set(test1["row_id"]))
    assert list(test1["row_id"]) == list(test2["row_id"])
    with pytest.raises(ValueError):
        model.train_test_split_df(df, 1.5)


# ----------------------------- Preprocessing -------------------------------

def test_preprocessor_learns_from_training_data_only():
    df = make_demo_df(200)
    train_df, test_df = model.train_test_split_df(df, 0.25, seed=3)
    pre = model.Preprocessor().fit(train_df)
    X_train = pre.transform(train_df)
    X_test = pre.transform(test_df)

    # Stored statistics equal the TRAIN statistics (not test, not full data)
    assert pre.means["ram"] == pytest.approx(train_df["ram"].mean())
    assert pre.means["ram"] != pytest.approx(test_df["ram"].mean())
    # Train columns are standardized; test columns are not forced to mean 0
    assert X_train[:, 0].mean() == pytest.approx(0.0, abs=1e-9)
    assert X_train.shape[1] == X_test.shape[1] == len(pre.feature_names)


def test_preprocessor_handles_missing_and_unknown_values():
    train_df = make_demo_df(100)
    pre = model.Preprocessor().fit(train_df)
    row = train_df.iloc[[0]].copy()
    row["ram"] = np.nan
    row["device_brand"] = "BrandNeverSeen"
    X = pre.transform(row)
    assert np.all(np.isfinite(X))


def test_preprocessor_requires_fit_and_columns():
    with pytest.raises(ValueError):
        model.Preprocessor().transform(make_demo_df(5))
    with pytest.raises(ValueError):
        model.Preprocessor().fit(make_demo_df(5).drop(columns=["ram"]))


# ------------------------- Full training and prediction --------------------

def test_train_all_gives_valid_results_for_both_models():
    clean, _ = model.clean_data(make_demo_df(600))
    trained = model.train_all(clean, learning_rate=0.1, iterations=3000)

    assert trained["n_train"] + trained["n_test"] == len(clean)
    assert len(trained["theta_ne"]) == len(trained["theta_gd"]) == trained["n_features"] + 1
    for key in ("test_metrics_ne", "test_metrics_gd"):
        for value in trained[key].values():
            assert np.isfinite(value)
        assert trained[key]["R2"] > 0.5               # the model learned something
    # Both methods minimise the same cost, so test errors should be very close
    diff = abs(trained["test_metrics_ne"]["RMSE"] - trained["test_metrics_gd"]["RMSE"])
    assert diff < 0.01


def test_predict_one_matches_the_training_pipeline():
    clean, _ = model.clean_data(make_demo_df(300))
    trained = model.train_all(clean, learning_rate=0.1, iterations=2000)
    pre = trained["preprocessor"]

    # Take a real row, feed it through predict_one the way the app would
    row = clean.iloc[0]
    inputs = {c: row[c] for c in model.CATEGORICAL + model.NUMERIC + [model.NEW_PRICE]}
    inputs["4g"] = "Yes" if row["4g"] == 1.0 else "No"
    inputs["5g"] = "Yes" if row["5g"] == 1.0 else "No"
    result = model.predict_one(trained, inputs)

    # Same row predicted directly through preprocessor + model
    expected_ne = model.predict(pre.transform(clean.iloc[[0]]), trained["theta_ne"])[0]
    expected_gd = model.predict(pre.transform(clean.iloc[[0]]), trained["theta_gd"])[0]
    assert result["normal_equation"] == pytest.approx(expected_ne)
    assert result["gradient_descent"] == pytest.approx(expected_gd)


def test_validate_inputs_catches_bad_values():
    assert model.validate_inputs(valid_inputs()) == []

    bad = valid_inputs()
    bad["days_used"] = -1
    bad["battery"] = 0
    bad["ram"] = "abc"
    bad["screen_size"] = None
    bad["4g"] = "Maybe"
    bad["device_brand"] = "  "
    bad["normalized_new_price"] = float("nan")
    errors = model.validate_inputs(bad)
    assert len(errors) == 7

    # New price is not required when the model was trained without it
    no_price = valid_inputs()
    del no_price["normalized_new_price"]
    assert model.validate_inputs(no_price, use_new_price=False) == []
    assert model.validate_inputs(no_price, use_new_price=True) != []


def test_predict_one_rejects_invalid_input():
    clean, _ = model.clean_data(make_demo_df(200))
    trained = model.train_all(clean, learning_rate=0.1, iterations=500)
    bad = valid_inputs()
    bad["ram"] = -4
    with pytest.raises(ValueError):
        model.predict_one(trained, bad)


def test_out_of_range_warning():
    ranges = {"ram": (1.0, 8.0)}
    assert model.out_of_range_warnings({"ram": 4.0}, ranges) == []
    assert len(model.out_of_range_warnings({"ram": 32.0}, ranges)) == 1


def test_coefficient_table_shape():
    clean, _ = model.clean_data(make_demo_df(200))
    trained = model.train_all(clean, learning_rate=0.1, iterations=500)
    table = model.coefficient_table(trained)
    assert len(table) == trained["n_features"] + 1
    assert table["feature"].iloc[0] == "bias (intercept)"


# ------------------------------ Real dataset -------------------------------

def test_real_dataset_end_to_end_if_present():
    if not model.DATA_PATH.exists():
        pytest.skip("data/used_device_data.csv not found")
    raw = model.load_data()
    clean, report = model.clean_data(raw)
    trained = model.train_all(clean)
    assert report["rows_clean"] > 0
    for key in ("test_metrics_ne", "test_metrics_gd"):
        assert all(np.isfinite(v) for v in trained[key].values())