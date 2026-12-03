# RePrice: Used Smartphone Price Estimator

RePrice is a college Machine Learning project that estimates the resale price of a
used smartphone from its specifications. It implements **Linear Regression in two
ways, from scratch with NumPy**, and compares them on the same data:

1. **Normal Equation** (using the pseudoinverse)
2. **Gradient Descent**

scikit-learn's `LinearRegression` is not used anywhere.

> **Important:** the target `normalized_used_price` is a *normalized* value, not a
> price in rupees, dollars or euros. All predictions are in the same normalized
> units and cannot be converted into a currency amount.

## Features

- Dataset insights: preview, statistics, missing values, duplicates, charts
- Price prediction with input validation and clear error messages
- Model comparison: MAE, MSE, RMSE and R², charts, Gradient Descent cost history
- Both models use the same train/test split, features and preprocessing
- Automated tests with pytest

## Project structure

```text
RePrice/
├── app.py              Streamlit dashboard (user interface only)
├── model.py            All Machine Learning logic
├── requirements.txt    Python packages to install
├── README.md           This file
├── data/
│   ├── used_device_data.csv   Dataset (never modified by the code)
│   └── data_card.md           Source, licence and limitations of the dataset
└── tests/
    └── test_model.py   Automated tests
```

## Setup

Open a terminal in the `RePrice` folder, activate your virtual environment, then:

```bash
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

The app opens at http://localhost:8501.

## Run the tests

```bash
python -m pytest -v
```

## How it works

1. **Cleaning:** duplicate rows are removed, impossible values (for example a
   negative battery) are marked as missing, and rows without a target price are dropped.
2. **Split:** 80% training and 20% test with a fixed random seed.
3. **Preprocessing** (learned from the training data only, to avoid data leakage):
   missing values are filled with the median, numeric features are standardized,
   brand and operating system are one-hot encoded, and 4G/5G become 0/1.
4. **Normal Equation:** `w = pinv(X) · y`, where X has a column of ones for the intercept.
5. **Gradient Descent:** repeat `w = w − learning_rate · Xᵀ(Xw − y) / m` and store the cost.
6. **Evaluation:** both models are scored on the same unseen test records.

Open the *Model Comparison* page of the app to see the actual results for your data.

## Limitations

- Prices are normalized, so predictions are not currency amounts.
- There is no physical-condition column in the dataset.
- Linear Regression can only learn straight-line relationships.
- Estimates for phones very different from the training data are unreliable.
- The data is a fixed snapshot and does not reflect current market prices.

## Future improvements

- A dataset with real currency prices and a physical-condition column
- Polynomial features and regularization
- Cross-validation
- Other model types for comparison

## Dataset

See `data/data_card.md` for the source, licence and details of the dataset.