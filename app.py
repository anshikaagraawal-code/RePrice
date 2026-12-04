
"""
app.py - RePrice: Used Smartphone Price Estimator

Streamlit dashboard:
1. Home
2. Dataset Insights
3. Price Prediction
4. Model Comparison

Machine Learning logic is implemented in model.py.
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import streamlit as st

import model


# ----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION AND THEME
# ----------------------------------------------------------------------------

st.set_page_config(
    page_title="RePrice",
    page_icon="📱",
    layout="wide"
)

NE_COLOR = "#594438"
GD_COLOR = "#8D9B83"
NEUTRAL_COLOR = "#B7A597"

CSS_PATH = Path(__file__).parent / "assets" / "style.css"

if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as css_file:
        custom_css = css_file.read()

    st.markdown(
        f"<style>{custom_css}</style>",
        unsafe_allow_html=True
    )

import streamlit.components.v1 as components

components.html("""
<script>
const parentDoc = window.parent.document;
const root = parentDoc.querySelector('.stApp');

if (root) {
    let glow = parentDoc.getElementById('cursor-glow');

    if (!glow) {
        glow = parentDoc.createElement('div');
        glow.id = 'cursor-glow';

        Object.assign(glow.style, {
            position: 'fixed',
            width: '420px',
            height: '420px',
            borderRadius: '50%',
            pointerEvents: 'none',
            zIndex: '999999',
            background: 'radial-gradient(circle, rgba(88,166,255,0.16), rgba(63,185,80,0.07) 35%, transparent 70%)',
            transform: 'translate(-50%, -50%)',
            transition: 'left 0.06s linear, top 0.06s linear'
        });

        parentDoc.body.appendChild(glow);
    }

    parentDoc.addEventListener('mousemove', function(e) {
        glow.style.left = e.clientX + 'px';
        glow.style.top = e.clientY + 'px';
    });
}
</script>
""", height=0)


# ----------------------------------------------------------------------------
# 2. DATA LOADING AND MODEL TRAINING
# ----------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading dataset...")
def load_and_clean():
    raw = model.load_data()
    clean, report = model.clean_data(raw)
    return raw, clean, report


@st.cache_resource(show_spinner="Training machine learning models...")
def train_cached(learning_rate, iterations):
    _, clean, _ = load_and_clean()

    return model.train_all(
        clean,
        learning_rate=learning_rate,
        iterations=iterations
    )


def get_data():
    try:
        return load_and_clean()

    except (FileNotFoundError, ValueError) as error:
        st.error(f"Could not load dataset: {error}")
        st.stop()


def get_trained(
    learning_rate=model.DEFAULT_LEARNING_RATE,
    iterations=model.DEFAULT_ITERATIONS
):
    get_data()

    try:
        return train_cached(
            float(learning_rate),
            int(iterations)
        )

    except ValueError as error:
        st.error(f"Model training failed: {error}")
        st.stop()


# ----------------------------------------------------------------------------
# 3. HELPER FUNCTIONS
# ----------------------------------------------------------------------------

def show_figure(fig):
    fig.patch.set_facecolor("#FFFCF8")

    for ax in fig.axes:
        ax.set_facecolor("#FFFCF8")
        ax.tick_params(colors="#594438")
        ax.xaxis.label.set_color("#594438")
        ax.yaxis.label.set_color("#594438")
        ax.title.set_color("#352720")
        ax.spines["bottom"].set_color("#E6DCD2")
        ax.spines["left"].set_color("#E6DCD2")

    st.pyplot(fig)
    plt.close(fig)


def tidy_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def get_categories(df, column):
    values = sorted(
        df[column].dropna().astype(str).unique().tolist()
    )

    if "Unknown" not in values:
        values.append("Unknown")

    return values if values else ["Unknown"]


def money(value):
    """Format a numeric value as Indian Rupees."""
    return f"₹{value:,.0f}"


def get_phone_reference_details(clean, brand, phone_model):
    """
    Get dataset-based launch price and launch year.

    Exact brand-model match is preferred.
    Brand-level median is used as a fallback.
    """

    matched = clean[
        (clean["brand"].astype(str) == str(brand)) &
        (clean["model"].astype(str) == str(phone_model))
    ]

    if matched.empty:
        matched = clean[
            clean["brand"].astype(str) == str(brand)
        ]

    if matched.empty:
        matched = clean

    return {
        "launch_price_inr": float(
            matched["launch_price_inr"].median()
        ),
        "launch_year": int(
            round(matched["launch_year"].median())
        )
    }


# ----------------------------------------------------------------------------
# PAGE 1: HOME
# ----------------------------------------------------------------------------

def page_home():

    raw, clean, report = get_data()
    trained = get_trained()

    st.title("RePrice")
    st.subheader("Used Smartphone Price Estimator")

    st.write(
        "RePrice is a machine learning application that estimates "
        "the resale price of a used smartphone using its specifications "
        "and condition-related details. It implements Linear Regression "
        "from scratch using two algorithms: **Normal Equation** and "
        "**Gradient Descent**."
    )

    st.info(
        "All prices are displayed in Indian Rupees (INR). "
        "The current dataset is a synthetic India-oriented dataset, "
        "so predictions are experimental estimates and not verified "
        "live market prices."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Dataset Records", f"{len(raw):,}")
    col2.metric("Clean Records", f"{len(clean):,}")
    col3.metric("Dataset Columns", f"{raw.shape[1]}")
    col4.metric("Model Features", f"{trained['n_features']}")

    st.divider()

    st.markdown("### Model Overview")

    left, right = st.columns(2)

    with left:
        st.markdown("**Normal Equation**")
        st.write(
            "Calculates model weights directly using the "
            "pseudoinverse of the feature matrix."
        )

    with right:
        st.markdown("**Gradient Descent**")
        st.write(
            "Starts with initial weights and updates them "
            "iteratively to reduce prediction error."
        )

    st.write(
        f"Both models use the same dataset split: "
        f"{trained['n_train']:,} training records and "
        f"{trained['n_test']:,} testing records."
    )

    st.divider()

    st.markdown("### Explore RePrice")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Dataset Insights**")
        st.write(
            "Explore smartphone records, data quality and visualizations."
        )

        st.markdown("**Price Prediction**")
        st.write(
            "Enter smartphone details to estimate its resale price."
        )

    with col2:
        st.markdown("**Model Comparison**")
        st.write(
            "Compare the performance of both machine learning algorithms."
        )

    st.caption(
        "RePrice — A Linear Regression based smartphone resale price estimator."
    )


# ----------------------------------------------------------------------------
# PAGE 2: DATASET INSIGHTS
# ----------------------------------------------------------------------------

def page_dataset_insights():

    raw, clean, report = get_data()

    st.title("Dataset Insights")

    st.caption("Source file: data/indian_used_phones.csv")

    tab_preview, tab_quality, tab_charts = st.tabs(
        [
            "Preview and Statistics",
            "Data Quality",
            "Charts"
        ]
    )

    with tab_preview:

        col1, col2 = st.columns(2)

        col1.metric("Total Rows", f"{raw.shape[0]:,}")
        col2.metric("Total Columns", f"{raw.shape[1]}")

        st.markdown("### Dataset Preview")
        st.dataframe(raw.head(20), use_container_width=True)

        st.markdown("### Column Information")

        info = pd.DataFrame({
            "Column": raw.columns,
            "Data Type": [str(t) for t in raw.dtypes],
            "Non-Missing Values": raw.notna().sum().to_numpy(),
            "Unique Values": raw.nunique().to_numpy()
        })

        st.dataframe(info, use_container_width=True)

        st.markdown("### Numeric Statistics")

        st.dataframe(
            raw.describe().T.round(2),
            use_container_width=True
        )

    with tab_quality:

        st.markdown("### Missing Values")

        missing = raw.isna().sum()

        missing_table = pd.DataFrame({
            "Column": missing.index,
            "Missing Values": missing.to_numpy(),
            "Missing Percentage": (
                missing / len(raw) * 100
            ).round(2).to_numpy()
        })

        missing_table = missing_table[
            missing_table["Missing Values"] > 0
        ]

        if missing_table.empty:
            st.success("No missing values found.")

        else:
            st.dataframe(
                missing_table.reset_index(drop=True),
                use_container_width=True
            )

            fig, ax = plt.subplots(figsize=(8, 4))

            ax.barh(
                missing_table["Column"],
                missing_table["Missing Values"],
                color=NEUTRAL_COLOR
            )

            ax.invert_yaxis()
            ax.set_xlabel("Missing Values")

            tidy_axes(ax)
            fig.tight_layout()
            show_figure(fig)

        st.caption(
            "Missing feature values are filled using training-data "
            "medians or most common values during preprocessing."
        )

        st.divider()

        st.markdown("### Cleaning Report")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Duplicates Removed",
            report["duplicates_removed"]
        )

        col2.metric(
            "Missing Target Rows Removed",
            report["rows_dropped_missing_target"]
        )

        col3.metric(
            "Records Used",
            f"{report['rows_clean']:,}"
        )

        invalid = report["invalid_values_set_to_missing"]

        if invalid:
            st.warning("Invalid values were treated as missing.")

            st.dataframe(
                pd.DataFrame({
                    "Column": list(invalid.keys()),
                    "Invalid Values": list(invalid.values())
                }),
                use_container_width=True
            )

        else:
            st.success("No impossible numeric values detected.")

    with tab_charts:

        st.markdown("### Brand Distribution")

        col1, col2 = st.columns(2)

        with col1:

            counts = clean["brand"].value_counts().head(15)

            fig, ax = plt.subplots(figsize=(7, 4))

            ax.barh(
                counts.index.astype(str),
                counts.to_numpy(),
                color=NE_COLOR
            )

            ax.invert_yaxis()
            ax.set_xlabel("Number of Phones")

            tidy_axes(ax)
            fig.tight_layout()
            show_figure(fig)

        with col2:

            st.markdown("### Resale Price Distribution")

            fig, ax = plt.subplots(figsize=(7, 4))

            ax.hist(
                clean[model.TARGET],
                bins=30,
                color=GD_COLOR,
                edgecolor="white"
            )

            ax.set_xlabel("Estimated Resale Price (INR)")
            ax.set_ylabel("Number of Phones")

            ax.xaxis.set_major_formatter(
                plt.FuncFormatter(
                    lambda x, _: f"₹{x / 1000:.0f}K"
                )
            )

            tidy_axes(ax)
            fig.tight_layout()
            show_figure(fig)

        st.divider()

        st.markdown("### Launch Price vs Resale Price")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.scatter(
            clean["launch_price_inr"],
            clean[model.TARGET],
            s=12,
            alpha=0.4,
            color=NE_COLOR
        )

        ax.set_xlabel("Launch Price (INR)")
        ax.set_ylabel("Estimated Resale Price (INR)")

        tidy_axes(ax)
        fig.tight_layout()
        show_figure(fig)

        st.markdown("### Phone Age vs Resale Price")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.scatter(
            clean["age_years"],
            clean[model.TARGET],
            s=12,
            alpha=0.4,
            color=GD_COLOR
        )

        ax.set_xlabel("Age of Phone (Years)")
        ax.set_ylabel("Estimated Resale Price (INR)")

        tidy_axes(ax)
        fig.tight_layout()
        show_figure(fig)

        st.markdown("### Feature Correlation with Resale Price")

        feature_cols = model.NUMERIC + model.BINARY

        correlation = (
            clean[feature_cols]
            .corrwith(clean[model.TARGET])
            .dropna()
            .sort_values()
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.barh(
            correlation.index,
            correlation.to_numpy(),
            color=NE_COLOR
        )

        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Correlation")

        tidy_axes(ax)
        fig.tight_layout()
        show_figure(fig)

        st.caption(
            "Correlation shows linear association. "
            "It does not prove cause and effect."
        )


# ----------------------------------------------------------------------------
# PAGE 3: PRICE PREDICTION
# ----------------------------------------------------------------------------

def page_prediction():

    raw, clean, report = get_data()
    trained = get_trained()

    st.title("Price Prediction")

    st.write(
        "Enter the specifications and condition of a used smartphone "
        "to estimate its resale price in Indian Rupees."
    )

    st.info(
        "Original launch price and launch year are automatically "
        "referenced from the dataset. You only need to enter the "
        "phone's specifications and current condition."
    )

    median = clean[model.NUMERIC].median()

    with st.form("prediction_form"):

        st.markdown("### Basic Smartphone Details")

        col1, col2 = st.columns(2)

        with col1:

            brand = st.selectbox(
                "Brand",
                get_categories(clean, "brand")
            )

            phone_model = st.selectbox(
                "Model",
                get_categories(clean, "model")
            )

            city = st.selectbox(
                "City",
                get_categories(clean, "city")
            )

            seller_type = st.selectbox(
                "Seller Type",
                get_categories(clean, "seller_type")
            )

            age = st.number_input(
                "Age of Phone (Years)",
                min_value=0.0,
                max_value=30.0,
                value=float(median["age_years"]),
                step=0.5
            )

        with col2:

            processor = st.selectbox(
                "Processor",
                get_categories(clean, "processor")
            )

            ram = st.number_input(
                "RAM (GB)",
                min_value=1.0,
                max_value=64.0,
                value=float(median["ram_gb"]),
                step=1.0
            )

            storage = st.number_input(
                "Storage (GB)",
                min_value=8.0,
                max_value=4096.0,
                value=float(median["storage_gb"]),
                step=8.0
            )

            display = st.number_input(
                "Display Refresh Rate (Hz)",
                min_value=30.0,
                max_value=240.0,
                value=float(median["display_hz"]),
                step=1.0
            )

            battery_health = st.number_input(
                "Battery Health (%)",
                min_value=1.0,
                max_value=100.0,
                value=float(median["battery_health_pct"]),
                step=1.0
            )

            camera = st.number_input(
                "Camera (MP)",
                min_value=1.0,
                max_value=300.0,
                value=float(median["camera_mp"]),
                step=1.0
            )

        st.divider()

        st.markdown("### Phone Condition")

        col3, col4 = st.columns(2)

        with col3:

            condition = st.selectbox(
                "Overall Condition",
                get_categories(clean, "condition")
            )

            scratches = st.selectbox(
                "Scratches",
                get_categories(clean, "scratches")
            )

            network = st.selectbox(
                "Network",
                get_categories(clean, "network")
            )

            repair_history = st.selectbox(
                "Repair History",
                get_categories(clean, "repair_history")
            )

        with col4:

            screen_crack = st.selectbox(
                "Screen Crack",
                ["No", "Yes"]
            )

            box = st.selectbox(
                "Original Box Available",
                ["Yes", "No"]
            )

            charger = st.selectbox(
                "Original Charger Available",
                ["Yes", "No"]
            )

            invoice = st.selectbox(
                "Purchase Invoice Available",
                ["Yes", "No"]
            )

            warranty = st.selectbox(
                "Warranty Available",
                ["Yes", "No"]
            )

        st.divider()

        submitted = st.form_submit_button(
            "Estimate Resale Price",
            use_container_width=True
        )

    if not submitted:
        st.caption(
            "Fill in the details and click Estimate Resale Price."
        )
        return

    # Automatically obtain launch details from the dataset
    reference = get_phone_reference_details(
        clean,
        brand,
        phone_model
    )

    inputs = {
        "brand": brand,
        "model": phone_model,
        "city": city,
        "seller_type": seller_type,
        "processor": processor,
        "condition": condition,
        "scratches": scratches,
        "network": network,
        "repair_history": repair_history,

        "screen_crack": screen_crack,
        "box": box,
        "charger": charger,
        "invoice": invoice,
        "warranty": warranty,

        # Internally populated model features
        "launch_price_inr": reference["launch_price_inr"],
        "launch_year": reference["launch_year"],

        "age_years": age,
        "ram_gb": ram,
        "storage_gb": storage,
        "display_hz": display,
        "battery_health_pct": battery_health,
        "camera_mp": camera
    }

    errors = model.validate_inputs(inputs)

    if errors:
        st.error("Please correct these details:")

        for message in errors:
            st.error(message)

        return

    try:
        result = model.predict_one(trained, inputs)

    except ValueError as error:
        st.error(f"Prediction failed: {error}")
        return

    # Calculate combined estimate
    estimated_price = (
        float(result["normal_equation"]) +
        float(result["gradient_descent"])
    ) / 2

    original_price = reference["launch_price_inr"]

    price_difference = original_price - estimated_price

    if original_price > 0:
        depreciation_pct = (
            price_difference / original_price
        ) * 100
    else:
        depreciation_pct = 0

    st.divider()

    st.markdown("### Device Price Summary")

    st.caption(
        f"Selected Device: {brand} {phone_model}"
    )

    price_col1, price_col2, price_col3 = st.columns(3)

    price_col1.metric(
        "Original Launch Price",
        money(original_price)
    )

    price_col2.metric(
        "Estimated Resale Value",
        money(estimated_price)
    )

    if price_difference >= 0:

        price_col3.metric(
            "Estimated Price Depreciation",
            money(price_difference),
            delta=f"{depreciation_pct:.1f}% depreciation",
            delta_color="inverse"
        )

    else:

        price_col3.metric(
            "Estimated Price Difference",
            money(abs(price_difference)),
            delta=f"{abs(depreciation_pct):.1f}% above reference",
            delta_color="normal"
        )

    st.caption(
        f"Dataset reference launch year: {reference['launch_year']}"
    )

    st.info(
        "The original launch price and launch year are dataset-based "
        "reference values. They are not verified historical prices "
        "for the exact device."
    )

    st.divider()

    st.markdown("### Model-wise Prediction")

    col1, col2 = st.columns(2)

    col1.metric(
        "Normal Equation",
        money(result["normal_equation"])
    )

    col2.metric(
        "Gradient Descent",
        money(result["gradient_descent"])
    )

    gap = abs(
        result["normal_equation"] -
        result["gradient_descent"]
    )

    st.caption(
        f"Difference between both model estimates: {money(gap)}"
    )

    low = float(clean[model.TARGET].min())
    high = float(clean[model.TARGET].max())

    st.markdown("### Dataset Price Reference")

    col1, col2, col3 = st.columns(3)

    col1.metric("Minimum", money(low))
    col2.metric("Median", money(clean[model.TARGET].median()))
    col3.metric("Maximum", money(high))

    for warning in model.out_of_range_warnings(
        inputs,
        trained["train_ranges"]
    ):
        st.warning(warning)

    estimates = [
        result["normal_equation"],
        result["gradient_descent"]
    ]

    if min(estimates) < low or max(estimates) > high:
        st.warning(
            "At least one estimate is outside the dataset's target price "
            "range. Treat this prediction with extra caution."
        )

    st.caption(
        "The combined estimate is the average of the two model predictions. "
        "This is an experimental estimate based on a synthetic dataset, "
        "not a guaranteed selling price or live market valuation."
    )


# ----------------------------------------------------------------------------
# PAGE 4: MODEL COMPARISON
# ----------------------------------------------------------------------------

def describe_comparison(ne, gd):

    ne_rmse = ne["RMSE"]
    gd_rmse = gd["RMSE"]

    relative_gap = (
        abs(ne_rmse - gd_rmse) / max(ne_rmse, 1e-12)
    )

    if relative_gap < 0.005:

        verdict = (
            "Both models perform practically the same on this test set."
        )

    elif ne_rmse < gd_rmse:

        verdict = (
            "**Normal Equation** has a lower test RMSE "
            "on this particular split."
        )

    else:

        verdict = (
            "**Gradient Descent** has a lower test RMSE "
            "on this particular split."
        )

    explanation = (
        "Both algorithms minimise the same squared-error objective. "
        "Normal Equation calculates the least-squares solution directly "
        "using a pseudoinverse. Gradient Descent approaches the solution "
        "through repeated weight updates. Their performance can differ "
        "slightly because of convergence and numerical precision."
    )

    return verdict, explanation


def page_model_comparison():

    get_data()

    st.title("Model Comparison")

    st.write(
        "Compare Normal Equation and Gradient Descent using the same "
        "training records, preprocessing and unseen test records."
    )

    with st.expander("Gradient Descent Settings"):

        learning_rate = st.number_input(
            "Learning Rate",
            min_value=0.0001,
            max_value=1.0,
            value=float(model.DEFAULT_LEARNING_RATE),
            step=0.01,
            format="%.4f"
        )

        iterations = st.number_input(
            "Iterations",
            min_value=100,
            max_value=50000,
            value=int(model.DEFAULT_ITERATIONS),
            step=500
        )

        st.caption(
            "These settings affect the comparison page. "
            "The Price Prediction page uses default settings."
        )

    trained = get_trained(
        learning_rate,
        iterations
    )

    ne = trained["test_metrics_ne"]
    gd = trained["test_metrics_gd"]

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Records", f"{trained['n_train']:,}")
    col2.metric("Testing Records", f"{trained['n_test']:,}")
    col3.metric("Input Features", trained["n_features"])

    st.divider()

    st.markdown("### Test Performance")

    table = pd.DataFrame({
        "Metric": ["MAE", "MSE", "RMSE", "R²"],
        "Normal Equation": [
            ne["MAE"], ne["MSE"], ne["RMSE"], ne["R2"]
        ],
        "Gradient Descent": [
            gd["MAE"], gd["MSE"], gd["RMSE"], gd["R2"]
        ]
    })

    st.dataframe(
        table.set_index("Metric").round(3),
        use_container_width=True
    )

    st.caption(
        "Lower MAE, MSE and RMSE indicate smaller errors. "
        "Higher R² indicates a better fit."
    )

    verdict, explanation = describe_comparison(ne, gd)

    st.markdown(verdict)
    st.write(explanation)

    st.divider()

    st.markdown("### Metric Comparison")

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5))

    metrics = ["MAE", "MSE", "RMSE", "R2"]
    labels = ["MAE", "MSE", "RMSE", "R²"]

    for ax, metric, label in zip(axes, metrics, labels):

        bars = ax.bar(
            ["Normal Eq.", "Grad. Desc."],
            [ne[metric], gd[metric]],
            color=[NE_COLOR, GD_COLOR]
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            fontsize=7
        )

        ax.set_title(label)
        ax.tick_params(axis="x", rotation=15)

        tidy_axes(ax)

    fig.tight_layout()
    show_figure(fig)

    st.divider()

    st.markdown("### Gradient Descent Convergence")

    history = trained["cost_history"]

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        history,
        color=GD_COLOR,
        label="Gradient Descent Cost"
    )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cost J")

    if np.all(np.asarray(history) > 0):
        ax.set_yscale("log")

    ax.legend()
    tidy_axes(ax)

    fig.tight_layout()
    show_figure(fig)

    start_cost = float(history[0])
    final_cost = float(history[-1])

    col1, col2, col3 = st.columns(3)

    col1.metric("Initial Cost", f"{start_cost:.5f}")
    col2.metric("Final Cost", f"{final_cost:.5f}")

    reduction = (
        (start_cost - final_cost) / start_cost * 100
        if start_cost > 0 else 0
    )

    col3.metric("Cost Reduction", f"{reduction:.2f}%")

    st.caption(
        "A decreasing cost indicates that Gradient Descent is reducing "
        "the training error over iterations."
    )

    st.divider()

    st.markdown("### Predicted vs Actual Prices")

    y_test = trained["y_test"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    predictions = [
        (
            axes[0],
            trained["pred_test_ne"],
            "Normal Equation",
            NE_COLOR
        ),
        (
            axes[1],
            trained["pred_test_gd"],
            "Gradient Descent",
            GD_COLOR
        )
    ]

    for ax, pred, name, color in predictions:

        ax.scatter(
            y_test,
            pred,
            s=10,
            alpha=0.4,
            color=color
        )

        low = min(y_test.min(), pred.min())
        high = max(y_test.max(), pred.max())

        ax.plot(
            [low, high],
            [low, high],
            color="black",
            linewidth=1
        )

        ax.set_title(name)
        ax.set_xlabel("Actual Price (INR)")
        ax.set_ylabel("Predicted Price (INR)")

        tidy_axes(ax)

    fig.tight_layout()
    show_figure(fig)

    st.caption(
        "Points closer to the diagonal line represent more accurate predictions."
    )

    st.divider()

    st.markdown("### Training vs Testing Performance")

    comparison = pd.DataFrame({
        "Model": ["Normal Equation", "Gradient Descent"],
        "Training RMSE": [
            trained["train_metrics_ne"]["RMSE"],
            trained["train_metrics_gd"]["RMSE"]
        ],
        "Testing RMSE": [
            ne["RMSE"],
            gd["RMSE"]
        ],
        "Training R²": [
            trained["train_metrics_ne"]["R2"],
            trained["train_metrics_gd"]["R2"]
        ],
        "Testing R²": [
            ne["R2"],
            gd["R2"]
        ]
    })

    st.dataframe(
        comparison.set_index("Model").round(3),
        use_container_width=True
    )

    st.caption(
        "A much larger testing error than training error can indicate overfitting."
    )

    st.divider()

    st.markdown("### Learned Model Coefficients")

    weights = model.coefficient_table(trained)

    weights["absolute_weight"] = (
        weights["normal_equation"].abs()
    )

    weights = (
        weights.sort_values(
            "absolute_weight",
            ascending=False
        )
        .head(15)
        .drop(columns="absolute_weight")
    )

    st.dataframe(
        weights.round(4),
        use_container_width=True
    )

    st.caption(
        "The coefficients show how the model weights each encoded feature. "
        "Categorical features are represented through one-hot encoding."
    )


# ----------------------------------------------------------------------------
# 5. SIDEBAR NAVIGATION
# ----------------------------------------------------------------------------

PAGES = {
    "Home": page_home,
    "Dataset Insights": page_dataset_insights,
    "Price Prediction": page_prediction,
    "Model Comparison": page_model_comparison
}

with st.sidebar:

    st.markdown(
        """
        <div class="rp-brand">
            <span class="rp-brand-icon">✦</span>
            <span>RePrice</span>
        </div>
        <p style="color:#B7A597;font-size:12px;margin-top:-8px;">
            SMARTPHONE RESALE ANALYTICS
        </p>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.caption("MAIN MENU")

    choice = st.radio(
        "Navigation",
        options=list(PAGES.keys()),
        format_func=lambda page: {
            "Home": "⌂  Home",
            "Dataset Insights": "▦  Dataset Insights",
            "Price Prediction": "◈  Price Prediction",
            "Model Comparison": "▥  Model Comparison"
        }[page],
        label_visibility="collapsed",
        key="main_navigation"
    )

    st.divider()

    st.markdown(
        """
        <div style="
            background:#594438;
            padding:14px;
            border-radius:12px;
            margin-top:20px;
        ">
            <p style="font-size:12px;color:#D9C9BC;margin:0;">
                PROJECT
            </p>
            <p style="font-size:14px;font-weight:700;color:white;margin:6px 0;">
                RePrice ML
            </p>
            <p style="font-size:11px;color:#D9C9BC;margin:0;">
                Linear Regression<br>
                Normal Equation & Gradient Descent
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <p style="
            color:#B7A597;
            font-size:11px;
            margin-top:30px;
            text-align:center;
        ">
            RePrice • Machine Learning Project
        </p>
        """,
        unsafe_allow_html=True
    )

st.markdown(
    """
    <div style="
        display:flex;
        justify-content:flex-end;
        align-items:center;
        padding:4px 0 14px;
        border-bottom:1px solid #E6DCD2;
        margin-bottom:22px;
    ">
        <span style="
            background:#E9EEE5;
            color:#53664D;
            padding:7px 12px;
            border-radius:20px;
            font-size:12px;
            font-weight:600;
        ">
            ● ML MODEL DASHBOARD
        </span>
    </div>
    """,
    unsafe_allow_html=True
)

PAGES[choice]()
