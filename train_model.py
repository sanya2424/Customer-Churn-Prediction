"""
Train machine learning models for Telco Customer Churn prediction.

This script is intentionally written in a beginner-friendly style so it can be
explained during a project viva or interview. It covers:
1. Data loading
2. Data cleaning and missing-value handling
3. Basic EDA plots
4. Encoding categorical columns
5. Scaling numeric columns where useful
6. Feature selection
7. Model training, comparison, and saving the best model
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "churn_prediction.csv"
MODEL_DIR = PROJECT_ROOT / "model"
ASSETS_DIR = PROJECT_ROOT / "assets"
RANDOM_STATE = 42


def make_one_hot_encoder() -> OneHotEncoder:
    """Create OneHotEncoder in a way that works across sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def load_data(data_path: Path) -> pd.DataFrame:
    """Load the CSV dataset and remove extra spaces from column names."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {data_path}\n"
            "Place the Telco Customer Churn CSV in the data folder and name it "
            "'churn_prediction.csv', or pass a custom path with --data."
        )

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean common issues in the Telco Customer Churn dataset."""
    df = df.copy()

    # customerID is only an identifier. It does not help the model learn churn.
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # In the Telco dataset, TotalCharges may contain blank strings.
    # errors="coerce" converts invalid values to NaN so we can impute them later.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # The target column is converted from Yes/No labels to 1/0 numbers.
    if "Churn" not in df.columns:
        raise ValueError("The dataset must contain a target column named 'Churn'.")

    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    df = df.dropna(subset=["Churn"])
    df["Churn"] = df["Churn"].astype(int)

    # Remove duplicate rows if any are present.
    df = df.drop_duplicates()
    return df


def create_eda_plots(df: pd.DataFrame) -> None:
    """Create simple visualizations that explain the dataset."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plot_df = df.copy()
    plot_df["ChurnLabel"] = plot_df["Churn"].map({0: "No", 1: "Yes"})

    plt.figure(figsize=(6, 4))
    sns.countplot(data=plot_df, x="ChurnLabel", palette=["#4C78A8", "#F58518"])
    plt.title("Churn Class Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "churn_distribution.png", dpi=150)
    plt.close()

    if "Contract" in df.columns:
        plt.figure(figsize=(8, 4))
        sns.countplot(data=plot_df, x="Contract", hue="ChurnLabel", palette=["#4C78A8", "#F58518"])
        plt.title("Churn by Contract Type")
        plt.xlabel("Contract")
        plt.ylabel("Number of Customers")
        plt.legend(title="Churn")
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "churn_by_contract.png", dpi=150)
        plt.close()

    if "tenure" in df.columns:
        plt.figure(figsize=(8, 4))
        sns.histplot(data=plot_df, x="tenure", hue="ChurnLabel", bins=30, kde=True, element="step")
        plt.title("Tenure Distribution by Churn")
        plt.xlabel("Tenure in Months")
        plt.ylabel("Number of Customers")
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "tenure_distribution.png", dpi=150)
        plt.close()
        
    if "MonthlyCharges" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.boxplot(data=plot_df, x="ChurnLabel", y="MonthlyCharges", palette=["#4C78A8", "#F58518"])
        plt.title("Monthly Charges by Churn")
        plt.xlabel("Churn")
        plt.ylabel("Monthly Charges")
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "monthly_charges_boxplot.png", dpi=150)
        plt.close()


def build_preprocessor(numeric_features: list[str], categorical_features: list[str], scale_numeric: bool) -> ColumnTransformer:
    """Build preprocessing steps for numeric and categorical columns."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]

    # Logistic Regression benefits from scaled numeric features.
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def build_model_pipelines(numeric_features: list[str], categorical_features: list[str]) -> dict[str, Pipeline]:
    """Create beginner-friendly model pipelines."""
    scaled_preprocessor = build_preprocessor(numeric_features, categorical_features, scale_numeric=True)
    tree_preprocessor = build_preprocessor(numeric_features, categorical_features, scale_numeric=False)

    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", scaled_preprocessor),
                ("feature_selection", SelectKBest(score_func=mutual_info_classif, k=20)),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", tree_preprocessor),
                ("feature_selection", SelectKBest(score_func=mutual_info_classif, k=20)),
                ("model", DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", tree_preprocessor),
                ("feature_selection", SelectKBest(score_func=mutual_info_classif, k=20)),
                ("model", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
            ]
        ),
    }
    

def evaluate_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Calculate common classification metrics."""
    y_pred = model.predict(x_test)
    y_probability = model.predict_proba(x_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_probability),
    }


def save_confusion_matrix(model_name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Save a confusion matrix plot for one model."""
    y_pred = model.predict(x_test)
    matrix = confusion_matrix(y_test, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["Not Churn", "Churn"])
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    plt.savefig(ASSETS_DIR / f"confusion_matrix_{safe_name}.png", dpi=150)
    plt.close()


def get_selected_feature_names(best_pipeline: Pipeline) -> list[str]:
    """Return names of the features kept by SelectKBest."""
    preprocessor = best_pipeline.named_steps["preprocessor"]
    selector = best_pipeline.named_steps["feature_selection"]
    all_feature_names = preprocessor.get_feature_names_out()
    selected_mask = selector.get_support()
    return list(all_feature_names[selected_mask])


def train_and_compare(data_path: Path) -> None:
    """Run the full churn prediction workflow."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_data(data_path)
    cleaned_df = clean_data(raw_df)

    create_eda_plots(cleaned_df)

    x = cleaned_df.drop(columns=["Churn"])
    y = cleaned_df["Churn"]

    numeric_features = x.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = x.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model_pipelines = build_model_pipelines(numeric_features, categorical_features)
    results = []
    trained_models = {}

    for model_name, pipeline in model_pipelines.items():
        print(f"Training {model_name}...")
        pipeline.fit(x_train, y_train)
        metrics = evaluate_model(pipeline, x_test, y_test)
        metrics["model"] = model_name
        results.append(metrics)
        trained_models[model_name] = pipeline
        save_confusion_matrix(model_name, pipeline, x_test, y_test)

    results_df = pd.DataFrame(results)
    results_df = results_df[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    results_df = results_df.sort_values(by=["f1_score", "roc_auc"], ascending=False)
    results_df.to_csv(ASSETS_DIR / "model_comparison_metrics.csv", index=False)

    best_model_name = results_df.iloc[0]["model"]
    best_pipeline = trained_models[best_model_name]
    selected_features = get_selected_feature_names(best_pipeline)

    with open(ASSETS_DIR / "selected_features.txt", "w", encoding="utf-8") as file:
        for feature in selected_features:
            file.write(f"{feature}\n")

    model_bundle = {
        "model_name": best_model_name,
        "pipeline": best_pipeline,
        "input_columns": x.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "selected_features": selected_features,
        "metrics": results_df.to_dict(orient="records"),
    }

    joblib.dump(model_bundle, MODEL_DIR / "churn_model.joblib")

    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    print(f"\nBest model: {best_model_name}")
    print(f"Saved model to: {MODEL_DIR / 'churn_model.joblib'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a customer churn prediction model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the Telco Customer Churn CSV file.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_compare(args.data)