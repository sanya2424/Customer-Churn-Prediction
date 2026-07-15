# Customer Churn Prediction

This is a beginner-friendly fourth-year B.Tech CSE machine learning project using Python and the Telco Customer Churn dataset.

The project loads and cleans the dataset, handles missing values, performs EDA, encodes categorical features, scales numeric features where required, performs feature selection, trains multiple ML models, evaluates them, saves the best model with Joblib, and provides a Streamlit app for live churn prediction.

## Project Structure

```text
customer-churn-prediction-project/
|-- assets/
|   |-- churn_distribution.png
|   |-- churn_by_contract.png
|   |-- tenure_distribution.png
|   |-- monthly_charges_boxplot.png
|   |-- confusion_matrix_*.png
|   |-- model_comparison_metrics.csv
|   `-- selected_features.txt
|-- data/
|   `-- churn_prediction.csv
|-- model/
|   `-- churn_model.joblib
|-- src/
|   |-- app.py
|   `-- train_model.py
|-- requirements.txt
`-- README.md
```

## Dataset Setup

Place the Telco Customer Churn CSV inside the `data` folder and name it:

```text
data/churn_prediction.csv
```

If your file is currently named `churn Prediction.csv`, copy it into the `data` folder and rename it to `churn_prediction.csv`.

The expected target column is:

```text
Churn
```

The script also supports a custom dataset path:

```bash
python src/train_model.py --data "path/to/your/churn Prediction.csv"
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Models

Run:

```bash
python src/train_model.py
```

The script trains and compares:

- Logistic Regression
- Decision Tree
- Random Forest

It evaluates each model using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- ROC-AUC

The best model is selected using F1-score first, then ROC-AUC as a tie-breaker. This is useful for churn prediction because recall and precision matter more than accuracy alone when classes are imbalanced.

After training, the best model is saved at:

```text
model/churn_model.joblib
```

## Run the Streamlit App

After training, start the web app:

```bash
streamlit run src/app.py
```

The app lets users enter customer details and shows:

- Churn prediction: `Likely to Churn` or `Not Likely to Churn`
- Churn probability percentage

## Viva Explanation

Important points to explain:

- `TotalCharges` is converted to numeric because blank values may appear as strings.
- Missing numeric values are filled using the median.
- Missing categorical values are filled using the most frequent category.
- Categorical columns are converted into numeric columns using One-Hot Encoding.
- Logistic Regression uses scaled numeric features because it is distance/gradient sensitive.
- Decision Tree and Random Forest do not strictly require scaling, but they still use the same clean preprocessing workflow.
- `SelectKBest` is used for feature selection after preprocessing.
- The model is saved with Joblib so the Streamlit app can reuse it without retraining.