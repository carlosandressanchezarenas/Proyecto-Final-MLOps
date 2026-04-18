from prefect import flow, task
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


# Tasks

@task
def load_data(path):
    print("Loading data...")
    return pd.read_parquet(path)


@task
def preprocess(df):
    print("Preprocessing...")

    y = df["made_sla"]

    drop_cols = [
        "made_sla",
        "number",
        "opened_at",
        "resolved_at",
        "closed_at",
        "caller_id",
        "assigned_to",
        "incident_state",
        "active",
        "reopen_count"
    ]

    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = df.select_dtypes(include=["object"]).columns

    safe_cat_cols = [col for col in cat_cols if df[col].nunique() <= 10]

    X = df[list(num_cols) + safe_cat_cols]
    X = pd.get_dummies(X, columns=safe_cat_cols, drop_first=True)

    return X, y


@task
def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42)


@task
def train_model(X_train, X_val, y_train, y_val):

    with mlflow.start_run(run_name="RandomForest_prefect"):

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        )

        model.fit(X_train, y_train)

        preds = model.predict(X_val)

        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        mlflow.sklearn.log_model(model, "RandomForest")

        print(f"Accuracy: {acc}")
        print(f"F1: {f1}")



# Flow

@flow(name="training-pipeline")
def training_pipeline():

    df = load_data("data/processed/incident_data.parquet")

    X, y = preprocess(df)

    X_train, X_val, y_train, y_val = split_data(X, y)

    train_model(X_train, X_val, y_train, y_val)


# Run

if __name__ == "__main__":
    training_pipeline()