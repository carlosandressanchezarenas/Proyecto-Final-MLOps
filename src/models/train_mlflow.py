import pandas as pd
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)



# Carga de datos

def load_data(path):
    print("Loading data...")
    return pd.read_parquet(path)


# Preprocesamiento

def preprocess_features(df):
    print("Preprocessing features...")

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

    print(f"Final shape: {X.shape}")

    return X, y


# Artifacts

def log_artifacts(y_val, preds, X):

    # Classification report
    report = classification_report(y_val, preds)
    mlflow.log_text(report, "classification_report.txt")

    # Features usadas
    mlflow.log_text(str(list(X.columns)), "features.txt")

    # Confusion matrix
    cm = confusion_matrix(y_val, preds)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig("confusion_matrix.png")
    mlflow.log_artifact("confusion_matrix.png")
    plt.close()


# Training y logging

def train_and_log_model(model, name, X_train, X_val, y_train, y_val):

    with mlflow.start_run(run_name=name):

        print(f"\n Training {name}")

        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        # métricas generales
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds)

        # métricas importantes (clase 0)
        recall_0 = recall_score(y_val, preds, pos_label=0)
        precision_0 = precision_score(y_val, preds, pos_label=0)

        # logging
        mlflow.log_param("model", name)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("recall_class_0", recall_0)
        mlflow.log_metric("precision_class_0", precision_0)

        mlflow.sklearn.log_model(model, name)

        log_artifacts(y_val, preds, X_val)

        print(classification_report(y_val, preds))


# Main

if __name__ == "__main__":

    df = load_data("data/processed/incident_data.parquet")

    X, y = preprocess_features(df)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        "GradientBoosting": GradientBoostingClassifier()
    }

    for name, model in models.items():
        train_and_log_model(model, name, X_train, X_val, y_train, y_val)