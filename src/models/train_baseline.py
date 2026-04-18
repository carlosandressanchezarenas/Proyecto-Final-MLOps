import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import classification_report


def load_data(path):
    print("Loading processed data...")
    return pd.read_parquet(path)


def preprocess_features(df):
    print("Preparing features...")

    # Target
    y = df["made_sla"]

    # Eliminar columnas irrelevantes o con alta cardinalidad
    drop_cols = [
    "made_sla",
    "number",
    "opened_at",
    "resolved_at",
    "closed_at",
    "caller_id",
    "assigned_to",

    # columnas que podrían ser fugas de información o no útiles para el modelo
    "incident_state",
    "active",
    "reopen_count"
]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    # identificar numéricas y categóricas
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = df.select_dtypes(include=["object"]).columns

    print(f"Numerical cols: {len(num_cols)}")
    print(f"Categorical cols (before filter): {len(cat_cols)}")

    # filtrar columnas categóricas con alta cardinalidad
    safe_cat_cols = []

    for col in cat_cols:
        unique_vals = df[col].nunique()

        if unique_vals <= 10: 
            safe_cat_cols.append(col)
        else:
            print(f"Dropping high-cardinality column: {col} ({unique_vals} unique)")

    print(f"Categorical cols (after filter): {len(safe_cat_cols)}")

    # construir X solo con columnas seguras
    X = df[list(num_cols) + safe_cat_cols]

    # encoding SOLO de columnas seguras
    X = pd.get_dummies(X, columns=safe_cat_cols, drop_first=True)

    print(f"Final shape after encoding: {X.shape}")

    return X, y


def train_model(X, y):
    print("Training model...")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

    model.fit(X_train, y_train)

    preds = model.predict(X_val)

    acc = accuracy_score(y_val, preds)
    f1 = f1_score(y_val, preds)
    print(classification_report(y_val, preds))

    print(f"Accuracy: {acc}")
    print(f"F1 Score: {f1}")

    return model


if __name__ == "__main__":

    df = load_data("data/processed/incident_data.parquet")

    X, y = preprocess_features(df)

    model = train_model(X, y)

    print("Training completed successfully")
    print(y.value_counts(normalize=True))
    