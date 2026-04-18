from prefect import flow, task
import pandas as pd
import mlflow.pyfunc


# Carga de nuevos datos

@task
def load_new_data(path):
    print("Loading new data...")
    return pd.read_parquet(path)


# Preprocesamiento

@task
def preprocess(df):

    print("Preprocessing new data...")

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

    return X


# Carga de modelo de MLflow

@task
def load_model():

    print("Loading model from MLflow...")

   
    model_uri = "runs:/2d3ab41dbb5544a185d850d58d86797c/RandomForest"

    model = mlflow.pyfunc.load_model(model_uri)

    return model


# Predicciones

@task
def predict(model, X):

    print("Generating predictions...")

    preds = model.predict(X)

    return preds


# Se guardan los resultados

@task
def save_predictions(preds):

    print("Saving predictions...")

    df_preds = pd.DataFrame({"prediction": preds})

    output_path = "data/predictions/predictions.parquet"

    df_preds.to_parquet(output_path, index=False)

    print(f"Saved at {output_path}")


# Flow

@flow(name="batch-inference-pipeline")
def batch_pipeline():

    df = load_new_data("data/processed/incident_data.parquet")

    X = preprocess(df)

    model = load_model()

    preds = predict(model, X)

    save_predictions(preds)


# Run

if __name__ == "__main__":
    batch_pipeline()