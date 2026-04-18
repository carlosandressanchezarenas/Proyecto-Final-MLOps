import pandas as pd
from pathlib import Path


def load_data(path):
    print("Loading data...")
    df = pd.read_csv(path)
    return df


def preprocess_data(df):
    print("Preprocessing data...")

    # eliminar duplicados
    df = df.drop_duplicates()

    # eliminar filas sin target
    df = df.dropna(subset=["made_sla"])

    # convertir target a binario
    df["made_sla"] = df["made_sla"].astype(int)

    # eliminar columnas con demasiados nulos (ejemplo)
    threshold = len(df) * 0.7
    df = df.dropna(axis=1, thresh=threshold)

    print(f"Shape after preprocessing: {df.shape}")

    return df


def save_data(df, path):
    print("Saving processed data...")
    df.to_parquet(path, index=False)


if __name__ == "__main__":

    raw_path = "data/raw/incident_event_log.csv"
    processed_path = "data/processed/incident_data.parquet"

    df = load_data(raw_path)

    df = preprocess_data(df)

    save_data(df, processed_path)

    print("Preprocessing completed successfully")