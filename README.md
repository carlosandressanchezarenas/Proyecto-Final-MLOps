# Incident SLA Prediction - MLOps Pipeline

# Descripción
Se crea y ejecuta un pipeline completo con despliegue de modelo tipo batch, para evaluar y predcir si el sistema cumplirá con la tasa de cumplimiento de incidentes o tickets generados de una empresa de telecomunicaciones

---

# Objetivo
Predecir si un incidente cumplirá el SLA `made_sla`


# Problema
El dataset presenta un fuerte desbalance:
- 93% cumple SLA
- 7% incumple SLA

Se prioriza la detección de los incumplimientos


# Modelos evaluados
- RandomForest
- Logistic Regression
- Gradient Boosting


# Selección del modelo
Se seleccionó RandomForest debido a su mejor desempeño en:
- Recall clase 0 (≈ 0.79)

Esto permite detectar la mayoría de los incumplimientos SLA


# Arquitectura del sistema

# Entrenamiento
- Preprocesamiento de datos
- Selección de variables
- Entrenamiento de modelos
- Registro en MLflow

# Experiment Tracking
- MLflow para:
  - métricas
  - parámetros
  - artefactos
  - versionado de modelos

# Orquestación
- Prefect para:
  - automatizar pipeline
  - estructurar tareas
  - ejecución reproducible

# Deploy (Batch)
- Carga del modelo desde MLflow
- Predicción sobre nuevos datos
- Guardado de resultados en parquet

# Ejecución

# Entrenamiento
uv run python src/pipelines/training_pipeline.py

# Modelo UI
uv run mlflow ui

# Prefect UI
uv run prefect server start

# Batch
uv run python src/pipelines/batch_inference.py

# Output
data/predictions/predictions.parquet