import configparser
import os
import stat
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles can't print MLflow's emoji otherwise

# ---- 1. Git check: block the run if there are uncommitted changes ----
repo_dir = os.path.dirname(os.path.abspath(__file__))
changes = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_dir, text=True).strip()
if changes:
    sys.exit("Uncommitted changes found. Commit them first:\n" + changes)
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()

# ---- 2. Read MLflow settings from a private file (only you can read it) ----
SETTINGS_FILE = Path.home() / ".mlflow" / "settings.ini"

if not SETTINGS_FILE.is_file():
    sys.exit(f"Settings file not found: {SETTINGS_FILE}\nCreate it with: python setup_mlflow.py")
# (Skipped on Windows, where file modes don't apply and the home folder is private by default.)
if os.name != "nt" and SETTINGS_FILE.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
    sys.exit(f"{SETTINGS_FILE} can be read by other users. Fix with: chmod 600 {SETTINGS_FILE}")

settings = configparser.RawConfigParser()
settings.read(SETTINGS_FILE)
tracking_uri = settings.get("mlflow", "tracking_uri", fallback="").strip()
experiment_name = settings.get("mlflow", "experiment_name", fallback="").strip()
if not tracking_uri or not experiment_name:
    sys.exit(f"tracking_uri and experiment_name must both be set in {SETTINGS_FILE}")
# Optional login for the shared server (MLflow reads these environment variables)
if settings.get("mlflow", "username", fallback=""):
    os.environ["MLFLOW_TRACKING_USERNAME"] = settings.get("mlflow", "username")
    os.environ["MLFLOW_TRACKING_PASSWORD"] = settings.get("mlflow", "password", fallback="")

# ---- 3. Training + logging: a tour of everything you can record in MLflow ----
# Each block below shows one kind of thing MLflow can log, and where it appears in the UI.
import tempfile

import matplotlib

matplotlib.use("Agg")  # draw plots without opening a window
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment(experiment_name)

data = load_iris(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
params = {"n_estimators": 50, "max_depth": 5, "random_state": 42}

# log_system_metrics=True records CPU / memory / disk / network usage every few seconds ("System metrics" tab)
with mlflow.start_run(run_name="full-logging-demo", log_system_metrics=True,
                      description="Example run showing every kind of thing MLflow can log.") as run:

    # -- TAGS: searchable labels for the run (Overview > Tags) --
    mlflow.set_tag("mlflow.source.git.commit", commit)  # links the run to the exact code
    mlflow.set_tags({"model_type": "random_forest", "dataset": "iris", "stage": "demo"})

    # -- DATASETS: which data was used, with its schema and a hash (Overview > Datasets used) --
    mlflow.log_input(mlflow.data.from_pandas(X_train.assign(target=y_train), name="iris-train", targets="target"),
                     context="training")
    mlflow.log_input(mlflow.data.from_pandas(X_test.assign(target=y_test), name="iris-test", targets="target"),
                     context="testing")

    # -- PARAMETERS: inputs and hyperparameters, one value each (Overview > Parameters) --
    mlflow.log_params(params)                 # many at once
    mlflow.log_param("test_size", 0.2)        # or one at a time

    # -- METRICS WITH STEPS: a value per step/epoch, drawn as a line chart (Model metrics tab) --
    model = RandomForestClassifier(**params, warm_start=True)
    for n_trees in range(10, params["n_estimators"] + 1, 10):
        model.set_params(n_estimators=n_trees)
        model.fit(X_train, y_train)  # warm_start adds 10 trees each time, like one training epoch
        mlflow.log_metric("test_accuracy_by_trees", accuracy_score(y_test, model.predict(X_test)), step=n_trees)

    # -- FINAL METRICS: one number each (Overview > Metrics; compare across runs) --
    y_pred, y_proba = model.predict(X_test), model.predict_proba(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "precision_macro": precision_score(y_test, y_pred, average="macro"),
        "recall_macro": recall_score(y_test, y_pred, average="macro"),
        "log_loss": log_loss(y_test, y_proba),
    }
    mlflow.log_metrics(metrics)

    # Everything below is an ARTIFACT: a file stored with the run (Artifacts tab).
    # The second argument is the path/folder inside the run's artifacts.

    # -- PLOTS: any matplotlib (or plotly) figure --
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=data.target_names, ax=ax)
    mlflow.log_figure(fig, "plots/confusion_matrix.png")
    plt.close(fig)

    fig, ax = plt.subplots()
    pd.Series(model.feature_importances_, index=X.columns).sort_values().plot.barh(ax=ax, title="Feature importance")
    fig.tight_layout()
    mlflow.log_figure(fig, "plots/feature_importance.png")
    plt.close(fig)

    # -- IMAGES: a numpy array or PIL image (here: the confusion matrix as a heat map, scaled up) --
    cm = confusion_matrix(y_test, y_pred)
    heatmap = (255 * cm / cm.max()).astype(np.uint8)
    mlflow.log_image(np.kron(heatmap, np.ones((50, 50), dtype=np.uint8)), "images/confusion_matrix_raw.png")

    # -- TEXT: reports, notes, logs --
    mlflow.log_text(classification_report(y_test, y_pred, target_names=data.target_names), "reports/classification_report.txt")

    # -- DICTIONARIES: saved as JSON or YAML depending on the file extension --
    mlflow.log_dict({"params": params, "metrics": metrics}, "config/run_summary.json")
    mlflow.log_dict({"features": list(X.columns), "classes": list(data.target_names)}, "config/schema.yaml")

    # -- TABLES: a DataFrame you can view and compare in the UI (also on the experiment's "Evaluation" view) --
    predictions = X_test.assign(true_label=y_test.values, predicted_label=y_pred, confidence=y_proba.max(axis=1))
    mlflow.log_table(predictions, "tables/predictions.json")

    # -- ANY FILE or WHOLE FOLDER from disk (CSV, pickles, HTML reports, checkpoints...) --
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "test_predictions.csv")
        predictions.to_csv(csv_path, index=False)
        mlflow.log_artifact(csv_path, "files")                    # one file

        os.makedirs(os.path.join(tmp, "extra"))
        X_train.describe().to_csv(os.path.join(tmp, "extra", "train_stats.csv"))
        X_test.describe().to_csv(os.path.join(tmp, "extra", "test_stats.csv"))
        mlflow.log_artifacts(os.path.join(tmp, "extra"), "files/data_stats")  # a whole folder

    # -- MODEL: the trained model plus its input/output schema and an example input,
    #    so anyone can reload it with mlflow.sklearn.load_model(...) ("Logged models" tab) --
    signature = infer_signature(X_test, y_pred)
    mlflow.sklearn.log_model(model, name="model", signature=signature, input_example=X_test.head(3),
                             skops_trusted_types=["sklearn.tree._tree.Tree"])
    # To also put it in the Model Registry (versioned, shared), add: registered_model_name="iris-classifier"

    # -- CHILD RUNS: group related runs (e.g. a hyperparameter search) under this one --
    for depth in [2, 3, 4]:
        with mlflow.start_run(run_name=f"max_depth={depth}", nested=True):
            child = RandomForestClassifier(n_estimators=20, max_depth=depth, random_state=42).fit(X_train, y_train)
            mlflow.log_param("max_depth", depth)
            mlflow.log_metric("accuracy", accuracy_score(y_test, child.predict(X_test)))

    print(f"Done! accuracy = {metrics['accuracy']:.3f}")

# Shortcut: mlflow.sklearn.autolog() (or mlflow.autolog()) before training logs params, metrics and the
# model automatically for sklearn, PyTorch, XGBoost, LightGBM, etc. For LLM apps, see mlflow.tracing.
