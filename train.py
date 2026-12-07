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
    sys.exit(f"Settings file not found: {SETTINGS_FILE}\nCreate it with: python setup_mlflow.py local")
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

# ---- 3. Training + logging ----
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment(experiment_name)

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run(run_name="settings-file-run"):
    mlflow.set_tag("mlflow.source.git.commit", commit)

    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    mlflow.log_param("n_estimators", 50)
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])
    print(f"Done! accuracy = {acc:.3f}")
