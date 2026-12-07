# MLflow experiment logging: from your laptop to mlflow.quantumstreetai.com

`train.py` is a small, complete example of how we log experiments: parameters,
metrics, the model, and the exact git commit that produced them. Learn it locally
first, then switch to the company server. **Only your settings file changes. The code does not.**

| File | What it does |
|---|---|
| `setup_mlflow.py` | One-time setup. Writes your private `~/.mlflow/settings.ini` (server URL, experiment name, login) and tests the connection. |
| `train.py` | Example training script. Reads the settings file and logs one run to MLflow. Copy this pattern into your own projects. |
| `requirements.txt` | Python packages needed. |

## 0. Install (once)

Use Python 3.10 – 3.13.

```bash
git clone <this repo> && cd ML-flow
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Stage 1: Log locally (learn without affecting anyone else)

1. Start an MLflow server on your laptop. Keep this terminal open:
   ```bash
   mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
   ```
2. In a second terminal (with the venv activated), point your settings at it:
   ```bash
   python setup_mlflow.py local
   ```
3. Run the example and open <http://127.0.0.1:5000> to see your run:
   ```bash
   python train.py
   ```

Experiment freely: change `n_estimators`, add `mlflow.log_param` and `mlflow.log_metric` calls, and run again.
Everything stays in `mlflow.db` and `mlartifacts/` on your laptop. Git ignores both.

## Stage 2: Log to the company server

1. Ask the MLflow admin for a username and password, if the server requires a login.
2. Switch your settings to the company server:
   ```bash
   python setup_mlflow.py remote
   ```
3. Run the same script. Your run now appears at <https://mlflow.quantumstreetai.com>:
   ```bash
   python train.py
   ```

To go back to local, run `python setup_mlflow.py local`.

## Rules `train.py` enforces (and why)

- **Commit before you run.** The script refuses to run while there are uncommitted changes, and it tags each run
  with the commit hash. Every logged result can be traced back to the exact code that produced it.
  If you see "Uncommitted changes found", run `git add . && git commit -m "..."` first.
- **Never put credentials in code.** The server URL and your login live only in `~/.mlflow/settings.ini`,
  outside the repo. On Mac/Linux the script also checks that only you can read that file (`chmod 600`).

## What `train.py` logs (a tour of everything MLflow can record)

| Kind | Call | Where to find it in the UI |
|---|---|---|
| Tags | `set_tag`, `set_tags` | Run → Overview → Tags |
| Datasets | `log_input(mlflow.data.from_pandas(...))` | Run → Overview → Datasets used |
| Parameters | `log_param`, `log_params` | Run → Overview → Parameters |
| Metrics (single value) | `log_metric`, `log_metrics` | Run → Overview → Metrics |
| Metrics per step or epoch | `log_metric(..., step=n)` | Run → Model metrics (line charts) |
| System metrics (CPU, RAM, disk) | `start_run(log_system_metrics=True)` | Run → System metrics |
| Plots | `log_figure` | Artifacts → `plots/` |
| Images | `log_image` | Artifacts → `images/` |
| Text | `log_text` | Artifacts → `reports/` |
| JSON or YAML | `log_dict` | Artifacts → `config/` |
| Tables | `log_table` | Artifacts → `tables/` |
| Any file or folder | `log_artifact`, `log_artifacts` | Artifacts → `files/` |
| Model with signature and example input | `mlflow.sklearn.log_model` | Logged models, Artifacts → `model` |
| Child runs (e.g. a hyperparameter sweep) | `start_run(nested=True)` | Nested under the parent in the runs list |

## Using this in your own project

Copy sections 1–2 of `train.py` (the git check and the settings loading) to the top of your script.
Then wrap your training in `with mlflow.start_run(): ...` and log what matters:

```python
mlflow.log_param("learning_rate", lr)          # inputs / hyperparameters
mlflow.log_metric("val_loss", loss, step=epoch) # results, optionally per step
mlflow.log_artifact("confusion_matrix.png")     # any file
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Settings file not found` | Run `python setup_mlflow.py local` (or `remote`). |
| `Could not reach the server` (local) | The `mlflow server ...` terminal from Stage 1 isn't running. |
| `Could not reach the server` (remote) | Check your internet or VPN, then re-run `setup_mlflow.py remote` and re-enter your login. |
| `not a git repository` | Run inside a git clone, or `git init && git add . && git commit -m init`. |
| Windows: `DLL load failed ... Application Control policy has blocked this file`, or `mlflow` gives "Permission denied" | Windows Smart App Control is blocking files from pip packages. Turn it off (Windows Security → App & browser control → Smart App Control) or ask IT. The setup can't work around it. |
