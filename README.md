# Logging experiments to mlflow.quantumstreetai.com

This repo sets up your laptop to log every experiment you run to the company MLflow server at
<https://mlflow.quantumstreetai.com>, and shows all the ways to use MLflow, with working examples.

**Easiest: open [`mlflow_onboarding.ipynb`](mlflow_onboarding.ipynb) and run its cells in order.** It does steps 1–3
below in one place: it installs the packages, saves your login, connects, and logs a test run. Then it walks through
every use case and shows how to start logging your own repo (copy the notebook into the repo and run Part 1).

| File | What it does |
|---|---|
| `mlflow_onboarding.ipynb` | Everything in one notebook: setup, the use cases below, and how to log any repo to its own experiment. |
| `setup_mlflow.py` | One-time setup. Saves your experiment name and MLflow login in a private file, `~/.mlflow/settings.ini`, and checks that you can log in. |
| `train.py` | Start here. A complete example run that logs everything MLflow can record: params, metrics, plots, tables, files, datasets, the model and the git commit. |
| `mlflow_use_cases.py` | Next steps: autologging, notebooks, hyperparameter tuning, the Model Registry, automatic evaluation and backtests. See [More use cases](#more-use-cases-mlflow_use_casespy). |
| `requirements.txt` | Python packages needed. |

## 1. Install (once)

Use Python 3.10 to 3.13.

```bash
git clone https://github.com/sandra-equbot/mlflow-test.git && cd mlflow-test
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Connect to the server (once)

Ask the MLflow admin for your username and password, then run:

```bash
python setup_mlflow.py
```

It asks for an **experiment name**: use `yourname-sandbox` while learning, and your project's name for real work.
It saves your settings only after the login works. Run it again any time to switch experiment.

Prefer to fill it in by hand? Copy [`settings.example.ini`](settings.example.ini) to `~/.mlflow/settings.ini`
(on Windows: `C:\Users\<you>\.mlflow\settings.ini`) and fill in the blanks. Keep it outside the repo,
because it holds your password.

## 3. Log your first run

```bash
python train.py
```

Open the link it prints, or go to <https://mlflow.quantumstreetai.com> and find your experiment.
Then try `python mlflow_use_cases.py` and read [More use cases](#more-use-cases-mlflow_use_casespy).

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

## More use cases (`mlflow_use_cases.py`)

```bash
python mlflow_use_cases.py                   # run every section
python mlflow_use_cases.py tuning registry   # or only some
```

| Section | What you learn | Use it when |
|---|---|---|
| `autolog` | `mlflow.autolog()` logs params, metrics and the model with one line | Every time: it's the easiest way to log everything |
| `tuning` | An Optuna search where each trial is a child run; `mlflow.search_runs()` returns runs as a DataFrame | Tuning hyperparameters, or building reports from past runs |
| `registry` | Register a model, version it, mark one version `@champion`, and load it by name from any laptop | A model is good enough for others to use |
| `evaluate` | `mlflow.models.evaluate()`: standard metrics and plots, champion compared with a baseline | Before promoting a model |
| `backtest` | Daily equity and drawdown as time-series metrics, per-year Sharpe, plots, and the strategy saved as a custom model | Backtests and forecasting, or any logic that isn't a single sklearn model |

**In notebooks:** copy the `SETUP` cell from the top of `mlflow_use_cases.py` into your notebook and pass
`tags=TAGS` to every `mlflow.start_run(...)`. Scripts must be committed before they run. In a notebook
it only warns, and tags the run `git_dirty=true`.

## Team conventions

- **Experiments:** one per project, named `project-name`. For personal tests, use `yourname-sandbox`.
- **Run names:** say what changed, e.g. `gbm-lr0.05-depth3`, not `run1`.
- **Always log:** the git commit (automatic with `connect()`), the data period or version as params,
  and the metric you choose models by.
- **Registered models:** named `project-model`. Only move `@champion` after `evaluate` beats the current champion.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Settings file not found` | Run `python setup_mlflow.py`. |
| `Could not connect` / `401` / `403` | Check your internet or VPN, then run `python setup_mlflow.py` again and re-enter your login. |
| `not a git repository` | Run inside a git clone, or `git init && git add . && git commit -m init`. |
| Windows: `DLL load failed ... Application Control policy has blocked this file`, or `mlflow` gives "Permission denied" | Windows Smart App Control is blocking files from pip packages. Turn it off (Windows Security → App & browser control → Smart App Control) or ask IT. The setup can't work around it. |
