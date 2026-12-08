"""
MLflow use cases beyond train.py, one section per use case. Read train.py first.

    python mlflow_use_cases.py                   # run every section
    python mlflow_use_cases.py tuning registry   # run only some

Sections:
  autolog    log params, metrics and the model automatically, with one line
  tuning     hyperparameter search with Optuna (each trial a child run), then find the best with search_runs
  registry   register the best model, mark it @champion, load it back and score new data
  evaluate   automatic metrics and plots with mlflow.models.evaluate, champion vs a baseline
  backtest   time-series / backtest logging, and a custom model (pyfunc) wrapping a trading strategy

In a notebook: copy the SETUP cell to the top of your notebook. In VS Code you can also open this file
and use "Run Cell" on each "# %%" block, then call a section, e.g. autolog_example().
"""
# %% SETUP: connect to MLflow. Copy this cell to the top of any script or notebook.
import configparser
import getpass
import os
import stat
import subprocess
import sys
from pathlib import Path

import mlflow

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles can't print MLflow's emoji


def connect():
    """Point MLflow at the server in ~/.mlflow/settings.ini (made by setup_mlflow.py).

    Returns tags to put on every run, linking it to the exact git commit and its owner.
    Scripts must be committed before they run. Notebooks are almost never committed while you
    work, so there it only warns and tags the run git_dirty=true.
    """
    settings_file = Path.home() / ".mlflow" / "settings.ini"
    if not settings_file.is_file():
        raise SystemExit(f"Settings file not found: {settings_file}\nCreate it with: python setup_mlflow.py")
    if os.name != "nt" and settings_file.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SystemExit(f"{settings_file} can be read by other users. Fix with: chmod 600 {settings_file}")
    settings = configparser.RawConfigParser()
    settings.read(settings_file)
    cfg = settings["mlflow"]
    if cfg.get("username"):
        os.environ["MLFLOW_TRACKING_USERNAME"] = cfg["username"]
        os.environ["MLFLOW_TRACKING_PASSWORD"] = cfg.get("password", "")
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment_name"])

    in_notebook = "ipykernel" in sys.modules
    repo_dir = os.getcwd() if in_notebook else os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
        changes = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_dir, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("Not inside a git repository with a commit. Run: git init && git add . && git commit -m init")
    if changes and not in_notebook:
        raise SystemExit("Uncommitted changes found. Commit them first:\n" + changes)
    if changes:
        print("Note: uncommitted changes. Runs will be tagged git_dirty=true.")
    return {"mlflow.source.git.commit": commit, "git_dirty": str(bool(changes)).lower(), "owner": getpass.getuser()}


TAGS = connect()  # pass tags=TAGS to every mlflow.start_run(...)


def trusted_types(model):
    """Types to allow when MLflow reloads a scikit-learn model saved in the safe 'skops' format.
    Only use this on models you trained yourself."""
    import skops.io
    return skops.io.get_untrusted_types(data=skops.io.dumps(model))


# %% DATA shared by the sections below (a binary classification dataset)
import matplotlib

matplotlib.use("Agg")  # draw plots without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=42, stratify=data.target)


# %% 1. AUTOLOG: the least effort. One line before training logs params, metrics and the model.
def autolog_example():
    from sklearn.ensemble import RandomForestClassifier

    # Works the same for XGBoost, LightGBM, PyTorch Lightning, Keras... (or mlflow.autolog() for all of them)
    mlflow.sklearn.autolog(log_models=False)  # model logged below instead, so it reloads safely
    with mlflow.start_run(run_name="autolog-demo", tags=TAGS):
        model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        model.fit(X_train, y_train)    # -> all hyperparameters + training metrics logged automatically
        model.score(X_test, y_test)    # -> also logged automatically, as a test-set metric
        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=trusted_types(model))
    mlflow.sklearn.autolog(disable=True)  # switch off so the other sections log only what they choose
    print("autolog: done")


# %% 2. TUNING: hyperparameter search. Each trial is a child run under one parent run.
def tuning_example(n_trials=15):
    import optuna
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    with mlflow.start_run(run_name="tuning-optuna", tags=TAGS) as parent:
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 250, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 5),
            }
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True, tags=TAGS):
                model = GradientBoostingClassifier(**params, random_state=42)
                # score on cross-validation of the training set, never on the test set
                cv_auc = cross_val_score(model, X_train, y_train, cv=3, scoring="roc_auc").mean()
                mlflow.log_params(params)
                mlflow.log_metric("cv_roc_auc", cv_auc)
            return cv_auc

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)

        # Retrain the best settings on all training data; report on the untouched test set
        best = GradientBoostingClassifier(**study.best_params, random_state=42).fit(X_train, y_train)
        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_cv_roc_auc", study.best_value)
        mlflow.log_metric("test_roc_auc", roc_auc_score(y_test, best.predict_proba(X_test)[:, 1]))
        model_info = mlflow.sklearn.log_model(best, name="model", input_example=X_test.head(3),
                                              skops_trusted_types=trusted_types(best))

    # SEARCH RUNS: query runs like a database, as a pandas DataFrame (great for reports)
    top = mlflow.search_runs(filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
                             order_by=["metrics.cv_roc_auc DESC"], max_results=5)
    print("tuning: top 5 trials\n", top[["tags.mlflow.runName", "params.n_estimators", "params.learning_rate",
                                         "params.max_depth", "metrics.cv_roc_auc"]].to_string(index=False))
    return model_info.model_uri


# %% 3. MODEL REGISTRY: give a model a name and versions, mark which one is in use, load it by name.
def registry_example(model_uri):
    client = mlflow.MlflowClient()
    name = f"{getpass.getuser()}-breast-cancer-classifier"  # your own name, so demo models don't clash

    version = mlflow.register_model(model_uri, name)  # creates version 1, 2, 3... each time
    client.update_registered_model(name, description="Demo model from mlflow_use_cases.py")
    client.set_model_version_tag(name, version.version, "validated_by", TAGS["owner"])

    # ALIASES: movable labels. Code loads "@champion" and never needs to know the version number.
    # Promote a new model by moving the alias; roll back by moving it back.
    client.set_registered_model_alias(name, "champion", version.version)

    # Anyone with access can now load and use it, from any laptop:
    champion = mlflow.pyfunc.load_model(f"models:/{name}@champion")
    print(f"registry: {name} v{version.version} is @champion; predictions on 5 new rows:",
          champion.predict(X_test.head(5)).tolist())
    # Serve it as a REST API (run in a terminal):
    #   mlflow models serve -m "models:/<name>@champion" -p 5001 --env-manager local
    return f"models:/{name}@champion"


# %% 4. EVALUATE: standard metrics and plots in one call. Compare the champion with a simple baseline.
def evaluate_example(model_uri):
    from sklearn.dummy import DummyClassifier

    eval_data = X_test.assign(label=y_test.values)

    with mlflow.start_run(run_name="evaluate-champion", tags=TAGS):
        result = mlflow.models.evaluate(model_uri, eval_data, targets="label", model_type="classifier")

    with mlflow.start_run(run_name="evaluate-baseline", tags=TAGS):
        baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        info = mlflow.sklearn.log_model(baseline, name="model", skops_trusted_types=trusted_types(baseline))
        base = mlflow.models.evaluate(info.model_uri, eval_data, targets="label", model_type="classifier")

    # Both runs now have accuracy, F1, ROC AUC, confusion matrix, ROC/PR curves... Select them and click Compare.
    for key in ["accuracy_score", "f1_score", "roc_auc"]:
        print(f"evaluate: {key:15s} champion={result.metrics.get(key, float('nan')):.3f}  "
              f"baseline={base.metrics.get(key, float('nan')):.3f}")


# %% 5. BACKTEST: time-series logging, plus a custom model (pyfunc) that wraps a trading strategy.
class MovingAverageStrategy(mlflow.pyfunc.PythonModel):
    """Any Python logic can be an MLflow model: long (1) when the fast average is above the slow one, else flat (0)."""

    def __init__(self, fast_window, slow_window):
        self.fast_window, self.slow_window = fast_window, slow_window

    def predict(self, context, model_input, params=None):
        close = model_input["close"]
        fast, slow = close.rolling(self.fast_window).mean(), close.rolling(self.slow_window).mean()
        return (fast > slow).astype(int).rename("position")


def backtest_example():
    from mlflow.entities import Metric

    # Synthetic daily prices (use your real data here)
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2023-01-02", periods=750)
    prices = pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates))))}, index=dates)
    params = {"fast_window": 20, "slow_window": 60, "cost_bps": 5}

    strategy = MovingAverageStrategy(params["fast_window"], params["slow_window"])
    position = strategy.predict(None, prices)
    asset_ret = prices["close"].pct_change().fillna(0)
    trades = position.diff().abs().fillna(0)
    daily_ret = position.shift(1).fillna(0) * asset_ret - trades * params["cost_bps"] / 1e4  # no look-ahead
    equity = (1 + daily_ret).cumprod()
    drawdown = equity / equity.cummax() - 1

    with mlflow.start_run(run_name="backtest-ma-crossover", tags={**TAGS, "asset": "SYNTHETIC", "strategy": "ma_crossover"}):
        # The data period and settings are params, so you can filter runs by them later
        mlflow.log_params({**params, "start_date": str(dates[0].date()), "end_date": str(dates[-1].date())})
        mlflow.log_input(mlflow.data.from_pandas(prices.reset_index(names="date"), name="synthetic-prices"),
                         context="backtest")

        # TIME SERIES: one point per trading day. step = day number, timestamp = the market date,
        # so the chart can show real dates (choose "Time (wall)" as the x-axis). log_batch sends many at once.
        run_id = mlflow.active_run().info.run_id
        points = [Metric(key, float(value), int(day.timestamp() * 1000), step)
                  for key, series in {"equity": equity, "drawdown": drawdown}.items()
                  for step, (day, value) in enumerate(series.items())]
        client = mlflow.MlflowClient()
        for i in range(0, len(points), 1000):  # at most 1000 metrics per call
            client.log_batch(run_id, metrics=points[i:i + 1000])

        # SUMMARY METRICS, overall and per year
        def sharpe(r):
            return float(np.sqrt(252) * r.mean() / r.std()) if r.std() > 0 else 0.0
        mlflow.log_metrics({
            "total_return": float(equity.iloc[-1] - 1),
            "sharpe": sharpe(daily_ret),
            "max_drawdown": float(drawdown.min()),
            "n_trades": float(trades.sum()),
            "time_in_market": float(position.mean()),
        })
        for year, r in daily_ret.groupby(daily_ret.index.year):
            mlflow.log_metric(f"sharpe_{year}", sharpe(r))

        # PLOTS and TABLES
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=[3, 1])
        ax1.plot(equity, label="strategy")
        ax1.plot((1 + asset_ret).cumprod(), label="buy & hold", alpha=0.7)
        ax1.set_title("Equity curve")
        ax1.legend()
        ax2.fill_between(drawdown.index, drawdown, 0, color="tab:red", alpha=0.4)
        ax2.set_title("Drawdown")
        fig.tight_layout()
        mlflow.log_figure(fig, "plots/equity_curve.png")
        plt.close(fig)
        daily = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": prices["close"].values,
                              "position": position.values, "daily_return": daily_ret.values})
        mlflow.log_table(daily, "tables/daily_positions.json")

        # CUSTOM MODEL: log the strategy itself, so anyone can reload it and get the same signals
        info = mlflow.pyfunc.log_model(name="strategy", python_model=strategy, input_example=prices.head(100))

    reloaded = mlflow.pyfunc.load_model(info.model_uri)
    same = reloaded.predict(prices).equals(position)
    print(f"backtest: sharpe={sharpe(daily_ret):.2f}, max drawdown={drawdown.min():.1%}; reloaded strategy matches: {same}")


# %% RUN: choose sections from the command line (does nothing inside a notebook; call the functions there)
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    sections = ["autolog", "tuning", "registry", "evaluate", "backtest"]
    chosen = sys.argv[1:] or sections
    unknown = set(chosen) - set(sections)
    if unknown:
        sys.exit(f"Unknown section(s): {', '.join(unknown)}. Choose from: {', '.join(sections)}")

    model_uri = None
    if "autolog" in chosen:
        autolog_example()
    if {"tuning", "registry", "evaluate"} & set(chosen):  # registry and evaluate need a tuned model
        model_uri = tuning_example()
    if {"registry", "evaluate"} & set(chosen):
        model_uri = registry_example(model_uri)
    if "evaluate" in chosen:
        evaluate_example(model_uri)
    if "backtest" in chosen:
        backtest_example()
