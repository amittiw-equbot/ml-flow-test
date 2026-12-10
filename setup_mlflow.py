"""
One-time setup: connects your laptop to the company MLflow server.

    python setup_mlflow.py

It asks for an experiment name and your MLflow login, saves them in a private settings file
(~/.mlflow/settings.ini, outside the repo, never committed), and checks that you can log in.
train.py and mlflow_use_cases.py read that file. Run it again to change experiment or login.
"""
import argparse
import configparser
import getpass
import os
import sys
from pathlib import Path

SETTINGS_FILE = Path.home() / ".mlflow" / "settings.ini"
SERVER_URL = "https://mlflow.quantumstreetai.com"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", help="experiment name (asked if omitted)")
    parser.add_argument("--url", default=SERVER_URL, help=f"MLflow server (default: {SERVER_URL})")
    args = parser.parse_args()

    default_exp = f"{getpass.getuser()}-sandbox"
    experiment = args.experiment or input(f"Experiment name [{default_exp}]: ").strip() or default_exp

    settings = configparser.RawConfigParser()
    settings["mlflow"] = {"tracking_uri": args.url, "experiment_name": experiment}
    print("Enter the MLflow login you received from the admin.")
    username = input("Username: ").strip()
    if username:
        settings["mlflow"]["username"] = username
        settings["mlflow"]["password"] = getpass.getpass("Password (hidden): ")

    check_connection(args.url, settings["mlflow"])

    # Save only after the login works, so that only you can read it (it holds your password).
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS_FILE, "w") as f:
        settings.write(f)
    if os.name != "nt":  # On Windows your home folder is already private to you.
        SETTINGS_FILE.parent.chmod(0o700)
        SETTINGS_FILE.chmod(0o600)
    print(f"Saved {SETTINGS_FILE}\n  tracking_uri    = {args.url}\n  experiment_name = {experiment}")
    print("You can now run: python train.py")


def check_connection(url, cfg):
    try:
        import mlflow
    except ImportError:
        sys.exit("mlflow is not installed. Run: pip install -r requirements.txt")

    if cfg.get("username"):
        os.environ["MLFLOW_TRACKING_USERNAME"] = cfg["username"]
        os.environ["MLFLOW_TRACKING_PASSWORD"] = cfg["password"]
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")  # fail fast instead of retrying

    print(f"Checking login to {url} ...")
    try:
        mlflow.MlflowClient(url).search_experiments(max_results=1)
    except Exception as e:  # noqa: BLE001
        print(f"Could not connect: {type(e).__name__}: {str(e)[:300]}")
        sys.exit("Nothing was saved. Check your internet/VPN and your username/password, then run this again.")
    print("Connected.")


if __name__ == "__main__":
    main()
