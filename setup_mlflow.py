"""
One-time setup: writes your private MLflow settings file (~/.mlflow/settings.ini)
that train.py reads, then checks that the tracking server is reachable.

    python setup_mlflow.py local     # Stage 1: log to an MLflow server on your own laptop
    python setup_mlflow.py remote    # Stage 2: log to https://mlflow.quantumstreetai.com

Run it again any time to switch between local and remote.
"""
import argparse
import configparser
import getpass
import os
import sys
from pathlib import Path

SETTINGS_FILE = Path.home() / ".mlflow" / "settings.ini"
TRACKING_URIS = {
    "local": "http://127.0.0.1:5000",
    "remote": "https://mlflow.quantumstreetai.com",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", choices=TRACKING_URIS, help="where to log experiments")
    parser.add_argument("--experiment", help="experiment name (asked interactively if omitted)")
    args = parser.parse_args()

    tracking_uri = TRACKING_URIS[args.target]
    default_exp = f"{getpass.getuser()}-sandbox"
    experiment = args.experiment or input(f"Experiment name [{default_exp}]: ").strip() or default_exp

    settings = configparser.RawConfigParser()
    settings["mlflow"] = {"tracking_uri": tracking_uri, "experiment_name": experiment}

    if args.target == "remote":
        print("Enter the MLflow login you received from the admin (leave blank if the server has no login).")
        username = input("Username: ").strip()
        if username:
            settings["mlflow"]["username"] = username
            settings["mlflow"]["password"] = getpass.getpass("Password (hidden): ")

    # Write the file so that only you can read it (it may hold your password).
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS_FILE, "w") as f:
        settings.write(f)
    if os.name != "nt":  # On Windows your home folder is already private to you.
        SETTINGS_FILE.parent.chmod(0o700)
        SETTINGS_FILE.chmod(0o600)
    print(f"\nSaved {SETTINGS_FILE}\n  tracking_uri    = {tracking_uri}\n  experiment_name = {experiment}")

    check_connection(tracking_uri, settings["mlflow"])


def check_connection(tracking_uri, cfg):
    try:
        import mlflow
    except ImportError:
        sys.exit("\nmlflow is not installed. Run: pip install -r requirements.txt")

    if cfg.get("username"):
        os.environ["MLFLOW_TRACKING_USERNAME"] = cfg["username"]
        os.environ["MLFLOW_TRACKING_PASSWORD"] = cfg["password"]
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")  # fail fast instead of retrying

    print(f"\nChecking connection to {tracking_uri} ...")
    try:
        mlflow.MlflowClient(tracking_uri).search_experiments(max_results=1)
    except Exception as e:
        print(f"Could not reach the server: {type(e).__name__}: {str(e)[:300]}")
        if tracking_uri.startswith("http://127.0.0.1"):
            print("Is the local server running? In another terminal run:\n"
                  "  mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000")
        else:
            print("Check your internet/VPN and your username/password, then run this script again.")
        sys.exit(1)
    print("Connected. You can now run: python train.py")


if __name__ == "__main__":
    main()
