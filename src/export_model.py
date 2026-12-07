"""Export the trained model to model.json for the web app (web/predict.js).

model.json holds everything JavaScript needs to reproduce the Python forecast: the feature groups and
feature names, how each feature was scaled (mean and spread), the Poisson-regression coefficients and
intercept, the values the app assumes for inputs it doesn't ask for (src/predict.py), plus the model version and its
test metrics (shown in the app footer).

Run from the repository root, after training and evaluating:
    python -m src.export_model                     # writes model.json
    python -m src.export_model --out web/model.json --version v1.0
"""

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib

from src.evaluate import METRICS_PATH
from src.features import features_of, read_rows
from src.predict import typical_conditions
from src.train import MODEL_PATH, load_config, split_by_time

FORMAT = 1  # bump if the structure of model.json changes


def git_version():
    """e.g. 'v1.0' on a tag, 'v1.0-3-gabc1234' after it, or a short SHA if no tags exist."""
    try:
        return subprocess.run(
            ["git", "describe", "--tags", "--always"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "dev"


def model_to_dict(model, version, defaults, metrics=None):
    groups = model.named_steps["features"].kw_args["groups"]
    # Any hour will do here: only the feature names are used.
    example = {"hour": 0, "working_day": 0, "month": 1, "weather": 1, "temp_c": 0.0, "holiday": 0, **defaults}
    scaler = model.named_steps["scale"]
    poisson = model.named_steps["poisson"]
    return {
        "format": FORMAT,
        "version": version,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "groups": list(groups),
        "names": list(features_of(example, groups)),  # names[i], mean[i], scale[i] and coef[i] line up
        # Python floats are written with full precision, so JS gets the exact same numbers.
        "mean": [float(x) for x in scaler.mean_],
        "scale": [float(x) for x in scaler.scale_],
        "coef": [float(x) for x in poisson.coef_],
        "intercept": float(poisson.intercept_),
        "defaults": defaults,
        "metrics": metrics or {},
    }


def main():
    parser = argparse.ArgumentParser(description="Export model.json for the web app.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", default="model.json")
    parser.add_argument("--version", default=os.environ.get("MODEL_VERSION") or None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_rows, _ = split_by_time(read_rows(cfg["data"]["path"]), cfg["data"]["test_share"])
    model = joblib.load(MODEL_PATH)
    metrics = None
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    data = model_to_dict(model, args.version or git_version(), typical_conditions(train_rows), metrics)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out} (version {data['version']}, {len(data['coef'])} features, "
          f"{out.stat().st_size / 1e3:.1f} kB)")


if __name__ == "__main__":
    main()
