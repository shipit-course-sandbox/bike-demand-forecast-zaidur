"""Python vs JavaScript parity: web/predict.js must give the same forecasts as scikit-learn.

Trains a model on every feature group, exports it exactly like src/export_model.py does, then runs
web/predict.js with Node on the same hours and compares the features and the forecasts.
Needs Node.js (preinstalled on GitHub's ubuntu-latest runners).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from src.export_model import model_to_dict
from src.features import GROUPS, features_of, read_rows
from src.predict import typical_conditions
from src.train import split_by_time, train_model
from tests.test_features import an_hour
from tests.test_model import DATA_PATH, MODEL

ROOT = Path(__file__).resolve().parent.parent
PREDICT_JS = (ROOT / "web" / "predict.js").as_uri()
TOLERANCE = 1e-6  # relative

EDGE_CASES = [
    an_hour(hour=0),                                  # midnight
    an_hour(hour=23, working_day=0, weekday=6),       # 11 pm on a Saturday
    an_hour(holiday=1, working_day=0),                # a holiday on a weekday
    an_hour(weather=4, temp_c=8.0, wind=45.0),        # a storm
    an_hour(temp_c=-12.0, month=1, humidity=100),     # very cold
    an_hour(temp_c=41.0, month=8, humidity=10),       # very hot
]

NODE_SCRIPT = """
import { readFileSync } from "node:fs";
import { featuresOf, predict, prepareModel } from "%s";
const model = prepareModel(JSON.parse(readFileSync(process.argv[1], "utf8")));
const hours = JSON.parse(readFileSync(process.argv[2], "utf8"));
console.log(JSON.stringify(hours.map((h) => ({ bikes: predict(model, h), features: featuresOf(h, model.groups) }))));
"""


def find_node():
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI"):
            pytest.fail("Node.js is required for the parity test in CI")
        pytest.skip("Node.js not installed; parity test skipped locally")
    return node


def test_python_and_javascript_agree(tmp_path):
    node = find_node()
    groups = list(GROUPS)
    train_rows, test_rows = split_by_time(read_rows(DATA_PATH), 0.25)
    model = train_model(train_rows, groups, MODEL)

    samples = test_rows[:50] + EDGE_CASES
    model_path = tmp_path / "model.json"
    hours_path = tmp_path / "hours.json"
    model_path.write_text(json.dumps(model_to_dict(model, "parity-test", typical_conditions(train_rows))),
                          encoding="utf-8")
    hours_path.write_text(json.dumps(samples), encoding="utf-8")

    result = subprocess.run(
        [node, "--input-type=module", "-e", NODE_SCRIPT % PREDICT_JS, str(model_path), str(hours_path)],
        capture_output=True, text=True,
    )
    errors = [line for line in result.stderr.splitlines() if line.startswith("Error")]
    assert result.returncode == 0, f"web/predict.js failed: {errors[0] if errors else result.stderr}"
    js = json.loads(result.stdout)
    py_bikes = model.predict(samples)

    for hour, js_row, py in zip(samples, js, py_bikes):
        assert js_row["features"] == features_of(hour, groups), f"Features disagree on {hour['datetime']}"
        assert abs(js_row["bikes"] - py) <= TOLERANCE * py, (
            f"Python {py:.9f} vs JS {js_row['bikes']:.9f} bikes on {hour['datetime']}")
