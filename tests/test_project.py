import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from metrics import from_counts  # noqa: E402
from train import SAMPLE, TARGET, evaluate  # noqa: E402

MATRICES = json.loads((ROOT / "data/weka_confusion_matrices.json").read_text("utf-8"))


@pytest.mark.parametrize(
    "model, accuracy, precision, recall, f1",
    [("J48", 0.965775, 0.979, 0.316, 0.478), ("NaiveBayes", 0.966787, 0.975, 0.338, 0.502)],
)
def test_metrics_match_weka_output(model, accuracy, precision, recall, f1):
    r = from_counts(**MATRICES["full_dataset"][model])
    assert r["accuracy"] == pytest.approx(accuracy, abs=1e-6)
    assert r["precision"] == pytest.approx(precision, abs=6e-4)
    assert r["recall"] == pytest.approx(recall, abs=6e-4)
    assert r["f1"] == pytest.approx(f1, abs=6e-4)


def test_sample_has_12_normal_and_8_malicious():
    labels = pd.read_csv(SAMPLE)[TARGET]
    assert (labels == 0).sum() == 12 and (labels == 1).sum() == 8


def test_pipeline_handles_text_missing_values_and_groups():
    rng = np.random.default_rng(0)
    employees = np.repeat(np.arange(60), 5)
    label = (employees % 6 == 0).astype(int)
    frame = pd.DataFrame(
        {
            "employee_id": employees,
            "department": rng.choice(["IT", "HR"], 300),
            "files": label * 10 + rng.normal(size=300),
            TARGET: label,
        }
    )
    frame.loc[3, "files"] = np.nan
    frame.loc[4, "department"] = np.nan
    results = evaluate(frame, group="employee_id")
    assert results["DecisionTree"]["recall"] > 0.9
    assert results["always_normal"]["recall"] == 0
