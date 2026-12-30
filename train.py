"""Train Naive Bayes and a decision tree, and compare them with a baseline.

Default: the 20-row sample with leave-one-out cross-validation.
Own data: python train.py --csv path/to/file.csv [--group employee_id]
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import (
    LeaveOneOut,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from metrics import from_counts

ROOT = Path(__file__).parent
SAMPLE = ROOT / "data/subset20.csv"
TARGET = "is_emp_malicious"
SEED = 42


def build_models(features):
    """One pipeline per model, so preprocessing is fitted on training folds only."""
    numeric = features.select_dtypes("number").columns.tolist()
    text = [c for c in features.columns if c not in numeric]
    classifiers = {
        "always_normal": DummyClassifier(strategy="most_frequent"),
        "NaiveBayes": GaussianNB(),
        "DecisionTree": DecisionTreeClassifier(
            criterion="entropy", min_samples_leaf=2, random_state=SEED
        ),
    }

    def prepare():
        encoder = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=False),
        )
        return ColumnTransformer(
            [("num", SimpleImputer(strategy="median"), numeric), ("cat", encoder, text)]
        )

    return {name: make_pipeline(prepare(), clf) for name, clf in classifiers.items()}


def evaluate(frame, group=None, leave_one_out=False):
    """Cross-validate every model and return metrics for the malicious class."""
    labels = frame[TARGET].astype(int)
    groups = frame[group] if group else None
    features = frame.drop(columns=[TARGET] + ([group] if group else []))
    if leave_one_out:
        folds = LeaveOneOut()
    elif group:
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    else:
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED)

    results = {}
    for name, model in build_models(features).items():
        scores = cross_val_predict(
            model, features, labels, groups=groups, cv=folds, method="predict_proba"
        )[:, 1]
        tn, fp, fn, tp = confusion_matrix(labels, scores > 0.5, labels=[0, 1]).ravel()
        results[name] = from_counts(int(tn), int(fp), int(fn), int(tp))
        results[name]["pr_auc"] = float(average_precision_score(labels, scores))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=SAMPLE)
    parser.add_argument("--group", help="column that must not be split across folds")
    args = parser.parse_args()

    frame = pd.read_csv(args.csv)
    is_sample = args.csv.resolve() == SAMPLE.resolve()
    results = evaluate(frame, args.group, leave_one_out=is_sample)
    print(f"{args.csv.name}: {len(frame)} rows, {int(frame[TARGET].sum())} malicious")
    for name, r in results.items():
        print(
            f"  {name:<14} accuracy {r['accuracy']:.3f}  precision {r['precision']:.3f}  "
            f"recall {r['recall']:.3f}  F1 {r['f1']:.3f}  PR-AUC {r['pr_auc']:.3f}"
        )
    out = ROOT / f"results/python_{args.csv.stem}.json"
    out.write_text(json.dumps(results, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
