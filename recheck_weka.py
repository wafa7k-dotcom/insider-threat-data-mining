"""Recompute the project metrics from the WEKA confusion matrices."""

import json
from pathlib import Path

from metrics import from_counts

ROOT = Path(__file__).parent


def main():
    matrices = json.loads((ROOT / "data/weka_confusion_matrices.json").read_text("utf-8"))
    results = {}
    for dataset in ("full_dataset", "subset20"):
        results[dataset] = {m: from_counts(**c) for m, c in matrices[dataset].items()}
        print(f"\n{dataset}")
        for model, r in results[dataset].items():
            print(
                f"  {model:<11} accuracy {r['accuracy']:.4f} "
                f"(always 'normal': {r['always_normal_accuracy']:.4f})  "
                f"precision {r['precision']:.3f}  recall {r['recall']:.3f}  "
                f"F1 {r['f1']:.3f}  missed {r['missed']}  false alarms {r['false_alarms']}"
            )
    out = ROOT / "results/weka_recheck.json"
    out.write_text(json.dumps(results, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
