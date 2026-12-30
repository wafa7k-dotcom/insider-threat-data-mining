"""Metrics for the malicious class, computed from a confusion matrix."""


def ratio(top, bottom):
    return top / bottom if bottom else 0.0


def from_counts(tn, fp, fn, tp):
    """Return the main metrics. The positive class is 'malicious'."""
    total = tn + fp + fn + tp
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return {
        "accuracy": ratio(tp + tn, total),
        "always_normal_accuracy": ratio(tn + fp, total),
        "precision": precision,
        "recall": recall,
        "specificity": ratio(tn, tn + fp),
        "f1": ratio(2 * precision * recall, precision + recall),
        "missed": fn,
        "false_alarms": fp,
    }
