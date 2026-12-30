# Insider Threat Data Mining

Can an employee's logons, file access, e-mail, web activity, device use and working hours show that they are an insider threat? This data mining course project (IT372) compared **Naive Bayes** and a **J48 decision tree** in WEKA.

This repository rechecks the original results and adds a small Python version of the experiment.

## Results

Metrics below are for the **malicious** class. They are recomputed from the WEKA confusion matrices (89,964 test rows, 70/30 split).

| Model | Accuracy | Precision | Recall | F1 | Threats missed | False alarms |
|---|---|---|---|---|---|---|
| Always answer "normal" | 95.04% | – | 0.0% | – | 4,459 | 0 |
| J48 decision tree | 96.58% | 97.9% | 31.6% | 0.478 | 3,049 | 30 |
| Naive Bayes | 96.68% | 97.5% | 33.8% | 0.502 | 2,950 | 38 |

**What this means:** 97% accuracy looks strong, but answering "normal" every time already gives 95%. When a model raises an alarm it is almost always right, but both models miss about two thirds of the malicious cases. For this problem, recall matters more than accuracy.

## Corrections to the course report

The course report described some of these numbers wrongly. This repository uses the WEKA output itself:

- Recall for malicious employees is 0.32 (J48) and 0.34 (Naive Bayes), not 1.0. The value near 1.0 belongs to the normal class.
- The ROC area is 0.710 (J48) and 0.714 (Naive Bayes). The reported 0.944 and 0.947 are the weighted precision-recall areas.
- The 20-row subset has 12 normal and 8 malicious rows, not 14 and 6.
- That subset was tested on only 6 rows, so its accuracy (83% and 67%) says very little.

## Run it

```bash
pip install -r requirements.txt
python recheck_weka.py   # recompute the table above
python train.py          # Python models on the 20-row sample
python -m pytest
```

`train.py` also accepts a full dataset:

```bash
python train.py --csv data/your_file.csv --group employee_id
```

It uses 5-fold cross-validation, fits preprocessing on the training folds only, and prints a baseline next to the models. Use `--group` when an employee has several rows, so the same person never appears in both training and testing.

The Python version has **not** been run on the full dataset yet. On the 20-row sample it only shows that the code works; those scores are not evidence of real performance. scikit-learn's tree is similar to J48 but not identical.

## Data

The project used the public Kaggle dataset *Insider-Threat Dataset for Classified Environments* (about 299,880 rows). It is not included here. `data/subset20.csv` is the small sample shown in the project slides.

## Files

| File | Purpose |
|---|---|
| `recheck_weka.py` | Recomputes metrics from the WEKA confusion matrices |
| `train.py` | Trains and cross-validates the Python models |
| `metrics.py` | Metric formulas |
| `data/` | WEKA matrices and the 20-row sample |
| `results/` | Saved output |

## Team

Roaa Mohammad Alhammad, Layla Ahmed Aldahami, Wafaa Abdullah Alluhidan, Razan Faris Alharbi and Lina Alshuwayman.
Supervised by Dr. Manal Alghieth, Qassim University.

The team made the original WEKA study. The Python code and the recheck were added later for this repository.
