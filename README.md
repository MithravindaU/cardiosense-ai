# 🫀 CardioSense AI
### Heart Disease Classification with Random Forest

CardioSense AI is an educational machine-learning project that explores binary classification on a structured heart-disease dataset. It uses a Random Forest classifier and a reproducible preprocessing and evaluation pipeline.

> **Important:** This is a learning project, not a medical diagnostic tool, clinical risk calculator, or substitute for professional medical care. Dataset labels are not a diagnosis.

## What it does

- Loads a CSV dataset from a local path or a Google Colab upload.
- Converts the UCI-style `num` target (0–4) into a binary label, or accepts an existing binary `target` column.
- Splits data before fitting preprocessing to reduce data leakage.
- Imputes missing values and one-hot encodes categorical features inside a scikit-learn pipeline.
- Trains a Random Forest with 300 trees and balanced class weights.
- Benchmarks Logistic Regression on the same held-out split for a simple model comparison.
- Runs stratified cross-validation on the training split only.
- Compares the model with a most-frequent-class baseline.
- Evaluates the held-out test set using accuracy, precision, recall, F1-score, ROC-AUC and a classification report.
- Saves evaluation plots, CSV metrics and the trained pipeline.

## Project structure

```text
cardiosense-ai/
├── heart_disease_prediction.py
├── requirements.txt
├── tests/
│   └── test_pipeline.py
└── artifacts/                 # generated after running; not committed by default
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── feature_importance.png
    ├── evaluation_metrics.csv
    ├── model_comparison.csv
    ├── classification_report.csv
    └── cardiosense_random_forest.joblib
```

## Dataset expectations

The script expects a CSV with feature columns and one target column:

- **`num`**: common UCI Cleveland-style target. The script maps 0 to class 0 and values greater than 0 to class 1.
- **`target`**: an already-binary target containing only 0 and 1.

Columns named `id` and `dataset` are excluded from the features when present. The script does not download a dataset automatically. Check the dataset's source, version, terms and license before using or redistributing it. Dataset variants can use different target definitions and columns, so verify yours before training.

## Setup

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/MithravindaU/cardiosense-ai.git
cd cardiosense-ai
pip install -r requirements.txt
```

## Run locally

```bash
python heart_disease_prediction.py --data path/to/heart.csv
```

If your target column has a different name:

```bash
python heart_disease_prediction.py --data path/to/heart.csv --target-column disease
```

Choose another output directory:

```bash
python heart_disease_prediction.py --data path/to/heart.csv --output-dir results
```

## Run in Google Colab

1. Open `heart_disease_prediction.py` in Colab or copy its contents into a notebook cell.
2. Install dependencies with `!pip install -r requirements.txt` if you uploaded the requirements file.
3. Run the script without `--data`; Colab will prompt for a CSV upload.
4. Review the printed cross-validation and held-out test metrics.
5. Inspect the generated `artifacts/` directory.

## Evaluation approach

The dataset is split into training and test partitions using stratification. The preprocessing steps are part of the model pipeline, so imputers and encoders are fitted only on training data. Cross-validation is also performed using training data only. The final test partition is reserved for one final evaluation.

Accuracy is not sufficient on its own, especially when classes are imbalanced. Review precision, recall, F1-score, ROC-AUC, the confusion matrix and per-class results together. A baseline is included as a simple point of comparison.

## Generated outputs

| Output | What it shows |
|---|---|
| `confusion_matrix.png` | Correct and incorrect predictions by class |
| `roc_curve.png` | True-positive versus false-positive rate across thresholds |
| `feature_importance.png` | Features used by the fitted forest's splits |
| `evaluation_metrics.csv` | Random Forest held-out test metrics |
| `model_comparison.csv` | Random Forest versus Logistic Regression on the same test split |
| `classification_report.csv` | Per-class precision, recall and F1 |
| `cardiosense_random_forest.joblib` | Fitted preprocessing and model pipeline |

Feature importance is a property of this fitted model, not evidence that a feature causes disease or has medical significance. Model scores are not automatically calibrated probabilities or individual medical risk estimates.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The tests cover target conversion and basic input validation. They do not establish clinical validity or guarantee performance on every dataset.

## Limitations and responsible use

- Results depend on dataset quality, target definition, population and collection process.
- A single dataset cannot establish that the model generalizes to other hospitals or populations.
- Cross-validation and a held-out test set provide estimates, not guarantees.
- Random Forest feature importance does not show causation.
- The predicted class and score must not be used to make health decisions.
- This project has not been clinically validated.

## Future research directions

- Explore calibration and threshold trade-offs without using the held-out test set for tuning.
- Examine calibration and threshold trade-offs without using the held-out test set for tuning.
- Add dataset-specific exploratory analysis and provenance documentation.
- Explore model interpretation and subgroup performance, where the dataset supports responsible analysis.

## Author

**Mithravinda U**

---

*For education and experimentation only. Not intended for clinical use.*
