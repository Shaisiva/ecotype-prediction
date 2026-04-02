# EcoType: Forest Cover Type Prediction Using Machine Learning

This project builds a **multiclass classification** pipeline to predict **forest cover type** (7 classes) from cartographic variables, using the UCI / scikit-learn **Covertype** dataset. It includes exploratory analysis, preprocessing, class balancing, feature selection, five baseline models, hyperparameter tuning on the best model, serialized artifacts, and a **Streamlit** web app for interactive prediction.

---

## What Is Implemented (Completed Work)

| Area | Details |
|------|---------|
| **Data** | Loads data via `sklearn.datasets.fetch_covtype` (581,012 rows available; training uses a **stratified sample of 145,891 rows** to match the project brief). Features: **54 columns** (10 numeric + 4 wilderness one-hot + 40 soil one-hot), same as the standard UCI layout. |
| **EDA** | Shape, duplicates, missing values, class counts, numeric `describe`; plots saved under `artifacts/eda_plots/` (class distribution, correlation heatmap, Random Forest feature importances). Text summary: `artifacts/eda_summary.txt`. |
| **Cleaning & preprocessing** | `preprocessing.py`: IQR-based clipping on numeric columns, `log1p` on right-skewed numeric columns. No missing values in the raw dataset. |
| **Feature engineering** | Skewness-driven `log1p` transforms; optional interpretability via EDA and importance plots. |
| **Encoding** | Wilderness and soil are **one-hot** in the 54-feature vector (consistent for training and inference). |
| **Class imbalance** | **`RandomOverSampler`** on the training set after preprocessing (preserves valid 0/1 binary columns; SMOTE on the full mixed space can distort one-hots). |
| **Feature selection** | **`SelectFromModel`** with **Random Forest** and **median** importance threshold. |
| **Models (5)** | **Random Forest**, **Decision Tree**, **Logistic Regression** (with scaling), **KNN** (with scaling), **XGBoost**. Compared with **accuracy**, **confusion matrices**, and **classification reports**; confusion matrix images per model in `artifacts/`. |
| **Hyperparameter tuning** | **`RandomizedSearchCV`** on the **best** model by validation (typically Random Forest in this setup). |
| **Artifacts** | Best pipeline pieces saved in **`artifacts/forest_cover_model.pkl`**: preprocessor, selector, trained model, label encoder (for XGBoost-style outputs), metrics, and model name. |
| **Streamlit app** | **`app.py`**: manual inputs for all 10 numeric fields, wilderness (1–4), and soil type (1–40); shows predicted **Cover_Type** code and **human-readable name** (inverse mapping from class codes). |

---

## Project Structure

```
Project_03/
├── README.md
├── requirements.txt
├── train_model.py      # Full ML pipeline; generates artifacts/
├── app.py              # Streamlit UI
├── preprocessing.py    # ForestCoverPreprocessor
├── utils.py            # Feature vector builder + cover-type labels
└── artifacts/          # Created after training (plots, eda_summary.txt, forest_cover_model.pkl)
```

---

## Prerequisites

- **Python 3.10+** (tested with Python 3.13)
- Internet access the **first** time you run training (dataset download via scikit-learn), unless the dataset is already cached locally.

---

## Installation

From the project root:

**Windows (PowerShell)**

```powershell
cd path\to\Guvi\Project_03
py -3 -m pip install -r requirements.txt
```

**Linux / macOS**

```bash
cd path/to/Guvi/Project_03
python3 -m pip install -r requirements.txt
```

---

## How to Run: Train the Model

Training downloads the Covertype dataset (if needed), runs EDA, fits preprocessing and models, tunes the best estimator, and writes **`artifacts/forest_cover_model.pkl`** plus plots and `eda_summary.txt`.

**Windows**

```powershell
cd c:\Users\sivaelango.periyasam\source\repos\Guvi\Project_03
py -3 train_model.py
```

**Linux / macOS**

```bash
python3 train_model.py
```

### SSL / certificate issues (optional)

If `fetch_covtype` fails with an SSL or certificate error, set this **before** running training (use only if you understand the security trade-off):

**PowerShell**

```powershell
$env:ECOTYPE_SSL_UNVERIFIED="1"
py -3 train_model.py
```

**bash**

```bash
export ECOTYPE_SSL_UNVERIFIED=1
python3 train_model.py
```

The script also tries to use **certifi** for a standard certificate bundle when this variable is **not** set.

---

## How to Run: Streamlit App

After `artifacts/forest_cover_model.pkl` exists:

**Windows**

```powershell
cd c:\Users\sivaelango.periyasam\source\repos\Guvi\Project_03
py -3 -m streamlit run app.py
```

**Linux / macOS**

```bash
python3 -m streamlit run app.py
```

Open the URL shown in the terminal (usually **http://localhost:8501**). Fill in all fields and click **Predict forest cover type** to see the predicted class **code** and **name**.

---

## Cover Type Labels (Target Inverse Mapping)

| Code | Cover type |
|------|------------|
| 1 | Spruce/Fir |
| 2 | Lodgepole Pine |
| 3 | Ponderosa Pine |
| 4 | Cottonwood/Willow |
| 5 | Aspen |
| 6 | Douglas-fir |
| 7 | Krummholz |

---

## Reproducibility

- Random seeds are set in **`train_model.py`** (`RANDOM_STATE = 42`) for splits, resampling, and models where applicable.
- The same **preprocessor** and **selector** stored in the pickle bundle are used at inference time in **`app.py`** so training and prediction stay consistent.

---

## Notes

- **Jupyter notebook**: The workflow is delivered as **`train_model.py`**; you can adapt the same steps into a notebook if your course requires `.ipynb` deliverables.
- **Git**: Initialize a repository locally (`git init`) and commit as needed for version control.

---

## License / Data

The Forest Covertype dataset is provided by the UCI Machine Learning Repository / scikit-learn; reuse follows the original dataset terms and citations listed on the [UCI Covertype page](https://archive.ics.uci.edu/ml/datasets/covertype).
