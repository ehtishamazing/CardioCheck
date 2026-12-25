# CardioCheck

**An explainable heart disease risk screening assistant built with Python, scikit-learn, and Streamlit.**

CardioCheck estimates heart disease risk from 13 clinical measurements using the Cleveland subset of the UCI Heart Disease dataset. It compares three machine learning models, explains individual predictions, compares a full clinical model with a basic 7-input clinic model, and generates a downloadable screening report.

> **Important:** CardioCheck is an educational machine learning project. It is not a medical device and does not provide a diagnosis. Any real clinical decision requires qualified medical assessment and external validation.

![CardioCheck dashboard](assets/screenshots/1_Dashboard.png)

## Project lead

### Ehtisham Ul Haq

BS Artificial Intelligence student at Pak-Austria Fachhochschule (PAF-IAST), Haripur, Pakistan.

GitHub: [@ehtishamazing](https://github.com/ehtishamazing)

## Contributor acknowledgement

This was a group Machine Learning project by **Ehtisham Ul Haq** and **[Muhammad Owais Arshad](https://github.com/OwaisTanoli71)**. Muhammad Owais Arshad is acknowledged as a project contributor and co-author.

## What it does

- Screens a patient profile using 13 clinical features.
- Compares Logistic Regression, Decision Tree, and Random Forest classifiers.
- Uses leak-free preprocessing pipelines with median imputation and standard scaling.
- Explains which factors increase or decrease an individual risk estimate.
- Compares the full 13-input model with a basic 7-input clinic model.
- Lets the user adjust the alert threshold and inspect the accuracy, precision, recall, F1, and confusion matrix trade-offs.
- Saves screening history locally.
- Generates an A4 PDF screening report.
- Includes model insights, feature importance, repeated cross-validation, and a performance-by-sex check.

## Interface

| New Screening | Screening Report |
|---|---|
| ![New screening](assets/screenshots/2_New_Screening.png) | ![Screening report](assets/screenshots/3_Screening_Report.png) |

| Patient History | Model Insights |
|---|---|
| ![Patient history](assets/screenshots/4_Patient_History.png) | ![Model insights](assets/screenshots/5_Model_Insights.png) |

## Dataset

The project uses the Cleveland subset of the UCI Heart Disease dataset:

- 303 patients
- 13 input features
- 164 patients without disease
- 139 patients with disease after merging target values 1 to 4 into one disease class
- 6 missing values in total, handled through median imputation inside each training pipeline

Dataset reference: Janosi, Steinbrunn, Pfisterer, and Detrano (1989), Heart Disease dataset, UCI Machine Learning Repository.

## Models

| Model | Configuration |
|---|---|
| Logistic Regression | `max_iter=1000` |
| Decision Tree | `max_depth=4`, `random_state=42` |
| Random Forest | `n_estimators=300`, `random_state=42` |

Each model is wrapped in the same preprocessing pipeline:

```text
Median imputation -> Standard scaling -> Classifier
```

The imputer and scaler are fitted only on training data or training folds. This prevents information from the test set leaking into model training.

## Results

### Five-fold cross-validation on the training set

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.826 | 0.844 | 0.765 | 0.801 |
| Decision Tree | 0.723 | 0.713 | 0.665 | 0.685 |
| Random Forest | 0.814 | 0.831 | 0.756 | 0.787 |

### Repeated cross-validation, 100 folds

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Logistic Regression, 13 inputs | 0.821 | 0.831 | 0.771 |
| Logistic Regression, 7 inputs | 0.739 | 0.711 | 0.738 |
| Decision Tree, 13 inputs | 0.742 | 0.747 | 0.679 |
| Random Forest, 13 inputs | 0.795 | 0.803 | 0.740 |

Logistic Regression was selected as the default model because it performed most consistently over repeated validation, had a smaller train-validation gap than the tree models, and produces explanations that are easier to interpret.

## Run locally

Clone the repository and install the dependencies:

```bash
git clone https://github.com/ehtishamazing/CardioCheck.git
cd CardioCheck
python -m venv .venv
```

Activate the virtual environment, then install and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Reproduce the training and evaluation charts:

```bash
python train.py
python extra.py
```

`train.py` generates exploratory charts, confusion matrices, feature importance, and threshold analysis. `extra.py` runs the basic-clinic comparison, repeated cross-validation stability check, and performance-by-sex analysis.

## Project structure

```text
CardioCheck/
|-- app.py                         Streamlit interface and PDF report generation
|-- model.py                       Data loading, pipelines, metrics, cross-validation
|-- train.py                       EDA, evaluation, charts, threshold study
|-- extra.py                       Basic clinic, stability, and sex-based checks
|-- processed.cleveland.data       Cleveland dataset used by the project
|-- requirements.txt               Python dependencies
|-- .streamlit/config.toml         Streamlit theme configuration
`-- assets/screenshots/            Interface screenshots
```

Screening history is created locally as `screening_history.json` when the app is used. It is excluded from version control.

## Limitations

- The dataset contains only 303 patients and was not collected in Pakistan.
- The held-out test set contains 61 patients, so individual cases noticeably affect test metrics.
- There is no external validation on another hospital or local patient population.
- Performance for women is based on a much smaller subgroup and needs separate validation.
- Several inputs require exercise testing or specialised imaging.
- Local screening history is stored without user accounts or encryption.
- Probability calibration and confidence intervals are future work.

## Future work

- Validate on larger and local Pakistani patient data.
- Add probability calibration and confidence intervals.
- Add automated tests.
- Add secure authentication and protected patient record storage before any real-world use.
- Explore an Urdu interface and a dedicated basic-clinic model.

## Course context

Machine Learning Assignment 3 / CCP Project, BS AI, Pak-Austria Fachhochschule (PAF-IAST), Haripur.

## References

- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5 to 32.
- Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304 to 310.
- Janosi, A., Steinbrunn, W., Pfisterer, M., and Detrano, R. (1989). Heart Disease dataset. UCI Machine Learning Repository.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825 to 2830.
