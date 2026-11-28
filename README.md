# Diabetes Prediction App

A Python desktop application that uses a trained random forest classifier to predict a binary diabetes outcome from five health measurements. The PyQt5 interface displays the predicted class and its model probability, then saves a timestamped record to a local SQLite database.

This project is an educational machine learning demo. Clinical validation and probability calibration are undocumented.

## Run the app

### Windows executable

Launch `dist/DiabetesPredictor.exe` from the project distribution.

### From source

From the project root, install the Python dependencies and start the application. Keep the supplied model at `models/diabetes_rf.pkl`.

```bash
python -m pip install PyQt5 pandas scikit-learn
python app.py
```

## Make a prediction

1. Enter the five measurements used by the model: `Glucose`, `BMI`, `Age`, `BloodPressure`, and `Insulin`.
2. Run the prediction to display the predicted `Outcome` and model probability.
3. Open the history table to review timestamped predictions stored in SQLite.

## Model and training data

The classifier uses 100 decision trees and balanced class weights. The project includes two data sources with distinct roles.

| Resource | Role |
|---|---|
| `diabetes_data.csv` | Bundled dataset containing 768 records, five input features, and the `Outcome` target. |
| `diabetes.db` | SQLite database used for prediction history. The training script reads its input from the `predictions` table. |
| `models/diabetes_rf.pkl` | Saved classifier loaded by the desktop application for inference. |

### Training configuration

| Setting | Value |
|---|---|
| Estimator | `RandomForestClassifier` |
| Number of trees | `100` |
| Class weights | `balanced` |
| Train/test split | 80% / 20% |
| Split and model random seed | `42` |

Before training, the script treats zero values in `Glucose`, `BloodPressure`, and `BMI` as missing and drops incomplete rows. The resulting sample count depends on the usable records in SQLite.

### Retrain the classifier

The supplied database contains few or no training records. Before retraining, ensure the training source contains the five input features and independently established `Outcome` labels for both classes. Predictions saved by the app are model outputs and cannot serve as ground truth. To use the bundled CSV, first configure the training workflow to read its labeled records.

```bash
python train_model.py
```

## Evaluation

The training script computes test accuracy and defines an accuracy threshold of `0.80`. Achieved accuracy is undocumented. The project also has no saved precision, recall, F1, or baseline results.

## Repository structure

```text
DiabetesPredictionApp/
├── app.py                      # Desktop interface and prediction workflow
├── train_model.py              # Data preparation, training, and evaluation
├── setup_db.py                 # SQLite database setup
├── diabetes.db                 # Local prediction history
├── diabetes_data.csv           # Bundled labeled dataset
├── models/
│   └── diabetes_rf.pkl         # Saved random forest classifier
├── dist/
│   └── DiabetesPredictor.exe   # Packaged Windows application
└── icon.ico
```

## Technology stack

Python, PyQt5, scikit-learn, pandas, SQLite, pickle, and PyInstaller.

## Future improvements

- Separate labeled training records from prediction history.
- Document measurement units and add input validation in the desktop interface.
- Evaluate on an independent dataset and publish a confusion matrix, class-level precision and recall, F1, and ROC-AUC.
- Compare the random forest with logistic regression and add feature-importance visualizations.
