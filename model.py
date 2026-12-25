# Data loading, models and scoring shared by the training script and the app
from pathlib import Path
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

COLS = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal target".split()
SCORES = ["accuracy", "precision", "recall", "f1"]

def load_data():
    """Read the Cleveland file, mark ? as missing and make the target binary."""
    data_path = Path(__file__).resolve().parent / "processed.cleveland.data"
    df = pd.read_csv(data_path, names=COLS, na_values="?")
    df["target"] = (df["target"] > 0).astype(int)   # 1 to 4 means disease
    return df

def split(df):
    """Stratified 80/20 split with a fixed seed."""
    X, y = df.drop(columns="target"), df["target"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def build_models():
    """Return the three classifiers, each wrapped in a preprocessing pipeline."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }
    # imputer and scaler are inside the pipeline, so test data never leaks into training
    return {n: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
            for n, m in models.items()}

def metrics(y, pred):
    """Accuracy, precision, recall and F1 for the disease class."""
    return [f(y, pred) for f in (accuracy_score, precision_score, recall_score, f1_score)]

def cross_val(models, X, y):
    """Mean 5-fold scores for every model, on training data only."""
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows = {}
    for n, m in models.items():
        r = cross_validate(m, X, y, cv=cv, scoring=SCORES)
        rows[n] = [r["test_" + s].mean() for s in SCORES]
    return pd.DataFrame(rows, index=SCORES).T
