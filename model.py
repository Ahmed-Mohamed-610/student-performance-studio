"""Study scenario demonstration using fixed features and an honest held-out set.

The models are intentionally simple: the original KNN and Linear Regression.
This is educational, not a system for assessing individual students.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).parent / "data" / "demo_student_performance.csv"
SEED = 42
THRESHOLD = 67  # same illustrative cutoff as the original project, not school policy
NUMERICS = ["Hours_Studied", "Attendance", "Previous_Scores", "Sleep_Hours",
            "Tutoring_Sessions", "Physical_Activity"]
CATEGORICAL = ["Extracurricular_Activities"]
FEATURES = NUMERICS + CATEGORICAL
TARGET = "Exam_Score"
SCENARIO_RANGES = {
    "Hours_Studied": (1, 44),
    "Attendance": (60, 100),
    "Previous_Scores": (50, 100),
    "Sleep_Hours": (4, 10),
    "Tutoring_Sessions": (0, 8),
    "Physical_Activity": (0, 6),
}


@dataclass
class ModelBundle:
    regression: Pipeline
    classifier: Pipeline
    summary: dict
    test_actual: np.ndarray
    test_pred: np.ndarray
    matrix: np.ndarray
    training_indices: tuple
    testing_indices: tuple


def load_dataset(path: Path = DATA) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    missing = sorted(set(FEATURES + [TARGET]) - set(raw.columns))
    if missing:
        raise ValueError(f"Dataset lacks required columns: {', '.join(missing)}")
    df = raw[FEATURES + [TARGET]].copy()
    for col in NUMERICS + [TARGET]:
        parsed = pd.to_numeric(df[col], errors="coerce")
        df[col] = parsed.where(np.isfinite(parsed))
    valid = df[TARGET].between(0, 100)
    # Remove identical feature/label rows (other source columns are not model inputs).
    clean = df.loc[valid].drop_duplicates().reset_index(drop=True)
    if len(clean) < 50 or clean[TARGET].ge(THRESHOLD).nunique() != 2:
        raise ValueError("Dataset has insufficient valid observations for both classes.")
    return clean, {"source_rows": len(raw), "rows": len(clean),
                   "invalid_target_rows": int((~valid).sum()),
                   "duplicate_rows": int(valid.sum()) - len(clean)}


def preprocess():
    return ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scale", StandardScaler())]), NUMERICS),
        ("category", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         CATEGORICAL),
    ])


def train_models(path: Path = DATA) -> ModelBundle:
    data, summary = load_dataset(path)
    x, y = data[FEATURES], data[TARGET]
    y_class = (y >= THRESHOLD).astype(int)
    # Keep identical modeled feature vectors in one partition even if their
    # exam scores differ. Choose fold 1 before fitting any estimator.
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(splitter.split(x, y_class, groups))
    # Both partitions need both classes for meaningful balanced accuracy,
    # and for scenario() to extract the positive-class probability.
    if y_class.iloc[train_idx].nunique() != 2 or y_class.iloc[test_idx].nunique() != 2:
        raise ValueError("Grouped validation cannot represent both classes in each partition.")
    x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    c_train, c_test = y_class.iloc[train_idx], y_class.iloc[test_idx]
    reg = Pipeline([("prep", preprocess()), ("model", LinearRegression())])
    clf = Pipeline([("prep", preprocess()), ("model", KNeighborsClassifier(n_neighbors=5))])
    base_reg = DummyRegressor(strategy="mean")
    base_clf = DummyClassifier(strategy="most_frequent")
    reg.fit(x_train, y_train)
    clf.fit(x_train, c_train)
    base_reg.fit(x_train, y_train)
    base_clf.fit(x_train, c_train)
    pred = reg.predict(x_test)
    cp = clf.predict(x_test)
    baseline_r = base_reg.predict(x_test)
    baseline_c = base_clf.predict(x_test)
    summary.update(
        train_rows=len(x_train), test_rows=len(x_test), threshold=THRESHOLD,
        mae=float(mean_absolute_error(y_test, pred)),
        rmse=float(np.sqrt(mean_squared_error(y_test, pred))),
        r2=float(r2_score(y_test, pred)),
        baseline_mae=float(mean_absolute_error(y_test, baseline_r)),
        balanced_accuracy=float(balanced_accuracy_score(c_test, cp)),
        accuracy=float(accuracy_score(c_test, cp)),
        baseline_balanced_accuracy=float(balanced_accuracy_score(c_test, baseline_c)),
        baseline_accuracy=float(accuracy_score(c_test, baseline_c)),
        test_above=int(c_test.sum()),
    )
    summary["median_test_residual"] = float(np.median(np.abs(y_test.to_numpy() - pred)))
    return ModelBundle(reg, clf, summary, y_test.to_numpy(), pred,
                       confusion_matrix(c_test, cp, labels=[0,1]),
                       tuple(x_train.index), tuple(x_test.index))


def scenario(bundle: ModelBundle, values: dict) -> dict:
    if set(values) != set(FEATURES):
        raise ValueError("Scenario must provide every model input exactly once.")
    for key, (lo, hi) in SCENARIO_RANGES.items():
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (float, int, np.integer, np.floating)) \
                or not np.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}.")
    if values["Extracurricular_Activities"] not in ("Yes", "No"):
        raise ValueError("Extracurricular activities must be Yes or No.")
    row = pd.DataFrame([values], columns=FEATURES)
    score = float(bundle.regression.predict(row)[0])
    pos = float(bundle.classifier.predict_proba(row)[0, 1])
    return {"estimated_score": score, "neighbor_share": pos}
