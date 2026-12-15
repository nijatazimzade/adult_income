import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    StackingClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
)

warnings.filterwarnings("ignore")

# 1. Load UCI Adult dataset (adult.data + adult.test)
with zipfile.ZipFile("adult.zip", "r") as z:
    z.extractall("adult_data")

columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

df_train_part = pd.read_csv(
    "adult_data/adult.data", header=None, names=columns, skipinitialspace=True
)
df_test_part = pd.read_csv(
    "adult_data/adult.test", header=None, names=columns, skiprows=1, skipinitialspace=True
)
df_test_part["income"] = df_test_part["income"].str.rstrip(".")

df = pd.concat([df_train_part, df_test_part], ignore_index=True)
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# 2. Stratified 80/20 split before any fitting (leakage-free)
X_raw = df.drop(columns=["income"])
y = (df["income"] == ">50K").astype(int).values

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Feature Engineering Transformer (adult_fe_v2.0)
class AdultFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, min_country_freq=0.01, keep_fnlwgt=False):
        self.min_country_freq = min_country_freq
        self.keep_fnlwgt = keep_fnlwgt

    def fit(self, X, y=None):
        nc = X["native-country"].str.strip().replace("?", "Unknown")
        freqs = nc.value_counts(normalize=True)
        self.frequent_countries_ = set(freqs[freqs >= self.min_country_freq].index)
        return self

    def transform(self, X):
        d = X.copy()
        for col in ["workclass", "occupation", "native-country"]:
            d[col] = d[col].str.strip().replace("?", "Unknown")

        d["native-country"] = d["native-country"].apply(
            lambda c: c if c in self.frequent_countries_ else "Other-Non-US"
        )
        d["workclass"] = d["workclass"].replace(
            {"Without-pay": "Other-Unpaid", "Never-worked": "Other-Unpaid"}
        )

        net_cap = d["capital-gain"] - d["capital-loss"]
        d["net_capital_log"] = np.sign(net_cap) * np.log1p(np.abs(net_cap))
        d["has_capital_activity"] = (
            (d["capital-gain"] > 0) | (d["capital-loss"] > 0)
        ).astype(int)
        d["is_married_civ"] = d["marital-status"].isin(
            ["Married-civ-spouse", "Married-AF-spouse"]
        ).astype(int)
        d["age_edu_interaction"] = d["age"] * d["education-num"]
        d["overtime_ratio"] = d["hours-per-week"] / 40.0

        drop_cols = ["education", "capital-gain", "capital-loss"]
        if not self.keep_fnlwgt:
            drop_cols.append("fnlwgt")
        return d.drop(columns=drop_cols)

def build_preprocessor(keep_fnlwgt=False):
    num_cols = [
        "age", "education-num", "hours-per-week",
        "net_capital_log", "age_edu_interaction", "overtime_ratio"
    ]
    if keep_fnlwgt:
        num_cols = ["fnlwgt"] + num_cols
    bin_cols = ["has_capital_activity", "is_married_civ"]
    cat_cols = [
        "workclass", "marital-status", "occupation",
        "relationship", "race", "sex", "native-country"
    ]
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("bin", "passthrough", bin_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

# Fit and transform feature matrices
fe = AdultFeatureEngineer(min_country_freq=0.01, keep_fnlwgt=False)
X_train_fe = fe.fit_transform(X_train_raw)
X_test_fe = fe.transform(X_test_raw)

preprocessor = build_preprocessor(keep_fnlwgt=False)
X_train = preprocessor.fit_transform(X_train_fe)
X_test = preprocessor.transform(X_test_fe)

# 4. Evaluation Helper
def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    train_time = time.perf_counter() - t0

    preds = model.predict(X_te)
    probs = model.predict_proba(X_te)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_te, preds).ravel()

    print(f"\n--- {name} ---")
    print(f"Accuracy : {accuracy_score(y_te, preds):.4f}")
    print(f"Precision: {precision_score(y_te, preds):.4f}")
    print(f"Recall   : {recall_score(y_te, preds):.4f}")
    print(f"F1-Score : {f1_score(y_te, preds):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_te, probs):.4f}")
    print(f"PR-AUC   : {average_precision_score(y_te, probs):.4f}")
    print(f"Time     : {train_time:.2f} s")
    print(f"Confusion Matrix -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    return probs, preds

# Model 1: L2-Regularized Logistic Regression (Baseline)
lr_model = LogisticRegression(
    penalty="l2", C=1.0, solver="lbfgs", max_iter=300, random_state=42
)
probs_lr, preds_lr = evaluate_model(
    "Model 1: Logistic Regression", lr_model, X_train, y_train, X_test, y_test
)

# Model 2: Histogram-Based Gradient Boosted Decision Trees
hgb_model = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.06,
    max_leaf_nodes=31,
    min_samples_leaf=30,
    l2_regularization=1.0,
    early_stopping="auto",
    random_state=42,
)
probs_hgb, preds_hgb = evaluate_model(
    "Model 2: HistGradientBoosting", hgb_model, X_train, y_train, X_test, y_test
)

# Model 3: Out-of-Fold Stacking Generalization Ensemble
base_estimators = [
    ("hgb", HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=30, l2_regularization=1.0, early_stopping="auto", random_state=42
    )),
    ("et", ExtraTreesClassifier(
        n_estimators=50, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=42
    )),
    ("mlp", MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu", alpha=0.01,
        batch_size=512, learning_rate_init=0.002, max_iter=15,
        early_stopping=True, validation_fraction=0.1, random_state=42
    )),
]

stack_model = StackingClassifier(
    estimators=base_estimators,
    final_estimator=LogisticRegression(C=0.5, random_state=42),
    cv=3,
    stack_method="predict_proba",
    n_jobs=-1,
)
probs_stack, preds_stack = evaluate_model(
    "Model 3: Stacking Ensemble", stack_model, X_train, y_train, X_test, y_test
)

# 5. Threshold Calibration (t = 0.35) & 5-Fold Cross-Validation
preds_t35 = (probs_stack >= 0.35).astype(int)
print("\n--- Stacking Ensemble (Threshold = 0.35) ---")
print(
    f"Acc={accuracy_score(y_test, preds_t35):.4f}, "
    f"Prec={precision_score(y_test, preds_t35):.4f}, "
    f"Rec={recall_score(y_test, preds_t35):.4f}, "
    f"F1={f1_score(y_test, preds_t35):.4f}"
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for label, clf in [("LR", lr_model), ("HGB", hgb_model), ("Stacking", stack_model)]:
    pipe = Pipeline([
        ("fe", AdultFeatureEngineer()),
        ("prep", build_preprocessor()),
        ("clf", clf),
    ])
    scores = cross_validate(
        pipe, X_train_raw, y_train, cv=skf, scoring=["accuracy", "f1", "roc_auc"]
    )
    print(
        f"5-Fold CV [{label}] -> "
        f"Acc: {scores['test_accuracy'].mean():.4f} +/- {scores['test_accuracy'].std():.4f}, "
        f"AUC: {scores['test_roc_auc'].mean():.4f} +/- {scores['test_roc_auc'].std():.4f}"
    )

# 6. Subgroup Fairness Audit (Sex and Race)
audit = X_test_raw[["sex", "race"]].copy()
audit["y_true"] = y_test
audit["y_pred"] = preds_stack

for group_col in ["sex", "race"]:
    print(f"\nSubgroup Audit by {group_col}:")
    for val, sub in audit.groupby(group_col):
        acc_g = accuracy_score(sub["y_true"], sub["y_pred"])
        rec_g = recall_score(sub["y_true"], sub["y_pred"], zero_division=0)
        print(f"  {val:20s} | n={len(sub):4d} | Acc={acc_g:.4f} | Recall={rec_g:.4f}")