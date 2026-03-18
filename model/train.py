# risk model training — logistic regression (primary) + decision tree
# LR chosen for interpretability which matters in underwriting
# small dataset so keeping it simple, no heavy tuning

import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

from features.features import FEATURE_COLS

logger = logging.getLogger(__name__)


def train_risk_model(
    feat_df: pd.DataFrame,
    output_dir: Path,
    test_size: float = 0.3,
    random_seed: int = 42,
) -> dict:
    """train, evaluate, return model artifacts + predictions"""
    logger.info("Train/test split (test=%.0f%%, seed=%d)", test_size * 100, random_seed)

    X = feat_df[FEATURE_COLS].copy().fillna(0)
    y = feat_df["high_dispute_risk"].copy()

    # Stratify if possible — falls back to unstratified if too few samples in minority class
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed, stratify=y
        )
    except ValueError as e:
        logger.warning("Stratified split failed (%s), falling back to random split", e)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # logistic regression
    lr = LogisticRegression(random_state=random_seed, max_iter=1000)
    lr.fit(X_train_scaled, y_train)
    lr_preds = lr.predict(X_test_scaled)
    lr_proba = lr.predict_proba(X_test_scaled)[:, 1]

    # decision tree
    dt = DecisionTreeClassifier(random_state=random_seed, max_depth=4)
    dt.fit(X_train, y_train)
    dt_preds = dt.predict(X_test)

    # metrics
    lr_report = classification_report(y_test, lr_preds, output_dict=True, zero_division=0)
    dt_report = classification_report(y_test, dt_preds, output_dict=True, zero_division=0)

    try:
        lr_auc = roc_auc_score(y_test, lr_proba)
    except ValueError:
        lr_auc = None  # only one class in test

    logger.info("LR AUC: %s", lr_auc)
    logger.info("LR report:\n%s", classification_report(y_test, lr_preds, zero_division=0))
    logger.info("DT report:\n%s", classification_report(y_test, dt_preds, zero_division=0))

    coef_dict = dict(zip(FEATURE_COLS, lr.coef_[0].tolist()))
    logger.info("LR coefficients: %s", coef_dict)

    # Predictions on full dataset for portfolio step
    X_all_scaled = scaler.transform(feat_df[FEATURE_COLS].fillna(0))
    feat_df = feat_df.copy()
    feat_df["predicted_risk_proba"] = lr.predict_proba(X_all_scaled)[:, 1]
    feat_df["predicted_risk_label"] = lr.predict(X_all_scaled)
    feat_df["risk_band"] = pd.cut(
        feat_df["predicted_risk_proba"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["low", "medium", "high"],
        include_lowest=True,
    )

    # save metrics
    metrics = {
        "logistic_regression": {
            "auc": lr_auc,
            "classification_report": lr_report,
            "confusion_matrix": confusion_matrix(y_test, lr_preds).tolist(),
            "coefficients": coef_dict,
        },
        "decision_tree": {
            "classification_report": dt_report,
            "confusion_matrix": confusion_matrix(y_test, dt_preds).tolist(),
            "feature_importances": dict(zip(FEATURE_COLS, dt.feature_importances_.tolist())),
        },
        "dataset": {
            "total_merchants": len(feat_df),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "target_distribution": y.value_counts().to_dict(),
        },
    }

    with open(output_dir / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Saved model metrics")

    return {
        "model_lr": lr,
        "model_dt": dt,
        "scaler": scaler,
        "predictions_df": feat_df,
        "metrics": metrics,
    }
