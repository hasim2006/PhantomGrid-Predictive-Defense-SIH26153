"""Benchmark Logistic Regression vs saved WorldModelLSTM strictly on held-out test split."""

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from phantomgrid_core import (
    FEATURE_COLS,
    SEQ_LENGTH,
    build_sequences,
    fit_scaler_stats,
    load_world_model,
    transform_with_stats,
    validate_telemetry_df,
)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, _, _ = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return float(f1), float(precision), float(recall), fpr


def main() -> None:
    df = validate_telemetry_df(pd.read_csv("timeseries_5sec.csv"))
    X_raw = df[FEATURE_COLS].values.astype(np.float32)
    y_raw = df["Is_Attack"].values.astype(np.int64)

    split_idx = int(len(df) * 0.8)
    mean, std = fit_scaler_stats(X_raw[:split_idx])
    X_train_s = transform_with_stats(X_raw[:split_idx], mean, std)
    X_test_s = transform_with_stats(X_raw[split_idx:], mean, std)

    X_train, y_train = build_sequences(X_train_s, y_raw[:split_idx], SEQ_LENGTH)
    X_test, y_test = build_sequences(X_test_s, y_raw[split_idx:], SEQ_LENGTH)

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train.reshape(X_train.shape[0], -1), y_train)
    lr_preds = lr.predict(X_test.reshape(X_test.shape[0], -1))
    lr_f1, lr_p, lr_r, lr_fpr = calculate_metrics(y_test, lr_preds)

    model, loaded = load_world_model("world_model.pth")
    if not loaded:
        print("Warning: world_model.pth not found; evaluating untrained weights.")

    with torch.no_grad():
        lstm_risk = model(torch.tensor(X_test, dtype=torch.float32)).numpy().flatten()
    wm_f1, wm_p, wm_r, wm_fpr = calculate_metrics(y_test, (lstm_risk >= 0.5).astype(int))

    print("\n" + "=" * 68)
    print(f"{'METRIC':<25} | {'LOGISTIC REGRESSION':<18} | {'WORLD MODEL (LSTM)':<18}")
    print("=" * 68)
    print(f"{'F1-Score':<25} | {lr_f1:<18.4f} | {wm_f1:<18.4f}")
    print(f"{'Precision':<25} | {lr_p:<18.4f} | {wm_p:<18.4f}")
    print(f"{'Recall':<25} | {lr_r:<18.4f} | {wm_r:<18.4f}")
    print(f"{'False Positive Rate (FPR)':<25} | {lr_fpr:<18.4f} | {wm_fpr:<18.4f}")
    print("=" * 68)


if __name__ == "__main__":
    main()
