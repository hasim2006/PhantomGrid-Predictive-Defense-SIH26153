"""Train WorldModelLSTM without train/test leakage and compare against Logistic Regression baseline."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from phantomgrid_core import (
    FEATURE_COLS,
    SEQ_LENGTH,
    WorldModelLSTM,
    build_sequences,
    fit_scaler_stats,
    save_scaler_stats,
    transform_with_stats,
    validate_telemetry_df,
)


def main() -> None:
    df = validate_telemetry_df(pd.read_csv("timeseries_5sec.csv"))
    X_raw = df[FEATURE_COLS].values.astype(np.float32)
    y_raw = df["Is_Attack"].values.astype(np.int64)

    # Strict chronological split BEFORE fitting scaler (zero data leakage)
    split_idx = int(len(df) * 0.8)
    mean, std = fit_scaler_stats(X_raw[:split_idx])
    save_scaler_stats(Path("scaler_stats.json"), mean, std)

    X_train_scaled = transform_with_stats(X_raw[:split_idx], mean, std)
    X_test_scaled = transform_with_stats(X_raw[split_idx:], mean, std)

    X_train, y_train = build_sequences(X_train_scaled, y_raw[:split_idx], SEQ_LENGTH)
    X_test, y_test = build_sequences(X_test_scaled, y_raw[split_idx:], SEQ_LENGTH)

    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train.reshape(X_train.shape[0], -1), y_train)
    lr_preds = lr_model.predict(X_test.reshape(X_test.shape[0], -1))
    lr_f1 = f1_score(y_test, lr_preds, zero_division=0)
    print(f"Logistic Regression Test F1-Score: {lr_f1:.4f}")

    torch.manual_seed(42)
    model = WorldModelLSTM(input_size=len(FEATURE_COLS))
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    for epoch in range(1, 21):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train_t), y_train_t)
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/20] - Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        risk_scores = model(X_test_t).numpy().flatten()
    lstm_preds = (risk_scores >= 0.5).astype(int)
    lstm_f1 = f1_score(y_test, lstm_preds, zero_division=0)
    print(f"LSTM World Model Test F1-Score   : {lstm_f1:.4f}")

    torch.save(model.state_dict(), "world_model.pth")
    print("Saved model weights -> world_model.pth and train scaler stats -> scaler_stats.json")


if __name__ == "__main__":
    main()
