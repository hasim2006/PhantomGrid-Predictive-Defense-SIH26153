"""Core World Model LSTM, leak-free preprocessing, rollout inference, and XAI attribution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

FEATURE_COLS = [
    "Total_Packets",
    "Total_Bytes",
    "SYN Flag Cnt",
    "ACK Flag Cnt",
    "Flow Duration",
]
FEATURE_DISPLAY_NAMES = {
    "Total_Packets": "Total Packet Volume",
    "Total_Bytes": "Total Byte Throughput",
    "SYN Flag Cnt": "SYN Flood / Scan Flag Rate",
    "ACK Flag Cnt": "ACK Session Flag Density",
    "Flow Duration": "Flow Duration Variance",
}
SEQ_LENGTH = 5


class WorldModelLSTM(nn.Module):
    """Sequence transition risk estimator over 5-step network telemetry windows."""

    def __init__(self, input_size: int = len(FEATURE_COLS), hidden_size: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hn, _) = self.lstm(x)
        return self.sigmoid(self.fc(hn[-1]))


def validate_telemetry_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure required telemetry columns exist and contain numeric values."""
    missing = [col for col in FEATURE_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required telemetry columns: {', '.join(missing)}")
    if len(df) < SEQ_LENGTH + 1:
        raise ValueError(f"At least {SEQ_LENGTH + 1} time slices are required for {SEQ_LENGTH}-step rollout.")
    cleaned = df.copy()
    for col in FEATURE_COLS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0.0)
    return cleaned


def fit_scaler_stats(train_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute column mean and non-zero std exclusively from training split (prevents leakage)."""
    mean = train_raw.mean(axis=0)
    std = train_raw.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def transform_with_stats(raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (raw - mean) / std


def build_sequences(
    X_scaled: np.ndarray, y_raw: np.ndarray | None = None, seq_length: int = SEQ_LENGTH
) -> tuple[np.ndarray, np.ndarray | None]:
    X_seq = [X_scaled[i : i + seq_length] for i in range(len(X_scaled) - seq_length)]
    if not X_seq:
        raise ValueError(f"Insufficient rows ({len(X_scaled)}) to build {seq_length}-step windows.")
    X_arr = np.asarray(X_seq, dtype=np.float32)
    if y_raw is None:
        return X_arr, None
    y_arr = np.asarray([y_raw[i + seq_length] for i in range(len(X_scaled) - seq_length)], dtype=np.float32)
    return X_arr, y_arr


def save_scaler_stats(path: Path | str, mean: np.ndarray, std: np.ndarray) -> None:
    payload = {"feature_cols": FEATURE_COLS, "mean": mean.tolist(), "std": std.tolist()}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_scaler_stats(path: Path | str, fallback_df: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray]:
    stats_path = Path(path)
    if stats_path.exists():
        data = json.loads(stats_path.read_text(encoding="utf-8"))
        return np.asarray(data["mean"], dtype=np.float32), np.asarray(data["std"], dtype=np.float32)
    if fallback_df is not None:
        cleaned = validate_telemetry_df(fallback_df)
        split_idx = max(1, int(len(cleaned) * 0.8))
        return fit_scaler_stats(cleaned[FEATURE_COLS].values[:split_idx].astype(np.float32))
    return np.zeros(len(FEATURE_COLS), dtype=np.float32), np.ones(len(FEATURE_COLS), dtype=np.float32)


def load_world_model(weights_path: Path | str = "world_model.pth") -> tuple[WorldModelLSTM, bool]:
    model = WorldModelLSTM(input_size=len(FEATURE_COLS))
    p = Path(weights_path)
    if p.exists():
        state_dict = torch.load(p, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        return model, True
    model.eval()
    return model, False


def classify_mitre_stage(peak_risk_pct: float, syn_ratio: float) -> tuple[str, str]:
    if peak_risk_pct >= 75.0:
        return "EXFILTRATION / IMPACT", "CRITICAL ESCALATION"
    if peak_risk_pct >= 50.0 and syn_ratio >= 0.4:
        return "INITIAL ACCESS / EXECUTION", "ELEVATED SCAN PRESSURE"
    if peak_risk_pct >= 50.0:
        return "LATERAL MOVEMENT / C2", "MODERATE ESCALATION"
    return "RECONNAISSANCE / NOMINAL", "NOMINAL"


def predict_k_step_rollout(
    model: WorldModelLSTM,
    df: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
    horizon: int = 5,
) -> dict[str, Any]:
    """Run iterative autoregressive multi-step risk rollout and gradient feature attribution."""
    cleaned = validate_telemetry_df(df)
    X_raw = cleaned[FEATURE_COLS].values.astype(np.float32)
    X_scaled = transform_with_stats(X_raw, mean, std)

    window = X_scaled[-SEQ_LENGTH:].copy()
    rollout_probs: list[float] = []

    current_window = torch.tensor(window, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        baseline_prob = float(model(current_window).item())

    # Iterative forward trajectory projection using EWMA drift of observed traffic deltas
    deltas = np.diff(window, axis=0).mean(axis=0) if len(window) > 1 else np.zeros(len(FEATURE_COLS), dtype=np.float32)
    state = window.copy()
    for _ in range(horizon):
        with torch.no_grad():
            prob = float(model(torch.tensor(state, dtype=torch.float32).unsqueeze(0)).item())
        rollout_probs.append(round(prob * 100.0, 2))
        next_step = np.clip(state[-1] + 0.35 * deltas, -10.0, 10.0)
        state = np.vstack([state[1:], next_step])

    # Real input-gradient feature attribution (integrated sensitivity over latest window)
    model.zero_grad()
    grad_input = torch.tensor(window, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    risk_out = model(grad_input)
    risk_out.backward()
    raw_saliency = grad_input.grad.abs().squeeze(0).mean(dim=0).detach().numpy()
    total_sal = float(raw_saliency.sum())
    weights = (raw_saliency / total_sal * 100.0) if total_sal > 0 else np.full(len(FEATURE_COLS), 20.0)

    attribution = [
        {"feature": FEATURE_DISPLAY_NAMES[col], "weight_pct": round(float(w), 1)}
        for col, w in zip(FEATURE_COLS, weights)
    ]
    attribution.sort(key=lambda item: item["weight_pct"], reverse=True)

    last_row = cleaned.iloc[-1]
    syn_cnt = float(last_row["SYN Flag Cnt"])
    pkt_cnt = max(1.0, float(last_row["Total_Packets"]))
    peak_risk = max(rollout_probs) if rollout_probs else round(baseline_prob * 100.0, 2)
    mitre_stage, trajectory = classify_mitre_stage(peak_risk, syn_cnt / pkt_cnt)

    return {
        "steps": [f"t+{(i + 1) * 5}s" for i in range(horizon)],
        "probabilities_pct": rollout_probs,
        "current_risk_pct": round(baseline_prob * 100.0, 2),
        "peak_risk_pct": peak_risk,
        "lead_time_seconds": horizon * 5,
        "mitre_stage": mitre_stage,
        "trajectory": trajectory,
        "attribution": attribution,
    }
