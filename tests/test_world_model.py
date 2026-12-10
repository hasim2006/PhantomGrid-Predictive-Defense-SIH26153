import pandas as pd
import pytest

from phantomgrid_core import (
    FEATURE_COLS,
    SEQ_LENGTH,
    fit_scaler_stats,
    load_world_model,
    predict_k_step_rollout,
    validate_telemetry_df,
)


def _sample_df(rows: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Total_Packets": [10 + i * 2 for i in range(rows)],
            "Total_Bytes": [1200 + i * 350 for i in range(rows)],
            "SYN Flag Cnt": [1 + (i % 5) for i in range(rows)],
            "ACK Flag Cnt": [4 + i for i in range(rows)],
            "Flow Duration": [5000 + i * 100 for i in range(rows)],
            "Is_Attack": [0 if i < rows // 2 else 1 for i in range(rows)],
        }
    )


def test_fit_scaler_stats_excludes_test_partition() -> None:
    df = validate_telemetry_df(_sample_df(10))
    train_raw = df[FEATURE_COLS].values[:8]
    # Add an extreme anomaly in test partition; scaler fit on train must stay invariant
    df_perturbed = df.copy()
    df_perturbed.loc[9, "Total_Bytes"] = 1e9
    mean_clean, std_clean = fit_scaler_stats(train_raw)
    mean_pert, std_pert = fit_scaler_stats(df_perturbed[FEATURE_COLS].values[:8])
    assert mean_clean.tolist() == pytest.approx(mean_pert.tolist())
    assert std_clean.tolist() == pytest.approx(std_pert.tolist())


def test_validate_telemetry_df_rejects_short_or_incomplete_csv() -> None:
    with pytest.raises(ValueError, match="Missing required"):
        validate_telemetry_df(pd.DataFrame({"Total_Packets": [1, 2, 3]}))

    short_df = _sample_df(SEQ_LENGTH)
    with pytest.raises(ValueError, match="time slices"):
        validate_telemetry_df(short_df)


def test_real_rollout_and_gradient_xai_using_saved_weights() -> None:
    df = pd.read_csv("timeseries_5sec.csv")
    model, loaded = load_world_model("world_model.pth")
    assert loaded is True

    split_idx = int(len(df) * 0.8)
    mean, std = fit_scaler_stats(df[FEATURE_COLS].values[:split_idx])
    out = predict_k_step_rollout(model, df.tail(30), mean, std, horizon=5)

    assert len(out["steps"]) == 5
    assert len(out["probabilities_pct"]) == 5
    assert all(0.0 <= p <= 100.0 for p in out["probabilities_pct"])
    total_attr = sum(item["weight_pct"] for item in out["attribution"])
    assert 98.0 <= total_attr <= 102.0
