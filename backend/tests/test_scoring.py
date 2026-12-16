"""Pure scoring checks; importing this module does not touch the database."""

from services.risk_scorer import (
    calculate_risk_score,
    get_risk_tier,
    score_rule_probability,
    score_transaction,
)
from preprocessing.feature_engineering import (
    FEATURE_COLUMNS,
    engineer_features,
    extract_single_transaction_features,
)
import pandas as pd
import numpy as np


def test_rule_probabilities_bypass_model_mapping():
    expected = {
        0.60: (60, "Medium"),
        0.90: (90, "High"),
        0.95: (95, "High"),
        0.99: (99, "High"),
    }
    for probability, (score, tier) in expected.items():
        result = score_rule_probability(probability)
        assert result["score"] == score
        assert result["tier"] == tier


def test_tier_boundaries():
    assert get_risk_tier(40) == "Low"
    assert get_risk_tier(41) == "Medium"
    assert get_risk_tier(70) == "Medium"
    assert get_risk_tier(71) == "High"


def test_probability_mapping_is_monotone_and_hits_tier_edges():
    thresholds = {"t_medium": 0.4, "validation_probability_max": 0.7}
    scores = [calculate_risk_score(p, thresholds) for p in [i / 1000 for i in range(1001)]]
    assert all(left <= right for left, right in zip(scores, scores[1:]))
    assert calculate_risk_score(0.4 - 1e-8, thresholds) == 40
    assert calculate_risk_score(0.4, thresholds) == 41
    assert calculate_risk_score(0.7 - 1e-8, thresholds) == 70
    assert calculate_risk_score(0.7, thresholds) == 70
    assert calculate_risk_score(1.0, thresholds) == 70
    for probability in np.linspace(0.0, 1.0, 1001):
        result = score_transaction(
            float(probability),
            context={"amount": 500000, "account_age_hours": 1},
            thresholds=thresholds,
        )
        assert result["score"] <= 70
        assert result["tier"] != "High"


def test_training_and_live_feature_parity_without_simulator_weekdays():
    assert "day_of_week" not in FEATURE_COLUMNS
    assert "is_weekend" not in FEATURE_COLUMNS
    assert "hour_of_day" in FEATURE_COLUMNS
    rows = pd.DataFrame({
        "step": [10, 20, 23, 24],
        "type": ["TRANSFER"] * 4,
        "amount": [1000.0, 1500.0, 2000.0, 5000.0],
        "nameOrig": ["A1"] * 4,
        "isFraud": [0, 0, 0, 0],
    })
    batch = engineer_features(rows).iloc[-1][FEATURE_COLUMNS].to_numpy(dtype=float)
    live = extract_single_transaction_features(
        {"type": "UPI", "step": 24, "amount": 5000.0, "nameOrig": "A1"},
        history_df=rows.iloc[:-1][["step", "amount", "nameOrig"]],
        feature_columns=FEATURE_COLUMNS,
    )
    assert np.allclose(batch, live, rtol=1e-6, atol=1e-6)
