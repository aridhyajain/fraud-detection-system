"""Pure scoring checks; importing this module does not touch the database."""

from services.risk_scorer import (
    calculate_risk_score,
    get_risk_tier,
    score_rule_probability,
)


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
    thresholds = {"t_medium": 0.4, "t_high": 0.7}
    scores = [calculate_risk_score(p, thresholds) for p in [i / 1000 for i in range(1001)]]
    assert all(left <= right for left, right in zip(scores, scores[1:]))
    assert calculate_risk_score(0.4 - 1e-8, thresholds) == 40
    assert calculate_risk_score(0.4, thresholds) == 41
    assert calculate_risk_score(0.7 - 1e-8, thresholds) == 70
    assert calculate_risk_score(0.7, thresholds) == 71
