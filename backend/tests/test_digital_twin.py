import time
import pytest
from digital_twin import OperatorTwin, AlertThresholds

@pytest.fixture
def twin():
    return OperatorTwin(operator_id="operator_test")


@pytest.fixture
def hrv_normal():
    return {
        "operator_id":          "operator_test",
        "timestamp_ms":         int(time.time() * 1000),
        "rmssd_ms":             55.0,   # good HRV - low stress
        "sdnn_ms":              60.0,
        "mean_hr_bpm":          68.0,
        "mean_rr_ms":           882.0,
        "mean_spo2_percentage": 98.0,
        "lf_hf_ratio":          1.8,
        "lf_power":             0.05,
        "hf_power":             0.024,
        "lf_hf_is_estimated":    True,
        "window_beats":         20,
        "source":               "test"
    }

@pytest.fixture
def hrv_stressed():
    return {
        "operator_id":          "operator_test",
        "timestamp_ms":         int(time.time() * 1000),
        "rmssd_ms":             8.0,   # RNSSD very low - elevated stress
        "sdnn_ms":              12.0,
        "mean_hr_bpm":          105.0,
        "mean_rr_ms":           571.0,
        "mean_spo2_percentage": 96.0,
        "lf_hf_ratio":          4.5,
        "lf_power":             0.12,
        "hf_power":             0.027,
        "lf_hf_is_estimated":    True,
        "window_beats":         20,
        "source":               "test"
    }


# Initial state test

def test_initial_state_zero_fatigue(twin):
    state = twin.get_state()
    assert state["fatigue_score"] == 0.0
    assert state["alert_active"] is False

# Stress index test

def test_stress_index_low_for_high_rmssd(twin, hrv_stressed):
    state = twin.update_hrv(hrv_stressed)
    # RMSSD=8 -> elevated stress
    assert state["stress_index"] > 0.8

# Fatigue accumulation test

def test_fatigue_accumulates_under_stress(twin, hrv_stressed):
    """Under continuous stress, fatigue increases with time."""
    state1 = twin.update_hrv(hrv_stressed)
    time.sleep(0.1) # small delay for dt > 0
    state2 = twin.update_hrv(hrv_stressed)
    assert state2["fatigue_score"] >= state1["fatigue_score"]

def test_fatigue_low_under_normal_hrv(twin, hrv_normal):
    """With normal HRV values, low fatigue."""
    for _ in range(5):
        state = twin.update_hrv(hrv_normal)
        time.sleep(0.05)
    assert state["fatigue_score"] < 40.0

# Alert test

def test_no_alert_under_normal_conditions(twin, hrv_normal):
    print(f"\nhrv_normal completo: {hrv_normal}")
    print(f"rmssd_ms valore: {hrv_normal.get('rmssd_ms')}")
    print(f"rmssd_ms tipo: {type(hrv_normal.get('rmssd_ms'))}")
    state = twin.update_hrv(hrv_normal)
    print(f"\nstress_index: {state['stress_index']}")
    print(f"fatigue_score: {state['fatigue_score']}")
    print(f"composite_score: {state['composite_score']}")
    print(f"alert_type: {state['alert_type']}")
    assert state["alert_active"] is False
    assert state["alert_level"] == "none"

def test_critical_alert_on_extreme_stress(twin, hrv_stressed):
    """
    With extreme stress and lowered thresholds the alert must be triggered.
    We are using very low thresholds to force critical in test.
    """
    low_threshold_twin = OperatorTwin(
        operator_id="test",
        thresholds=AlertThresholds(
            stress_critical=0.5,
            stress_warning=0.3
        )
    )
    state = low_threshold_twin.update_hrv(hrv_stressed)
    assert state["alert_active"] is True
    assert state["alert_level"] == "critical"

def test_postural_alert(twin):
    """Postural alert when load pass the threshold."""
    posture_data = {
        "operator_id":           "operator_test",
        "timestamp_ms":          int(time.time() * 1000),
        "trunk_inclination_deg": 60.0,
        "activity_level":        0.4,
        "postural_load_score":   85.0,  # above critical threshold (80.0)
        "mean_acc_x_mg":         500.0,
        "mean_acc_z_mg":         866.0,
        "mean_magnitude_mg":     1000.0,
        "source":                "test"
    }
    state = twin.update_posture(posture_data)
    assert state["alert_active"] is True
    assert state["alert_type"] == "postural_overload"

# Test History

def test_history_grows(twin, hrv_normal):
    for _ in range(5):
        twin.update_hrv(hrv_normal)
        time.sleep(0.02)
    history = twin.get_history()
    assert len(history) == 5

def test_reset_clears_state(twin, hrv_stressed):
    twin.update_hrv(hrv_stressed)
    twin.reset_session()
    state = twin.get_state()
    assert state["fatigue_score"] == 0.0
    assert len(twin.get_history()) == 0

# Test Recommendation

def test_build_alert_has_recommendation(twin, hrv_stressed):
    low_t = OperatorTwin(
        operator_id="test",
        thresholds=AlertThresholds(stress_critical=0.1)
    )
    state = low_t.update_hrv(hrv_stressed)
    alert = low_t.build_alert(state)
    assert "recommendation" in alert
    assert len(alert["recommendation"]) > 0