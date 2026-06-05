import pytest
from validator import validate_hrv_payload, validate_posture_payload

# Fixtures

@pytest.fixture
def valid_hrv():
    return {
        "operator_id":          "operator_001",
        "timestamp_ms":         1700000000000,
        "rmssd_ms":             42.5,
        "sdnn_ms":              55.3,
        "mean_hr_bpm":          72.0,
        "mean_rr_ms":           833.3,
        "mean_spo2_percentage": 98.0,
        "lf_hf_ratio":          2.1,
        "lf_power":             0.05,
        "hf_power":             0.024,
        "lf_hf_is_estimated":    True,
        "window_beats":         20,
        "source":               "edge_gateway_v1"
    }

@pytest.fixture
def valid_posture():
    return {
        "operator_id":           "operator_001",
        "timestamp_ms":          1700000000000,
        "trunk_inclination_deg": 15.0,
        "activity_level":        0.3,
        "postural_load_score":   28.5,
        #"mean_acc_x_mg":         200.0,
        #"mean_acc_z_mg":         980.0,
        "mean_magnitude_mg":     1020.0,
        "source":                "edge_gateway_v1"
    }

# Test HRV

def test_hrv_valid(valid_hrv):
    result, errors = validate_hrv_payload(valid_hrv)
    assert errors is None
    assert result is not None
    assert result["rmssd_ms"] == 42.5

def test_hrv_rmssd_too_low(valid_hrv):
    valid_hrv["rmssd_ms"] = 0.5 # below clinical threshold
    result, errors = validate_hrv_payload(valid_hrv)
    assert result is None
    assert any(e["field"] == "rmssd_ms" for e in errors)

def test_hrv_rmssd_too_high(valid_hrv):
    valid_hrv["rmssd_ms"] = 500.0 # physiologically impossible
    result, errors = validate_hrv_payload(valid_hrv)
    assert result is None

def test_hrv_spo2_critical(valid_hrv):
    valid_hrv["mean_spo2_percentage"] = 80.0 # medical emergency
    result, errors = validate_hrv_payload(valid_hrv)
    assert result is None
    assert any(e["severity"] == "critical" for e in errors)

def test_grv_spo2_nullable(valid_hrv):
    valid_hrv["mean_spo2_percentage"] = None # Acceptable
    result, errors = validate_hrv_payload(valid_hrv)
    assert errors is None

def test_hrv_cross_field_inconsistency(valid_hrv):
    # HR and RR are not consistent: HR=72 but RR=400 (should be HR=150)
    valid_hrv["mean_rr_ms"] = 400.0
    valid_hrv["mean_hr_bpm"] = 72.0
    result, errors = validate_hrv_payload(valid_hrv)
    assert result is None
    assert any(e["check"] == "cross_field_consistency" for e in errors)

def test_hrv_invalid_operator_id(valid_hrv):
    valid_hrv["operator_id"] = "ID with spaces INVALID!"
    result, errors = validate_hrv_payload(valid_hrv)
    assert result is None

def test_hrv_missing_field(valid_hrv):
    del valid_hrv["rmssd_ms"]
    result, errors = validate_hrv_payload(valid_hrv)
    assert result is None

# Test Posture

def test_posture_valid(valid_posture):
    result, errors = validate_posture_payload(valid_posture)
    assert errors is None
    assert result is not None

def test_posture_inclination_over_90(valid_posture):
    valid_posture["trunk_inclination_deg"] = 95.0
    result, errors = validate_posture_payload(valid_posture)
    assert result is None

def test_posture_load_score_boundary(valid_posture):
    valid_posture["postural_load_score"] = 100.0 # upper limit
    result, errors = validate_posture_payload(valid_posture)
    assert errors is None # 100.0 valid (in_range allows boundary values)

def test_posture_activity_level_out_of_range(valid_posture):
    valid_posture["activity_level"] = 1.5 # normalized, max = 1.0
    result, errors = validate_posture_payload(valid_posture)
    assert result is None