import os

MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
OPERATOR_ID = os.getenv("OPERATOR_ID", "operator_001")
PUBLISH_INTERVAL_SEC = float(os.getenv("PUBLISH_INTERVAL_SEC", 1.0))  # seconds

# Topic MQTT raw
TOPIC_HR_RR = f"iot/{OPERATOR_ID}/raw/hr_rr"
TOPIC_SPO2 = f"iot/{OPERATOR_ID}/raw/spo2"
TOPIC_ACC = f"iot/{OPERATOR_ID}/raw/accelerometer"

# Physiological parameter baseline (operator at rest simulation)
BASELINE_HR = 70  # beats per minute
BASELINE_SPO2 = 98  # percentage
BASELINE_RR = 857.0 # ms (derived from 70 bpm: 60000 ms / 70 bpm)

# Anomaly injection probability
ANOMALY_PROBABILITY = 0.05 # 5%