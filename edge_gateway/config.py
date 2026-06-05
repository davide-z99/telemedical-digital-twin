import os

MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
OPERATOR_ID = os.getenv("OPERATOR_ID", "operator_001")

AGGREGATION_WINDOW_SEC = int(os.getenv("AGGREGATION_WINDOW_SEC", 10))
RMSSD_WINDOW_BEATS = int(os.getenv("RMSSD_WINDOW_BEATS", 20))

# Incoming MQTT topics
TOPIC_RAW_HR_RR = f"iot/{OPERATOR_ID}/raw/hr_rr"
TOPIC_RAW_SPO2 = f"iot/{OPERATOR_ID}/raw/spo2"
TOPIC_RAW_ACC = f"iot/{OPERATOR_ID}/raw/accelerometer"

# Outgoing MQTT topics
TOPIC_AGG_HRV = f"iot/{OPERATOR_ID}/aggregated/hrv"
TOPIC_AGG_POSTURE = f"iot/{OPERATOR_ID}/aggregated/posture"