import os
from dotenv import load_dotenv

load_dotenv()

MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
OPERATOR_ID = os.getenv("OPERATOR_ID", "operator_001")

INFLUX_URL = os.getenv("INFLUX_URL", "http://localhost:8086")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN", "")
INFLUX_ORG = os.getenv("INFLUX_ORG", "medical_device")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET", "operator_metrics")

# Aggregated topics incoming from gateway
TOPIC_AGG_HRV = f"iot/{OPERATOR_ID}/aggregated/hrv"
TOPIC_AGG_POSTURE = f"iot/{OPERATOR_ID}/aggregated/posture"

# Digital Twin state topic outgoing
TOPIC_DT_STATE = f"iot/{OPERATOR_ID}/twin/state"
TOPIC_DT_ALERTS = f"iot/{OPERATOR_ID}/twin/alerts"