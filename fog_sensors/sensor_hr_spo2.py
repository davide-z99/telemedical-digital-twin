import json
import time
import logging
import numpy as np
import paho.mqtt.client as mqtt
from config import (
    MQTT_BROKER, MQTT_PORT, OPERATOR_ID,
    PUBLISH_INTERVAL_SEC, TOPIC_HR_RR, TOPIC_SPO2,
    BASELINE_HR, BASELINE_RR, BASELINE_SPO2,
    ANOMALY_PROBABILITY
)

logger = logging.getLogger("HRSpo2Sensor")

class HRSpo2Sensor:
    """
    Simulates a wearable sensor that measures:
    - Heart Rate (HR) in beats per minute
    - RR interval (ms) - time between heartbeats
    - SpO2 (%)

    The model use Ornstein-Uhlenbeck process to simulate reliable HRV:
    dX = theta * (mu - X) * dt + sigma * dW
    where:
    - X is the current RR interval
    - theta, mu and sigma are positive constants (or non random time functions)
    - dW is the Wiener process
    """

    # Ornstein-Uhlenbeck parameters
    OU_THETA = 0.3 # Speed of mean reversion
    OU_SIGMA = 30.0 # Volatility (ms)

    def __init__(self):
        self.rr_current = BASELINE_RR
        self.spo2_current = BASELINE_SPO2
        self.client = self._create_mqtt_client()

    def _create_mqtt_client(self) -> mqtt.Client:
        client = mqtt.Client(
            client_id=f"fog_hr_spo2_{OPERATOR_ID}",
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2
        )
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        client.loop_start()
        return client

    def _on_connect(self, client, userdata, flags, rc, properties):
        if rc == 0:
            logger.info("HR/Spo2 Sensor connected to MQTT broker successfully")
        else:
            logger.error(f"Failed to connect to MQTT broker, return code {rc}")

    def _on_disconnect(self, client, userdata, flags, rc, properties):
        logger.warning("HR/Spo2 Sensor disconnected from MQTT broker. Attempting to reconnect...")
    
    def _next_rr_interval(self) -> float:
        """
        It generates the next RR interval using the Ornstein-Uhlenbeck process.
        it simulates the natural variability of the heart rate (HRV).
        """
        dt = PUBLISH_INTERVAL_SEC
        dW = np.random.normal(0, np.sqrt(dt)) # Wiener process increment
        self.rr_current += (
            self.OU_THETA * (BASELINE_RR - self.rr_current) * dt + self.OU_SIGMA *dW
        )
        # Physiological clamping: RR intervals cannot be out of human physiology range
        self.rr_current = np.clip(self.rr_current, 400, 1500) # 40 bpm to 150 bpm range
        return round(float(self.rr_current), 2)

    def _next_spo2(self) -> float:
        """
        SpO2 slowly varies with a small gaussian noise
        """
        noise = np.random.normal(0, 0.2)
        self.spo2_current = np.clip(self.spo2_current + noise, 90.0, 100.0) # Clamp between 90% and 100%
        return round(float(self.spo2_current), 1)
    
    def _inject_anomaly_hr(self, rr: float) -> float:
        """
        Occasionally injects an anomly value to test
        the validation pipeline at the end.
        Types: spike (RR too low), flatline (RR too high), NaN (out of range).
        """
        anomaly_type = np.random.choice(["spike", "flatline", "out_of_range"])
        if anomaly_type == "spike":
            logger.debug("Injecting HR anomaly: RR spike")
            return round(np.random.uniform(200, 350), 2) # Too low
        elif anomaly_type == "flatline":
            logger.debug("Injecting HR anomaly: RR flatline")
            return round(np.random.uniform(1500, 2000), 2) # Too high
        else:
            logger.debug("Injecting HR anomaly: RR out_of_range")
            return round(np.random.uniform(160, 200), 2) # Extreme tachycardia

    def run(self):
        logger.info(f"Starting publishing HR/SpO2 on topic: {TOPIC_HR_RR}, {TOPIC_SPO2}")
        time.sleep(2) # Wait that borker is ready

        while True:
            try:
                rr = self._next_rr_interval()
                spo2 = self._next_spo2()

                # Anomaly injection with probability ANOMALY_PROBABILITY
                if np.random.rand() < ANOMALY_PROBABILITY:
                    rr = self._inject_anomaly_hr(rr)

                hr_instant = round(60000 / rr, 1) # Convert RR interval to HR in bpm

                # Payload HR + RR interval
                payload_hr = {
                    "operator_id": OPERATOR_ID,
                    "timestamp_ms": int(time.time() * 1000),
                    "heart_rate_bmp": hr_instant,
                    "rr_interval_ms": rr,
                    "source": "wearable_simulation_v1"
                }

                # Separated payload SpO2 (frequency lower in real devices,
                # but for simplicity we publish same interval)
                payload_spo2 = {
                    "operator_id2": OPERATOR_ID,
                    "timestamp_ms": int(time.time() * 1000),
                    "spo2_percent": spo2,
                    "source": "wearable_simulation_v1"
                }

                self.client.publish(TOPIC_HR_RR, json.dumps(payload_hr), qos=1)
                self.client.publish(TOPIC_SPO2, json.dumps(payload_spo2), qos=1)

                logger.debug(
                    f"Published -> HR: {hr_instant} bpm | "
                    f"RR: {rr} ms | SpO2: {spo2}%"
                )

            except Exception as e:
                logger.error(f"Error in HR/SpO2 publishing loop: {e}")

            time.sleep(PUBLISH_INTERVAL_SEC)