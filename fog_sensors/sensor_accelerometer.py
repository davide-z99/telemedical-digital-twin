import json
import time
import logging
import numpy as np
import paho.mqtt.client as mqtt
from config import (
    MQTT_BROKER, MQTT_PORT, OPERATOR_ID,
    PUBLISH_INTERVAL_SEC, TOPIC_ACC,
    ANOMALY_PROBABILITY
)

logger = logging.getLogger("AccelerometerSensor")

# Posture labels: (acc_x_mean, acc_y_mean, acc_z_mean) in mg (1g = 1000mg)
# Convention: z axis points upwards, x and y are horizontal
POSTURE_PROFILES = {
    "upright": (0.0, 0.0, 1000.0),    # Standing/sitting straight
    "leaning": (200.0, 0.0, 980.0),   # Slightly leaning forward (i.e. at PC)
    "bent": (450.0, 0.0, 890.0),      # swayback posture (e.g. slouching)
    "dynamic": (0.0, 0.0, 900.0),     # Dynamic movement (e.g. walking, exercising)
}

class AccelerometerSensor:
    """
    Simulates a 3-axis accelerometer sensor (IMU) that is attached to the patient's torso.
    It generates posture data with a realistic gaussian noise.
    It changes posture every 30 seconds to simulate different activities (e.g. sitting, standing, walking).
    """

    NOISE_STD_MG = 15.0           # Standard deviation of noise in mg
    POSTURE_CHANGE_INTERVAL = 30  # seconds between posture changes

    def __init__(self):
        self.current_posture = "upright"
        self.posture_timer = 0
        self.client = self._create_mqtt_client()

    def _create_mqtt_client(self) -> mqtt.Client:
        client = mqtt.Client(
            client_id=f"fog_acc_{OPERATOR_ID}",
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2
        )
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        client.loop_start()
        return client

    def _on_connect(self, client, userdata, flags, rc, properties):
        if rc == 0:
            logger.info("Accelerometer sensor connected to MQTT broker successfully")
        else:
            logger.error(f"Connection failed, rc: {rc}")
        
    def _on_disconnect(self, client, userdata, rc, properties):
        logger.warning(f"Accelerometer sensor disconnected from MQTT broker. Trying to reconnect...")

    def _maybe_change_posture(self):
        """
        It randomly changes posture every POSTURE_CHANGE_INTERVAL seconds.
        """
        self.posture_timer += PUBLISH_INTERVAL_SEC
        if self.posture_timer >= self.POSTURE_CHANGE_INTERVAL:
            self.posture_timer = 0
            self.current_posture = np.random.choice(list(POSTURE_PROFILES.keys()))
            logger.info(f"Accelerometer sensor changed posture to: {self.current_posture}")

    def _next_acc_sample(self) -> tuple[float, float, float]:
        """
        It adds gaussian noise to the current posture profile
        """
        base_x, base_y, base_z = POSTURE_PROFILES[self.current_posture]
        noise = np.random.normal(0, self.NOISE_STD_MG, 3)
        acc_x = round(float(base_x + noise[0]), 2)
        acc_y = round(float(base_y + noise[1]), 2)
        acc_z = round(float(base_z + noise[2]), 2)
        return acc_x, acc_y, acc_z

    def _inject_anomaly_acc(self) -> tuple[float, float, float]:
        """
        It simulates a fall or a sudden impact (peak > 4g on one axis).
        """
        logger.debug("Anomaly injected: impact/fall accelerometer")
        return (
            round(float(np.random.uniform(3000, 5000)), 2),  # acc_x
            round(float(np.random.uniform(-500, 500)), 2),  # acc_y
            round(float(np.random.uniform(-500, 500)), 2)   # acc_z
        )

    def run(self):
        logger.info(f"Starting publishing accelerometer data to topic: {TOPIC_ACC}")
        time.sleep(2)

        while True:
            try:
                self._maybe_change_posture()

                if np.random.rand() < ANOMALY_PROBABILITY:
                    acc_x, acc_y, acc_z = self._inject_anomaly_acc()
                    anomaly_flag = True
                else:
                    acc_x, acc_y, acc_z = self._next_acc_sample()
                    anomaly_flag = False

                # Vector magnitude of acceleration
                magnitude = round(
                    float(np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)), 2
                )

                payload = {
                    "operator_id": OPERATOR_ID,
                    "timestamp": int(time.time() * 1000),
                    "acc_x": acc_x,
                    "acc_y": acc_y,
                    "acc_z": acc_z,
                    "magnitude_mg": magnitude,
                    "posture_label": self.current_posture,
                    "anomaly_injected": anomaly_flag,
                    "source": "imu_simulation_v1"
                }

                self.client.publish(TOPIC_ACC, json.dumps(payload), qos=1)
                logger.debug(
                    f"Published -> posture: {self.current_posture} | "
                    f"mag: {magnitude} mg"
                )

            except Exception as e:
                logger.error(f"Error in accelerometer sensor loop: {e}")

            time.sleep(PUBLISH_INTERVAL_SEC)