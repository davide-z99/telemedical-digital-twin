import json
import time
import logging
import threading
import paho.mqtt.client as mqtt
from config import (
    MQTT_BROKER, MQTT_PORT, OPERATOR_ID,
    AGGREGATION_WINDOW_SEC, RMSSD_WINDOW_BEATS,
    TOPIC_RAW_HR_RR, TOPIC_RAW_SPO2, TOPIC_RAW_ACC,
    TOPIC_AGG_HRV, TOPIC_AGG_POSTURE
)
from hrv_engine import HRVEngine
from posture_engine import PostureEngine

logging.basicConfig(
    level = logging.INFO,
    format = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger("EdgeGateway")

class EdgeGateway:
    """
    Gateway between fog sensors and backend cloud.

    Responsabilities:
    1. Subscribing to raw topic from fog layer
    2. Data collection on sliding window
    3. HRV metrics computation (RMSSD, SDNN, LF/HF) by means of HRVEngine
    4. Postural load computation by means of PostureEngine
    5. Aggregated data publication towards backend every AGGREGATION_WINDOW_SEC
    6. First pre-validation: discharge of out of range samples before sending them to backend
    """

    # Physiological acceptable range - pre-filter before Pandera evaluation
    RR_MIN_MS = 300.0
    RR_MAX_MS = 1600.0
    SPO2_MIN = 85.0
    ACC_MAX_MG = 6000.0

    def __init__(self):
        self.hrv_engine = HRVEngine(RMSSD_WINDOW_BEATS)
        self.posture_engine = PostureEngine()
        self.spo2_buffer = []
        self.lock = threading.Lock()
        self.client = self._create_mqtt_client()

    def _create_mqtt_client(self) -> mqtt.Client:
        client = mqtt.Client(
            client_id = f"edge_gateway_{OPERATOR_ID}",
            callback_api_version = mqtt.CallbackAPIVersion.VERSION2
        )
        client.on_connect = self._on_connect
        client.on_message = self._on_message
        client.on_disconnect = self. _on_disconnect
        client.connect(MQTT_BROKER, MQTT_PORT, keepalive = 60)
        return client

    def _on_connect(self, client, userdata, flags, rc, properties):
        if rc == 0:
            logger.info("Gateway connected to MQTT broker")
            # subscription to all raw topics
            client.subscribe(TOPIC_RAW_HR_RR, qos=1)
            client.subscribe(TOPIC_RAW_SPO2, qos=1)
            client.subscribe(TOPIC_RAW_ACC, qos=1)
            logger.info(
                f"Subscribed to: {TOPIC_RAW_HR_RR}, "
                f"{TOPIC_RAW_SPO2}, {TOPIC_RAW_ACC}"
            )
        else:
            logger.error("Connection failed, reason code: {rc}")
        
    def _on_disconnect(self, client, userdata, flags, rc, properties):
        logger.warning("Gateway disconnected from MQTT broker")
    
    def _on_message(self, client, userdata, msg):
        """Incoming message router for topic."""
        try:
            payload = json.loads(msg.payload.decode('utf-8'))
            topic = msg.topic

            if topic == TOPIC_RAW_HR_RR:
                self._handle_hr_rr(payload)
            elif topic == TOPIC_RAW_SPO2:
                self._handle_spo2(payload)
            elif topic == TOPIC_RAW_ACC:
                self._handle_acc(payload)
        except json.JSONDecodeError as e:
            logger.error(f"Payload not valid on {msg.topic}: {e}")
        except Exception as e:
            logger.error(f"Errore _on_message: {e}")

# SINGLE TOPIC HANDLER
    def _handle_hr_rr(self, payload: dict):
        rr = payload.get("rr_interval_ms")
        if rr is None:
            return
        
        # Physiological pre-filter to gateway - before Pandera
        if not (self.RR_MIN_MS <= rr <= self.RR_MAX_MS):
            logger.warning(
                f"RR interval out of pre-filter range: {rr} ms - wasted"
            )
            return
        
        with self.lock:
            self.hrv_engine.add_rr(rr)

    def _handle_spo2(self, payload: dict):
        spo2 = payload.get("spo2_percent")
        if spo2 is None:
            return
        
        if spo2 < self.SPO2_MIN:
            logger.warning(f"Pre-filter SpO2 critical: {spo2} - wasted")
            return

        with self.lock:
            self.spo2_buffer.append(spo2)

    def _handle_acc(self, payload: dict):
        acc_x = payload.get("acc_x_mg")
        acc_y = payload.get("acc_y_mg")
        acc_z = payload.get("acc_z_mg")
        mag = payload.get("magnitude_mg")

        if None in (acc_x, acc_y, acc_z, mag):
            return
        
        if mag > self.ACC_MAX_MG:
            logger.warning(f"Anomaly accelerometer magnitude: {mag} milli-g - wasted")
            return
        
        with self.lock:
            self.posture_engine.add_sample(acc_x, acc_y, acc_z, mag)

# AGGREGATED PUBLICATION
    def _publish_hrv_aggregated(self):
        """It computes and publishes aggregated HRV metrics"""
        with self.lock:
            hrv_metrics = self.hrv_engine.compute_all()
            spo2_values = list(self.spo2_buffer)
            self.spo2_buffer.clear()

        if hrv_metrics is None:
            logger.info("HRV: window still not full, skip publication.")
            return
        
        mean_spo2 = round(
            float(sum(spo2_values) / len(spo2_values)), 1
        ) if spo2_values else None

        lf_hf = hrv_metrics.get("lf_hf_ratio") or {}

        payload = {
            "operator_id":          OPERATOR_ID,
            "timestamp_ms":         int(time.time() * 1000),
            "rmssd_ms":             hrv_metrics["rmssd_ms"],
            "sdnn_ms":              hrv_metrics["sdnn_ms"],
            "mean_rr_ms":           hrv_metrics["mean_rr_ms"],
            "mean_hr_bpm":          hrv_metrics["mean_hr_bpm"],
            "lf_hf_ratio":          lf_hf.get("lf_hf_ratio"),
            "lf_power":             lf_hf.get("lf_power"),
            "hf_power":             lf_hf.get("hf_power"),
            "lf_hf_is_estimated":   True,
            "mean_spo2_percentage": mean_spo2,
            "window_beats":         hrv_metrics["window_size"],
            "source":               "edge_gaateway_v1"
        }

        self.client.publish(TOPIC_AGG_HRV, json.dumps(payload), qos=1)
        rmssd = hrv_metrics["rmssd_ms"]
        hr = hrv_metrics["mean_hr_bpm"]
        logger.info(
            f"HRV published -> RMSSD: {rmssd} ms | "
            f"HR: {hr} bpm | "
            f"SpO2: {mean_spo2}%"
        )

    def _publish_posture_aggregated(self):
        """It computes and pubishes aggregated postural metrics"""
        with self.lock:
            posture_metrics = self.posture_engine.compute_all()

        if posture_metrics is None:
            logger.info("Posture: window still not full, skip publication.")
            return

        payload = {
            "operator_id":           OPERATOR_ID,
            "timestamp_ms":          int(time.time() * 1000),
            "trunk_inclination_deg": posture_metrics["trunk_inclination_deg"],
            "activity_level":        posture_metrics["activity_level"],
            "postural_load_score":   posture_metrics["postural_load_score"],
            "mean_acc_x_mg":         posture_metrics["mean_acc_x_mg"],
            "mean_acc_z_mg":         posture_metrics["mean_acc_z_mg"],
            "mean_magnitude_mg":     posture_metrics["mean_magnitude_mg"],
            "source":                "edge_gateway_v1"
        }

        self.client.publish(TOPIC_AGG_POSTURE, json.dumps(payload), qos=1)
        trunk_inclination_deg = posture_metrics['trunk_inclination_deg']
        postural_laod_score = posture_metrics['postural_load_score']
        logger.info(
            f"Posture published → inclination: "
            f"{trunk_inclination_deg}° | "
            f"load: {postural_laod_score}/100"
        )
    
    def _aggregation_loop(self):
        """
        Separated loop that publishes aggregated data every
        AGGREGATION_WINDOW_SEC seconds.
        It runs in a dedicated thread to avoid blocking MQTT loop.
        """
        logger.info(
            f"Aggregation loop started"
            f"(interval: {AGGREGATION_WINDOW_SEC}s)"
        )

        while True:
            time.sleep(AGGREGATION_WINDOW_SEC)
            self._publish_hrv_aggregated()
            self._publish_posture_aggregated()
    
    def run(self):
        """Start the gateway: MQTT loop + aggregation thread."""
        logger.info("Edge Gateway starting...")
        time.sleep(3) # waiting for broker

        # Aggregation thread separated from MQTT loop
        agg_thread = threading.Thread(
            target=self._aggregation_loop, daemon=True
        )
        agg_thread.start()

        # Blocking MQTT loop (handling of on_message in this thread)
        self.client.loop_forever()

if __name__ == "__main__":
    gateway = EdgeGateway()
    gateway.run()
