import json
import logging
import threading
import asyncio
import paho.mqtt.client as mqtt
from config import (
    MQTT_BROKER, MQTT_PORT, OPERATOR_ID,
    TOPIC_AGG_HRV, TOPIC_AGG_POSTURE,
    TOPIC_DT_STATE, TOPIC_DT_ALERTS
)

logger = logging.getLogger("MQTTManager")

class MQTTManager:
    """
    It manages MQTT connection from backend side.

    Thread-safe patterns for FastAPI + paho-mqtt:
    - paho-mqtt runs in a separated thread (loop_start)
    - messages are put in a asyncio.Queue
    - FastAPI consumes the queue from async event loop
    - in that way there are never blocking calls in the uvicorn event loop
    
    It publishes Digital Twin state messages towards 
    twin/state and twin/alerts topics
    """

    def __init__(self, loop:asyncio.AbstractEventLoop):
        self.loop = loop
        self.message_queue: asyncio.Queue = asyncio.Queue()
        self.client = self._create_client()
        self._connected = threading.Event()
    
    def _create_client(self) -> mqtt.Client:
        client = mqtt.Client(
            client_id=f"backend_{OPERATOR_ID}",
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2
        )
        client.on_connect = self._on_connect
        client.on_message = self._on_message
        client.on_disconnect = self._on_disconnect
        return client

    def _on_connect(self, client, userdata, flags, rc, properties):
        if rc == 0:
            logger.info("Backend MQTT connected")
            client.subscribe(TOPIC_AGG_HRV, qos=1)
            client.subscribe(TOPIC_AGG_POSTURE, qos=1)
            self._connected.set()
            logger.info(
                f"Subscribed to: {TOPIC_AGG_HRV}, {TOPIC_AGG_POSTURE}"
            )
        else:
            logger.error(f"MQTT connection failed: {rc}")
    
    def _on_disconnect(self, client, userdata, flags, rc, properties):
        logger.warning("Backend MQTT disconnected")
        self._connected.clear()
    
    def _on_message(self, client, userdata, msg):
        """
        Synchronous callback from paho-mqtt - DO NOT USE AWAIT HERE.
        It uses call_soon_threadsafe to put the message in the asyncio queue.
        """
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            envelope = {
                "topic": msg.topic,
                "payload": payload
            }
            # Bridge synchronous -> asynchronous
            self.loop.call_soon_threadsafe(
                self.message_queue.put_nowait, envelope
            )
        except json.JSONDecodeError as e:
            logger.error(f"Payload malformed on {msg.topic}: {e}")
        except Exception as e:
            logger.error(f"Error _on_message: {e}")
        
    def publish_twin_state(self, state: dict):
        """Publishes Digital Twin state to broker."""
        try:
            self.client.publish(
                TOPIC_DT_STATE,
                json.dumps(state),
                qos=1
            )
        except Exception as e:
            logger.error(f"Error publishing twin state: {e}")
    
    def publish_alert(self, alert: dict):
        """Publishes a clinical alert to broker."""
        try:
            self.client.publish(
                TOPIC_DT_ALERTS,
                json.dumps(alert),
                qos=1
            )
            logger.warning(
                f"ALERT published: {alert.get('alert_type')} - "
                f"level: {alert.get('alert_level')}"
            )
        except Exception as e:
            logger.error(f"Error publishing alert: {e}")
    
    def start(self):
        """Connects to borker and starts MQTT loop in a separate thread."""
        self.client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        self.client.loop_start()
        # Awaits connection before returning control
        connected = self._connected.wait(timeout=10)
        if not connected:
            logger.error(
                "Timeout waiting for MQTT connection - "
                "is broker reachable?"
            )
    
    def stop(self):
        self.client.loop_stop()
        self.client.disconnect()
        logger.info("MQTT Manager stopped")