import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from config import OPERATOR_ID, TOPIC_AGG_HRV, TOPIC_AGG_POSTURE
from mqtt_manager import MQTTManager
from influx_writer import InfluxWriter
from validator import validate_hrv_payload, validate_posture_payload
from digital_twin import OperatorTwin

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger("Backend")

# Handling WebSocket active connections
class ConnectionManager:
    """Handles broadcasting to all WebSocket clients connected"""

    def __init__(self):
        self.active: list[WebSocket] = []
    
    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)
        logger.info(
            f"WebSocket connected. Active clients: {len(self.active)}"
        )
    
    def disconnect(self, ws: WebSocket):
        self.active.remove(ws)
        logger.info(
            f"WebSocket disconnected. Active clients: {len(self.active)}"
        )

    async def broadcast(self, message: dict):
        """Sends to all conected clients, removes those that are disconnected"""
        disconnected = []
        for ws in self.active:
            try:
                await ws.send_json(message)
            except Exception:
                disconnected.append(ws)
        for ws in disconnected:
            self.active.remove(ws)

ws_manager = ConnectionManager()
mqtt_mgr: MQTTManager = None
influx: InfluxWriter = None
twin: OperatorTwin = None

# Lifespan: startup and shutdwon
@asynccontextmanager
async def lifespan(app: FastAPI):
    global mqtt_mgr, influx, twin

    logger.info("Backend starting up...")

    influx = InfluxWriter()
    twin = OperatorTwin(operator_id=OPERATOR_ID)
    loop = asyncio.get_event_loop()
    mqtt_mgr = MQTTManager(loop=loop)
    mqtt_mgr.start()

    # Asynchronous task to consume MQTT queue
    consumer_task = asyncio.create_task(message_consumer())
    logger.info("Backend ready")

    yield # application is running

    logger.info("Backend shutting down...")
    consumer_task.cancel()
    mqtt_mgr.stop()
    influx.close()

app = FastAPI(
    title="Medical Device Digital Twein",
    description="Operator's ergonomy and stress monitoring at real time",
    version="1.0.0",
    lifespan=lifespan
)

# MQTT message consumer
async def message_consumer():
    """
    Consumes messages from asyncio.Queue filled by MQTTManager.
    Executes: validation -> Digital Twin -> InfluxDB -> WebSocket broadcast.
    """
    logger.info("Message consumer started")

    while True:
        try:
            envelope = await mqtt_mgr.message_queue.get()
            topic = envelope["topic"]
            payload = envelope["payload"]

            if topic == TOPIC_AGG_HRV:
                await process_hrv(payload)
            elif topic == TOPIC_AGG_POSTURE:
                await process_posture(payload)
        
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Error in message_consumer: {e}")

async def process_hrv(payload: dict):
    """Complete pipeline for HRV aggregated message."""

    # 1. Pandera validation
    validated, errors = validate_hrv_payload(payload)

    if errors:
        logger.warning(f"HRV validation failed: {errors}")
        influx.write_validation_error({
            "operator_id": payload.get("operator_id", "unknown"),
            "topic":       TOPIC_AGG_HRV,
            "error_type":  "schema_violation",
            "details":     errors,
            "raw_payload": payload
        })
        await ws_manager.broadcast({
            "type":    "validation_error",
            "topic":   TOPIC_AGG_HRV,
            "errors":  errors,
            "payload": payload
        })
        return

    # 2. Digital Twin update
    twin_state = twin.update_hrv(validated)

    # 3. Write to InfluxDB
    influx.write_hrv(validated)
    influx.write_twin_state(twin_state)

    # 4. Publishes Digital Twin state to MQTT broker
    mqtt_mgr.publish_twin_state(twin_state)

    # 5. Alerting if necessary
    if twin_state["alert_active"]:
        alert = twin.build_alert(twin_state)
        mqtt_mgr.publish_alert(alert)
        await ws_manager.broadcast({
            "type": "alert",
            "alert": alert
        }) 
    
    # 6. Broadcast WebSocket to connected clients
    await ws_manager.broadcast({
        "type":       "hrv_update",
        "payload":    validated,
        "twin_state": twin_state
    })

async def process_posture(payload: dict):
    """Complete pipeline for aggregated postural message."""

    validated, errors = validate_posture_payload(payload)

    if errors:
        logger.warning(f"Posture validation failed: {errors}")
        influx.write_validation_error({
            "operator_id": payload.get("operator_id", "unknown"),
            "topic":       TOPIC_AGG_POSTURE,
            "error_type":  "schema_violation",
            "details":     errors,
            "raw_payload": payload
        })
        return

    twin_state = twin.update_posture(validated)
    influx.write_posture(validated)
    influx.write_twin_state(twin_state)

    await ws_manager.broadcast({
        "type":       "posture_update",
        "payload":    validated,
        "twin_state": twin_state
    })


# REST Endpoints
@app.get("/health")
async def health():
    return {"state": "ok", "operator_id": OPERATOR_ID}


@app.get("/twin/state")
async def get_twin_state():
    """Returns the latest digital twin state."""
    if twin is None:
        return JSONResponse(status_code=503, content={"error": "Digital Twin not initialized"})
    return twin.get_state()


@app.get("/digital_twin/history")
async def get_twin_history():
    """Returns history of last N digital twin state."""
    if twin is None:
        return JSONResponse(status_code=503, content={"error": "Digital Twin not initialized"})
    return {"history": twin.get_history()}


# WebSocket Endpoint
@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket):
    """
    WebSocket for operator state live streaming.
    Clients (e.g. Grafana, custom dashboards) connect here to
    receive real-time updates.
    """
    await ws_manager.connect(websocket)
    try:
        # It immediately sends current state to new client
        if twin:
            await websocket.send_json({
                "type": "initial_state",
                "state": twin.get_state()
            })
        
        # Keep the connection open
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)