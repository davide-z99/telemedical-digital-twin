import logging
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
from config import INFLUX_URL, INFLUX_TOKEN, INFLUX_ORG, INFLUX_BUCKET

logger = logging.getLogger("InfluxWriter")

class InfluxWriter:
    """
    It handles writing biomedical metrics on InfluxDB.

    Used measurements:
    - hrv_metrics : HRV data aggregated by the gateway
    - posture_metrics : postural data aggregated by the gateway
    - twin_state : computed digital twin state
    - validation_log : Pandera validation error logs
    """

    def __init__(self):
        self.client = InfluxDBClient(
            url=INFLUX_URL,
            token=INFLUX_TOKEN,
            org=INFLUX_ORG
        )
        self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
        logger.info(f"InfluxWriter connected to {INFLUX_URL}")

    def write_hrv(self, data: dict):
        try:
            point = (
                Point("hrv_metrics")
                .tag("operator_id", data["operator_id"])
                .tag("source",      data.get("source", "unknown"))
                .field("rmssd_ms",          data["rmssd_ms"])
                .field("sdnn_ms",           data["sdnn_ms"])
                .field("mean_hr_bpm",       data["mean_hr_bpm"])
                .field("mean_rr_ms",        data["mean_rr_ms"])
                .field("mean_spo2_percentage", data.get("mean_spo2_percentage") or 0.0)
                .field("lf_hf_ratio",       data.get("lf_hf_ratio") or 0.0)
                .field("lf_power",          data.get("lf_power") or 0.0)
                .field("hf_power",          data.get("hf_power") or 0.0)
            )
            self.write_api.write(bucket=INFLUX_BUCKET, record=point)
            rmssd = data['rmssd_ms']
            logger.debug(f"HRV data written to InfluxDB: RMSSD={rmssd} ms")
        except Exception as e:
            logger.error(f"Error writing HRV data to InfluxDB: {e}")

    def write_posture(self, data: dict):
        try:
            point = (
                Point("posture_metrics")
                .tag("operator_id", data["operator_id"])
                .tag("source",      data.get("source", "unknown"))
                .field("trunk_inclination_deg", data["trunk_inclination_deg"])
                .field("activity_level",        data["activity_level"])
                .field("postural_load_score",   data["postural_load_score"])
                .field("mean_magnitude_mg",     data["mean_magnitude_mg"])
            )
            self.write_api.write(bucket=INFLUX_BUCKET, record=point)
            trunk_inclination_deg = data['trunk_inclination_deg']
            logger.debug(f"Posture data written to InfluxDB: Trunk Inclination={trunk_inclination_deg}°")
        except Exception as e:
            logger.error(f"Error writing posture data to InfluxDB: {e}")

    def write_twin_state(self, data: dict):
        try:
            point = (
                Point("twin_state")
                .tag("operator_id", data["operator_id"])
                .tag("alert_level", data.get("alert_level", "none"))
                .field("fatigue_score",      data["fatigue_score"])
                .field("stress_index",       data["stress_index"])
                .field("postural_load",      data["postural_load"])
                .field("composite_score",    data["composite_score"])
                .field("alert_active",       int(data["alert_active"]))
            )
            self.write_api.write(bucket=INFLUX_BUCKET, record=point)
        except Exception as e:
            logger.error(f"Error writing digital twin state to InfluxDB: {e}")
    
    def write_validation_error(self, data: dict):
        try:
            point = (
                Point("validation_log")
                .tag("operator_id",  data.get("operator_id", "unknown"))
                .tag("topic",        data.get("topic", "unknown"))
                .tag("error_type",   data.get("error_type", "unknown"))
                .field("error_details", str(data.get("details", "")))
                .field("raw_payload",   str(data.get("raw_payload", "")))
            )
            self.write_api.write(bucket=INFLUX_BUCKET, record=point)
        except Exception as e:
            logger.error(f"Error writing validation error log to InfluxDB: {e}")
    
    def close(self):
        self.client.close()