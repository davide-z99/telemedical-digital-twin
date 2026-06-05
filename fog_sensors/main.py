import threading
import time
import logging
from sensor_hr_spo2 import HRSpo2Sensor
from sensor_accelerometer import AccelerometerSensor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)

if __name__ == "__main__":
    hr_spo2_sensor = HRSpo2Sensor()
    acc_sensor = AccelerometerSensor()

    t1 = threading.Thread(target=hr_spo2_sensor.run, daemon=True)
    t2 = threading.Thread(target=acc_sensor.run, daemon=True)

    t1.start()
    t2.start()

    logging.info("Fog sensors are running. Waiting...")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logging.info("Shutting down fog sensors...")