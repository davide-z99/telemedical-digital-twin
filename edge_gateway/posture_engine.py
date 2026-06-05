import numpy as np
from collections import deque
import logging

logger = logging.getLogger("PostureEngine")

class PostureEngine:
    """
    It estimates the postural load starting from accelerometer data.

    Computed metrics:
    - trunk_inclination_deg : the angle of the trunk with respect to the vertical axis (in degrees).
    - activity_level        : activity level (0=static, 1=dynamic).
    - postural_load_score   : score 0-100 (0=optimal, 100=critical).

    The angle is computed by x component of the accelerometer with respect to the vertical axis (z-axis), using the formula:
        theta = arctan(acc_x / acc_z) * (180 / pi)
    """

    WINDOW_SIZE = 10 # samples for postural aggregation

    # Thresholds for postural_load_score
    INCLINATION_OPTIMAL = 10.0  # degrees - neutral posture
    INCLINATION_MODERATE = 30.0 # degrees - attention
    INCLINATION_CRITICAL = 45.0 # degrees - lower back risk

    def __init__(self):
        self.acc_window: deque = deque(maxlen=self.WINDOW_SIZE)
    
    def add_sample(self, acc_x: float, acc_y: float, acc_z: float, magnitude: float):
        self.acc_window.append({
            "x": acc_x, "y": acc_y,
            "z": acc_z, "mag": magnitude
        })

    def is_ready(self) -> bool:
        return len(self.acc_window) >= self.WINDOW_SIZE

    def compute_trunk_inclination(self, mean_x: float, mean_z: float) -> float:
        """
        Trunk forward lean angle.
        UM: degrees. Expected range: 0° (upright) -> 90° (horizontal)
        """
        # Division for zero avoidance
        if abs(mean_z) < 1e-6:
            return 90.0
        angle = np.degrees(np.arctan(abs(mean_x) / abs(mean_z)))
        return round(float(angle), 2)

    def compute_activity_level(self, magnitudes: np.ndarray) -> float:
        """
        Activity level based on magnitude variance.
        0.0 = completely static, 1.0 = very dynamic.
        Normalized on an empirical range [0, 50000] mg^2.
        """
        variance = float(np.var(magnitudes))
        activity = min(variance / 50000.0, 1.0)
        return round(activity, 3)
    
    def compute_postural_load_score(self, inclination_deg: float, activity_level: float) -> float:
        """
        Composite score 0-100 that combines inclination and activity.
        Piecewise linear formula on the slope, modulated by activity.
        """
        if inclination_deg <= self.INCLINATION_OPTIMAL:
            base_score = inclination_deg / self.INCLINATION_OPTIMAL * 20.0
        elif inclination_deg <= self.INCLINATION_MODERATE:
            base_score = 20.0 + (
                (inclination_deg - self.INCLINATION_OPTIMAL) / 
                (self.INCLINATION_MODERATE - self.INCLINATION_OPTIMAL) * 40.0
            )
        else:
            base_score = 60.0 + (
                min(inclination_deg, self.INCLINATION_CRITICAL)
                - self.INCLINATION_MODERATE
            ) / (self.INCLINATION_CRITICAL - self.INCLINATION_MODERATE) * 40.0
        
        # The dynamic activity slightly increase the load
        composite = base_score * (1 + 0.2 * activity_level)
        return round(min(float(composite), 100.0), 2)
    
    def compute_all(self) -> dict | None:
        if not self.is_ready():
            return None
        
        samples = list(self.acc_window)
        xs = np.array([s["x"] for s in samples])
        ys = np.array([s["y"] for s in samples])
        zs = np.array([s["z"] for s in samples])
        mags = np.array([s["mag"] for s in samples])

        mean_x = float(np.mean(xs))
        mean_z = float(np.mean(zs))

        inclination = self.compute_trunk_inclination(mean_x, mean_z)
        activity = self.compute_activity_level(mags)
        postural_load = self.compute_postural_load_score(inclination, activity)

        return {
            "trunk_inclination_deg": inclination,
            "activity_level":        activity,
            "postural_load_score":   postural_load,
            "mean_acc_x_mg":         round(mean_x, 2),
            "mean_acc_z_mg":         round(mean_z, 2),
            "mean_magnitude_mg":     round(float(np.mean(mags)), 2),
        }