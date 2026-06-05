import math
import time
import logging
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Optional

logger = logging.getLogger("OperatorTwin")

# Clinical threshold for alerts

@dataclass
class AlertThresholds:
    """
    Configurable threshold for alert generation.
    Based on occupational literature and ergonomic guidelines
    """
    # Fatigue
    fatigue_warning:    float = 60.0    # rest warning
    fatigue_critical:   float = 80.0    # obligatory stop

    # HRV Stress
    stress_warning:    float = 0.70    # RMSSD chronically low
    stress_critical:   float = 0.85

    # Composite score
    composite_warning:    float = 65.0
    composite_critical:   float = 82.0

    # Postural load
    postural_warning:    float = 60.0
    postural_critical:   float = 80.0

    # SpO2
    spo2_warning:    float = 95.0    # mild hypoxia
    spo2_critical:   float = 92.0    # clinically relevant hypoxia


# Current twin state

@dataclass
class TwinState:
    """
    Complete Digital Twin state snapshot taken at a given moment.
    It is persisted on InfluxDB and streamed via WebSocket.
    """
    operator_id:            str
    timestamp_ms:           int
    fatigue_score:          float           # 0-100
    stress_index:           float           # 0-1
    postural_load:          float           # 0-100
    composite_score:        float           # 0-100
    alert_active:           bool
    alert_level:            str             # "none" | "warning" | "critical"
    alert_type:             Optional[str]   # es. "high_fatigue", "low_hrv"
    rmssd_ms:               Optional[float]
    mean_hr_bpm:            Optional[float]
    mean_spo2_percentage:   Optional[float]
    session_minutes:        float           # minutes elapsed from session's start


# Digital Twin

class OperatorTwin:
    """
    Operator Digital Twin: matematical model that estimates fatigue
    and stress state starting from incoming biomedical data.

    The model implement:
    - Fatigue Score with esponential decay (Borbély-inspired)
    - Stress Index normalized from RMSSD
    - Postural Load from PostureEngine
    - Composite Score
    - Two levels alert system (warning / critical)
    - History of the latest N states for trend analysis

    Model parameters:
    - TAU_RECOVERY_MIN:     fatigue recovery time constant (minutes)
    - TAU_ACCUMULATION_MIN: fatigue accumulation time constant (minutes)
    - RMSSD_MS / MAX:       RMSSD normalization range
    - WEIGHTS:              weights for composite score
    """

    # Model parameters
    TAU_RECOVERY_MIN        = 30.0  # fatigue recovery time ~30 min
    TAU_ACCUMULATION_MIN    = 10.0  # fatigue accumulation time ~10 min
    RMSSD_MIN               = 10.0  # ms - RMSSD min expected in stress condition
    RMSSD_MAX               = 100.0 # ms - RMSSD max expected at rest

    # Composite score weights
    WEIGHT_FATIGUE  = 0.45
    WEIGHT_STRESS   = 0.35
    WEIGHT_POSTURAL = 0.20

    HISTORY_SIZE    = 100   # latest N states kept in memory

    def __init__(self, operator_id: str, thresholds: AlertThresholds = None):
        self.operator_id    = operator_id
        self.thresholds     = thresholds or AlertThresholds()

        # Persistent internal state
        self._fatigue_score     = 0.0   # starts from 0 (operator at rest)
        self._stress_index      = 0.0
        self._postural_load     = 0.0
        self._last_updated_time = time.time()
        self._session_start     = time.time()

        # Latest biomedical values received
        self._last_rmssd:   Optional[float] = None
        self._last_hr:      Optional[float] = None
        self._last_spo2:    Optional[float] = None

        # History for trend analysis
        self._history:  deque[TwinState] = deque(maxlen=self.HISTORY_SIZE)

        logger.info(
            f"OperatorTwin initialized for '{operator_id}' - "
            f"tau_recovery={self.TAU_RECOVERY_MIN} min, "
            f"tau_accumulation={self.TAU_ACCUMULATION_MIN} min"
        )

    # Normalization

    def _normalize_rmssd(self, rmssd: float) -> float:
        """
        It normalizes RMSSD in [0, 1] where:
        0 = RMSSD_MIN (maximum stress)
        1 = RMSSD_MAX (minimum stress / maximum recovery)
        """
        clamped = max(self.RMSSD_MIN, min(rmssd, self.RMSSD_MAX))
        return (clamped - self.RMSSD_MIN) / (self.RMSSD_MAX - self.RMSSD_MIN)
    
    def _compute_stress_index(self, rmssd: float) -> float:
        """
        Stress index = 1 - normalized RMSSD.
        High RMSSD -> low stress, low RMSSD -> high stress.
        Range: [0, 1]
        """
        return round(1.0 - self._normalize_rmssd(rmssd), 4)
    
    # Fatigue model (exponential decay)

    def _update_fatigue(self, stress_input: float, dt_minutes: float) -> float:
        """
        It updates fatigue score with exponential decay model.

        During high stress: fatigue accumulation
        During low stress: fatigue recovery (decay)

        dt_minutes parameter correctly handles irregular messages intervals - 
        if the gateway is slow or there's a delay, the model automatically adapts
        """
        tau_rec = self.TAU_RECOVERY_MIN
        tau_acc = self.TAU_ACCUMULATION_MIN

        dt_minutes = max(min(dt_minutes, 5.0), 1/60) # At least 1 second

        # Recovery component (decay towards 0)
        recovery_factor = math.exp(-dt_minutes / tau_rec)

        # Accumulation component (guides towards stress_input * 100)
        accumulation_factor = 1.0 - math.exp(-dt_minutes / tau_acc)

        new_fatigue = (
            self._fatigue_score * recovery_factor +
            (stress_input * 100.0) * accumulation_factor
        )

        return round(min(max(new_fatigue, 0.0), 100.0), 2)

    # Composite Score

    def _compute_composite(self, fatigue: float, stress: float, postural: float) -> float:
        composite = (
            self.WEIGHT_FATIGUE * fatigue +
            self.WEIGHT_STRESS * stress +
            self.WEIGHT_POSTURAL * postural
        )
        
        return round(min(max(composite, 0.0), 100.0), 2)
    
    # Alert System

    def _evaluate_alerts(self, fatigue: float, stress: float, postural: float, spo2: Optional[float]) -> tuple[bool, str, Optional[str]]:
        """
        Evaluates alert condition on all monitored parameters.
        Returns (alert_active, alert_level, alert_type).

        Priority: critical > warning > none
        If multiple simultaneous alerts, the most urgent
        with the most critical type is returned.
        """
        t = self.thresholds

        # Checks critical conditions (maximum priority)
        if fatigue >= t.fatigue_critical:
            return True, "critical", "high_fatigue"
        if stress >= t.stress_critical:
            return True, "critical", "critical_stress"
        if spo2 is not None and spo2 <= t.spo2_critical:
            return True, "critical", "hypoxia"
        if postural >= t.postural_critical:
            return True, "critical", "postural_overload"
        
        # Checks warning conditions
        if fatigue >= t.fatigue_warning:
            return True, "warning", "elevated_fatigue"
        if stress >= t.stress_warning:
            return True, "warning", "elevated_stress"
        if spo2 is not None and spo2 <= t.spo2_warning:
            return True, "warning", "low_spo2"
        if postural >= t.postural_warning:
            return True, "warning", "postural_risk"
        
        return False, "none", None

    # Gateway update

    def update_hrv(self, hrv_data: dict) -> dict:
        """
        It updates twin state with new HRV validated data.
        Called by main.py after Pandera validation.
        Returns updated states as dict.
        """
        now = time.time()
        dt_minutes = (now - self._last_updated_time) / 60.0
        # Clamp dt: avoids big jumps is the system was steady
        dt_minutes = min(dt_minutes, 5.0)

        rmssd = hrv_data["rmssd_ms"]
        self._last_rmssd    = rmssd
        self._last_hr       = hrv_data.get("mean_hr_bpm")
        self._last_spo2     = hrv_data.get("mean_spo2_percentage")

        # Updates stress and fatigue
        self._stress_index = self._compute_stress_index(rmssd)
        self._fatigue_score = self._update_fatigue(self._stress_index, dt_minutes)
        self._last_update_time = now

        return self._build_state()
    
    def update_posture(self, posture_data: dict) -> dict:
        """
        Updates twin state with new postural validated data.
        Does not re-computes fatigue (depends only on HRV),
        but updates composite score with new postural load.
        """
        self._postural_load = posture_data["postural_load_score"]
        return self._build_state()

    # State build

    def _build_state(self, persist: bool = True) -> dict:
        """
        Builds current state dict and adds it to the history.
        persist = True -> it adds to history (default for update_hrv/update_posture)
        persist = False -> read only, does not modify the history (for get_state)
        """
        composite = self._compute_composite(
            self._fatigue_score,
            self._stress_index,
            self._postural_load
        )

        alert_active, alert_level, alert_type = self._evaluate_alerts(
            fatigue=self._fatigue_score,
            stress=self._stress_index,
            postural=self._postural_load,
            spo2=self._last_spo2
        )

        session_minutes = round((time.time() - self._session_start) / 60.0, 1)

        state = TwinState(
            operator_id             = self.operator_id,
            timestamp_ms            = int(time.time() * 1000),
            fatigue_score           = self._fatigue_score,
            stress_index            = self._stress_index,
            postural_load           = self._postural_load,
            composite_score         = composite,
            alert_active            = alert_active,
            alert_level             = alert_level,
            alert_type              = alert_type,
            rmssd_ms                = self._last_rmssd,
            mean_hr_bpm             = self._last_hr,
            mean_spo2_percentage    = self._last_spo2,
            session_minutes         = session_minutes
        )

        if persist:
            self._history.append(state)

            if alert_active:
                logger.warning(
                    f"ALERT [{alert_level.upper()}] - "
                    f"type: {alert_type} | "
                    f"fatigue: {self._fatigue_score:.1f} | "
                    f"stress: {self._stress_index:.2f} | "
                    f"posture: {self._postural_load:.1f}"
                )

        return asdict(state)
    
    def build_alert(self, state: dict) -> dict:
        """
        Builds alerts' payload to be published on twin/alerts topic.
        """
        return {
            "operator_id":     self.operator_id,
            "timestamp_ms":    state["timestamp_ms"],
            "alert_level":     state["alert_level"],
            "alert_type":      state["alert_type"],
            "fatigue_score":   state["fatigue_score"],
            "stress_index":    state["stress_index"],
            "postural_load":   state["postural_load"],
            "composite_score": state["composite_score"],
            "rmssd_ms":        state["rmssd_ms"],
            "recommendation":  self._get_recommendation(state["alert_type"])
        }

    def _get_recommendation(self, alert_type: Optional[str]) -> str:
        """
        Readable recommendation for supervisor/operator.
        Pops-up to the Grafana dashboard and into WebSocket events.
        """
        recommendations = {
            "high_fatigue":      "At least 15 minutes rest obligatory.",
            "critical_stress":   "Critical stress level. Task rotation to consider.",
            "hypoxia":           "Critical SpO2. Environmental conditions and operator state to be verified.",
            "postural_overload": "Excessive postural load. Fix work position.",
            "elevated_fatigue":  "Fatigue increasing. Consider a rest in the next 20 minutes.",
            "elevated_stress":   "High stress level detected. Carefully monitoring.",
            "low_spo2":          "Low SpO2. Operator state to be verified.",
            "postural_risk":     "Prolonged risky posture. Change position suggested.",
        }
        return recommendations.get(alert_type, "Situation monitoring.")

    # Public API

    def get_state(self) -> dict:
        """Returns current state as dict - used by REST endpoint."""
        return self._build_state(persist=False)
    
    def get_history(self, n: int=50) -> list[dict]:
        """
        Returns latest N states from history.
        Used by /twin/history endpoint for trend analysis.
        """
        history_list = list(self._history)[-n:]
        return [asdict(s) if isinstance(s, TwinState) else s for s in history_list]

    def reset_session(self):
        """
        Reset the session - useful for new work shift.
        Fatigue set to 0 and session restarts from the beginning.
        """
        self._fatigue_score     = 0.0
        self._stress_index      = 0.0
        self._postural_load     = 0.0
        self._session_start     = time.time()
        self._last_update_time  = time.time()
        self._history.clear()
        logger.info(f"Session reset for '{self.operator_id}'.")