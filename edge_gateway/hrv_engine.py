import numpy as np
from scipy.signal import welch
from collections import deque
import logging

logger = logging.getLogger("HRVEngine")

class HRVEngine:
    """
    It computes HRV metrics in time and frequency domains
    on a sliding window of RR intervals.
    
    Time-domain metrics:
    - RMSSD: Root Mean Square of Successive Differences between RR intervals (time domain)
    - SDNN:  Standard Deviation of NN intervals (time domain)
    - LF/HF: Low Frequency / High Frequency ratio (frequency domain)
             NOTE: with windows < 256 samples is an estimation, not a true clinical measure.

    References:
    - Task Force ESC/NASPE (1966): standard HRV analysis.
    - Shaffer & Ginsberg (2017): "An Overview of Heart Rate Variability Metrics and Norms"
    """

    # Frequency bands for HRV analysis (in Hz)
    LF_BAND = (0.04, 0.15)  # Low Frequency band - sympathetic activity
    HF_BAND = (0.15, 0.40)   # High Frequency band - parasympathetic activity

    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.rr_window: deque = deque(maxlen=window_size)
    
    def add_rr(self, rr_ms: float) -> bool:
        """
        Add a new RR interval (in ms) to the sliding window.
        Returns True if the window is full and ready for HRV computation.
        """
        self.rr_window.append(rr_ms)
        return self.is_ready()

    def is_ready(self) -> bool:
        return len(self.rr_window) >= self.window_size
    
    def compute_rmssd(self) -> float:
        """
        RMSSD = sqrt( mean( (RR[i+1] - RR[i])^2 ) )
        UM: ms
        """
        rr = np.array(self.rr_window)
        successive_diffs = np.diff(rr)
        squared = successive_diffs ** 2
        rmssd = np.sqrt(np.mean(squared))
        return round(float(rmssd), 2)

    def compute_sdnn(self) -> float:
        """
        SDNN = std(RR intervals)
        UM: ms
        """
        rr = np.array(self.rr_window)
        sdnn = np.std(rr, ddof=1)  # Sample standard deviation
        return round(float(sdnn), 3)

    def compute_lf_hf_ratio(self) -> dict:
        """
        It estimates LF/HF ratio using Welch's method for power spectral density.

        ATTENTION: with short windows (<256 samples) this is an estimation and not a true clinical measure.
                   For a proper LF/HF analysis, at least 5 minutes of data (300+ beats) is recommended.
                   Here is implemented for demonstration purposes.
        
        Returns a dictionary with LF power, HF power and LF/HF ratio.
        """
        rr = np.array(self.rr_window)

        # Mean sampling frequency (in Hz) based on average RR interval
        mean_rr_sec = np.mean(rr) / 1000.0
        fs = 1.0 / mean_rr_sec # Hz

        # Welch PSD - nperseg adapted to window size
        nperseg = min(len(rr), 8)
        freqs, psd = welch(rr, fs=fs, nperseg=nperseg)

        # Integrate power in LF and HF bands
        lf_mask = (freqs >= self.LF_BAND[0]) & (freqs < self.LF_BAND[1])
        hf_mask = (freqs >= self.HF_BAND[0]) & (freqs < self.HF_BAND[1])

        lf_power = float(np.trapz(psd[lf_mask], freqs[lf_mask])) if lf_mask.any() else 0.0
        hf_power = float(np.trapz(psd[hf_mask], freqs[hf_mask])) if hf_mask.any() else 0.0

        lf_hf_ratio = round(lf_power / hf_power, 3) if hf_power > 0 else None

        return {
            "lf_power": round(lf_power, 4),
            "hf_power": round(hf_power, 4),
            "lf_hf_ratio": lf_hf_ratio, # None if HF_power = 0
            "is_estimate": True         # explicit flag: not clinical measure
        }

    def compute_all(self) -> dict | None:
        """
        It computes all HRV metrics if the window is ready.
        Returns None if not enough data.
        """
        if not self.is_ready():
            logger.debug(
                f"Window still not full: "
                f"{len(self.rr_window)}/{self.window_size} samples collected."
            )
            return None
        
        rr_array = np.array(self.rr_window)

        return {
            "rmssd_ms":     self.compute_rmssd(),
            "sdnn_ms":      self.compute_sdnn(),
            "mean_rr_ms":   round(float(np.mean(rr_array)), 3),
            "mean_hr_bpm":  round(float(60000.0 / np.mean(rr_array)), 1),
            "lf_hf_ratio":  self.compute_lf_hf_ratio(),
            "window_size":  self.window_size,
            "window_beats": list(rr_array)  # for debugging, not to be published in production
        }