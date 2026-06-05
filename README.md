# Telemedical Digital Twin — Real-Time Operator Ergonomics & Stress Monitoring

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.116-009688?logo=fastapi&logoColor=white)
![InfluxDB](https://img.shields.io/badge/InfluxDB-2.7-22ADF6?logo=influxdb&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-latest-F46800?logo=grafana&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![MQTT](https://img.shields.io/badge/MQTT-Mosquitto_2.0-660066)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

An end-to-end IoT pipeline for real-time monitoring of operator ergonomics and
physiological stress in occupational settings, built around a stateful **Digital
Twin** model that estimates fatigue accumulation and postural load from wearable
sensor data.

The system implements clinically grounded HRV (Heart Rate Variability) analysis,
a Borbély-inspired exponential fatigue model, Pandera data contracts for
biomedical validation, and a multi-layer IoT architecture (Fog → Edge → Cloud)
deployed entirely via Docker Compose.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [IoT Architecture Theory](#3-iot-architecture-theory)
   - 3.1 [The Fog–Edge–Cloud Continuum](#31-the-fogedgecloud-continuum)
   - 3.2 [MQTT Protocol and QoS Levels](#32-mqtt-protocol-and-qos-levels)
   - 3.3 [Digital Twin Paradigm](#33-digital-twin-paradigm)
4. [Medical & Physiological Background](#4-medical--physiological-background)
   - 4.1 [Heart Rate Variability (HRV)](#41-heart-rate-variability-hrv)
   - 4.2 [RMSSD — Time Domain Analysis](#42-rmssd--time-domain-analysis)
   - 4.3 [LF/HF Ratio — Frequency Domain Analysis](#43-lfhf-ratio--frequency-domain-analysis)
   - 4.4 [SpO2 and Pulse Oximetry](#44-spo2-and-pulse-oximetry)
   - 4.5 [Postural Load and Ergonomics](#45-postural-load-and-ergonomics)
5. [Mathematical Models](#5-mathematical-models)
   - 5.1 [Ornstein-Uhlenbeck Process for HRV Simulation](#51-ornstein-uhlenbeck-process-for-hrv-simulation)
   - 5.2 [Fatigue Accumulation Model](#52-fatigue-accumulation-model)
   - 5.3 [Stress Index Normalization](#53-stress-index-normalization)
   - 5.4 [Composite Score](#54-composite-score)
   - 5.5 [Postural Load Score](#55-postural-load-score)
6. [Data Pipeline](#6-data-pipeline)
7. [Data Validation & Contracts](#7-data-validation--contracts)
8. [Tech Stack](#8-tech-stack)
9. [Project Structure](#9-project-structure)
10. [Quick Start](#10-quick-start)
11. [REST API Reference](#11-rest-api-reference)
12. [WebSocket Live Stream](#12-websocket-live-stream)
13. [Grafana Dashboard & Alerts](#13-grafana-dashboard--alerts)
14. [Running the Tests](#14-running-the-tests)
15. [Known Limitations & Honest Disclaimers](#15-known-limitations--honest-disclaimers)
16. [Future Work](#16-future-work)
17. [References](#17-references)

---

## 1. Project Overview

Modern industrial and healthcare environments increasingly demand continuous,
unobtrusive monitoring of worker physiological status. Prolonged exposure to
physical and cognitive stress, poor ergonomic postures, and inadequate rest
cycles are among the leading causes of occupational musculoskeletal disorders
and burnout. Traditional monitoring approaches — periodic clinical assessments,
self-reported questionnaires — are episodic and retrospective, unable to capture
the real-time dynamics of fatigue accumulation during a work shift.

This project addresses that gap by implementing a **Digital Twin** of a human
operator, continuously updated by simulated wearable sensor data. The twin
maintains a persistent, evolving model of the operator's physiological state,
exposing actionable metrics — fatigue score, stress index, postural load — to
supervisors and the operators themselves via a real-time Grafana dashboard.

### Key differentiators from a standard IoT monitoring pipeline

| Aspect | Standard pipeline | This project |
|---|---|---|
| Data model | Passively stores raw readings | Maintains stateful operator model |
| Fatigue estimation | Threshold on HR | Exponential decay model with memory |
| HRV analysis | None or simplified | RMSSD + SDNN + LF/HF via Welch PSD |
| Validation | Type checks | Pandera clinical contracts + cross-field consistency |
| Architecture | Monolithic | Fog / Edge / Cloud separation |
| Alerts | Fixed threshold | Two-level (warning / critical) across 4 dimensions |

---

## 2. System Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                      Docker Network: iot_net                       │
│                                                                    │
│  ┌─────────────────────┐   MQTT raw (1s)   ┌───────────────────┐   │
│  │     FOG LAYER       │ ────────────────► │   EDGE LAYER      │   │
│  │                     │                   │                   │   │
│  │  sensor_hr_spo2.py  │  hr_rr / spo2     │  hrv_engine.py    │   │
│  │  Ornstein-Uhlenbeck │  accelerometer    │  posture_engine   │   │
│  │  HR simulation      │                   │  RMSSD sliding    │   │
│  │  IMU 3-axis sim     │                   │  window (20 beats)│   │
│  └─────────────────────┘                   └────────┬──────────┘   │
│                                                     │              │
│                                           MQTT aggregated (10s)    │
│                                                     │              │
│  ┌──────────────────┐                    ┌──────────▼──────────┐   │
│  │   GRAFANA        │  Flux queries      │   CLOUD LAYER       │   │
│  │                  │ ◄───────────────── │                     │   │
│  │  6-panel dash    │                    │  FastAPI backend    │   │
│  │  Clinical alerts │                    │  Pandera validator  │   │
│  │  10s refresh     │                    │  OperatorTwin       │   │
│  └──────────────────┘                    │  InfluxWriter       │   │
│                                          │  WebSocket /ws/live │   │
│  ┌──────────────────┐                    └──────────┬──────────┘   │
│  │   INFLUXDB 2.7   │ ◄──────────────────────────── │   write      │
│  │                  │                               │              │
│  │  hrv_metrics     │                    ┌──────────▼──────────┐   │
│  │  posture_metrics │                    │   MOSQUITTO 2.0     │   │
│  │  twin_state      │                    │   MQTT Broker       │   │
│  │  validation_log  │                    │   Internal only     │   │
│  └──────────────────┘                    └─────────────────────┘   │
└────────────────────────────────────────────────────────────────────┘
```

### MQTT topic hierarchy

```
iot/{operator_id}/
│
├── raw/
│   ├── hr_rr           ← instantaneous HR (bpm) + RR interval (ms)
│   ├── spo2            ← blood oxygen saturation (%)
│   └── accelerometer   ← 3-axis acceleration (milli-g) + magnitude
│
├── aggregated/
│   ├── hrv             ← RMSSD, SDNN, mean HR, SpO2, LF/HF (every 10s)
│   └── posture         ← trunk inclination, activity level, load score
│
└── twin/
    ├── state           ← Digital Twin full state snapshot
    └── alerts          ← clinical alert events with recommendations
```

---

## 3. IoT Architecture Theory

### 3.1 The Fog–Edge–Cloud Continuum

Traditional IoT architectures sent raw sensor data directly to the cloud for
processing. This approach introduces latency, consumes bandwidth unnecessarily,
and places all computational load on centralized infrastructure. The modern
alternative is a **tiered architecture** that distributes computation across
three logical layers:

**Fog Layer** (closest to the physical world)  
Represents the sensor devices themselves. In production, these would be
wearable devices (smartwatches, chest straps) communicating over BLE
(Bluetooth Low Energy). In this project, the fog layer is simulated by Docker
containers running Python scripts that generate physiologically realistic data.
The fog layer publishes raw, high-frequency data (1 Hz) without any
pre-processing — its only responsibility is data acquisition and transmission.

**Edge Layer** (intermediate processing)  
An intermediate gateway that receives raw sensor streams and performs
computationally lightweight but latency-sensitive operations: data aggregation,
feature extraction, and pre-filtering. In production, this role would typically
be filled by a dedicated edge device (e.g., a Raspberry Pi, an industrial PC,
or a smartphone acting as a BLE-to-MQTT gateway).

In this project, the edge gateway:
- Accumulates RR intervals in a sliding window
- Computes RMSSD and SDNN in real time
- Estimates LF/HF ratio via Welch PSD
- Calculates trunk inclination and postural load score
- Pre-filters physiologically impossible values before forwarding them upstream
- Publishes aggregated payloads every 10 seconds, reducing upstream traffic
  by a factor of ~10 compared to raw data

**Cloud Layer** (centralized intelligence)  
The backend layer responsible for semantic processing: schema validation,
Digital Twin state updates, persistence, and user-facing interfaces. In this
project, the cloud layer runs locally in Docker but is architected as if it were
a cloud service — stateless API, time-series database, declarative dashboards.

This three-tier separation provides several engineering advantages:
- **Reduced latency**: edge computations (RMSSD) complete in milliseconds
  without a round trip to the cloud
- **Bandwidth efficiency**: aggregated payloads replace raw streams
- **Fault tolerance**: edge processing continues even if the cloud layer is
  temporarily unreachable
- **Separation of concerns**: each layer can be scaled, replaced, or
  upgraded independently

### 3.2 MQTT Protocol and QoS Levels

**MQTT** (Message Queuing Telemetry Transport) is a lightweight
publish-subscribe messaging protocol designed for constrained devices and
unreliable networks. Originally developed by IBM for satellite pipeline
monitoring in the 1990s, it has become the de facto standard for IoT messaging.

Key architectural properties relevant to this project:

**Broker-mediated communication**  
MQTT clients never communicate directly. All messages pass through a central
broker (Mosquitto in this project). Producers (sensors, gateway) publish to
topics; consumers (backend, gateway) subscribe to topics. The broker handles
routing, decoupling producers from consumers in time and space.

**Topic hierarchy**  
Topics are UTF-8 strings organized in a slash-delimited hierarchy (e.g.,
`iot/operator_001/raw/hr_rr`). Subscribers can use wildcards: `+` matches a
single level, `#` matches all remaining levels. This project uses a four-level
hierarchy: `iot/{operator_id}/{layer}/{metric}`.

**Quality of Service levels**  

| QoS | Guarantee | Use case in this project |
|---|---|---|
| 0 (At most once) | Fire and forget, no acknowledgment | Not used — unsuitable for biomedical data |
| 1 (At least once) | Delivery guaranteed, duplicates possible | Used for all sensor and aggregated data |
| 2 (Exactly once) | Guaranteed single delivery, higher overhead | Reserved for alert messages in production |

This project uses QoS 1 throughout. In a healthcare context, losing a message
is more dangerous than processing a duplicate — the Digital Twin model is
idempotent enough to handle occasional duplicate readings without significant
state corruption.

**Retained messages and persistent sessions** are not used in this project,
keeping the broker stateless and simplifying the architecture at the cost of
losing the last known state on reconnection.

### 3.3 Digital Twin Paradigm

The term **Digital Twin** was first formally defined by Michael Grieves in 2002
in the context of Product Lifecycle Management, and later popularized by NASA
for spacecraft health monitoring. The core concept is a virtual representation
of a physical entity — a product, a machine, a process, or in this case a
human operator — that is continuously synchronized with its physical counterpart
through sensor data.

A Digital Twin differs from a simple monitoring dashboard in three fundamental
ways:

**1. Persistent state**  
A Digital Twin maintains an internal state that evolves over time, not just the
last received sensor reading. The `OperatorTwin` class in this project holds
`_fatigue_score`, `_stress_index`, and `_postural_load` as mutable attributes
that are updated incrementally with each new data point. This state persists
across message gaps — if the gateway stops sending data for 2 minutes, the twin
continues to evolve (fatigue slowly decays toward rest) rather than freezing or
resetting.

**2. Predictive / inferential model**  
The twin estimates variables that cannot be directly measured. Fatigue is not
a sensor reading — it is a latent physiological state inferred from observable
proxies (HRV, HR, posture). The exponential decay model transforms raw HRV
metrics into a continuous fatigue trajectory, enabling the system to project
the operator's state forward in time.

**3. Bidirectional feedback**  
In production Digital Twin systems, the virtual model can send commands back
to the physical system. In this project, the feedback path is the alert
publication on `twin/alerts` topics, which can trigger notifications on the
operator's device or a supervisor's dashboard. This closes the loop from
physical world → digital model → physical world.

The **ISO 23247** standard (2021) defines a reference architecture for Digital
Twins in manufacturing, which influenced the layered design of this project,
particularly the separation between the data collection layer (fog), the
synchronization layer (edge), and the twin management layer (backend).

---

## 4. Medical & Physiological Background

### 4.1 Heart Rate Variability (HRV)

Heart Rate Variability refers to the variation in time intervals between
consecutive heartbeats. Despite the intuitive expectation that a healthy heart
beats with metronomic regularity, a healthy heart in fact exhibits significant
beat-to-beat variability. Paradoxically, **reduced HRV is associated with
pathological states**, while high HRV is a marker of good cardiovascular health,
autonomic flexibility, and resilience to stress.

HRV originates from the dynamic interplay between two branches of the autonomic
nervous system (ANS):

- **Sympathetic nervous system** (SNS): the "fight or flight" system. When
  activated by stress, exercise, or cognitive load, it increases heart rate
  and *reduces* HRV. Sympathetic activity is reflected in the Low Frequency
  (LF) band of the HRV power spectrum (0.04–0.15 Hz).

- **Parasympathetic nervous system** (PNS), mediated by the vagus nerve: the
  "rest and digest" system. When dominant (during recovery, relaxation, or
  sleep), it slows the heart and *increases* HRV. Parasympathetic activity
  is primarily reflected in the High Frequency (HF) band (0.15–0.40 Hz).

The balance between sympathetic and parasympathetic activity — captured by the
LF/HF ratio — is a widely used index of autonomic balance and stress response.

HRV analysis is standardized by the **Task Force of the European Society of
Cardiology and the North American Society of Pacing and Electrophysiology**
(1996), which defines the measurement methods, normal ranges, and clinical
interpretations used in this project.

**The RR interval**  
HRV analysis operates on the series of **RR intervals** — the time in
milliseconds between two successive R-peaks in the ECG waveform (or equivalently,
between two consecutive heartbeats detected by a photoplethysmography sensor).
The term "NN intervals" (Normal-to-Normal) is also used to emphasize that only
intervals between normal sinus beats are included, excluding ectopic beats.

At rest with a heart rate of 70 bpm, the mean RR interval is:

```
RR = 60,000 ms / 70 bpm ≈ 857 ms
```

The variability around this mean — quantified by RMSSD, SDNN, and spectral
metrics — is the subject of HRV analysis.

### 4.2 RMSSD — Time Domain Analysis

**RMSSD** (Root Mean Square of Successive Differences) is the most clinically
validated time-domain HRV metric for short-term recordings. It is computed as:

```
        ┌──────────────────────────────────────────┐
        │         1      N-1                       │
RMSSD = │   √ ─────────  · Σ  (RR[i+1] - RR[i])²   │
        │       N - 1   i=1                        │
        └──────────────────────────────────────────┘
```

Where N is the number of RR intervals in the analysis window.

RMSSD is a direct index of **parasympathetic (vagal) tone**: high RMSSD
indicates strong vagal modulation of the heart, associated with recovery and
low stress. Low RMSSD indicates sympathetic dominance, associated with stress,
fatigue, and poor recovery.

**Clinical reference ranges** (adult population at rest):

| RMSSD (ms) | Autonomic interpretation | Occupational relevance |
|---|---|---|
| > 50 | Good vagal tone, low stress | Normal working state |
| 30–50 | Moderate vagal tone | Mild stress or mild fatigue |
| 20–30 | Reduced vagal tone | Elevated stress, attention warranted |
| < 20 | Poor vagal tone, sympathetic dominance | High fatigue / stress state |
| < 10 | Very low vagal tone | Pathological or extreme exertion |

RMSSD is preferred over other time-domain metrics (e.g., SDNN, pNN50) for
short-term recordings because it is less sensitive to slow trends and respiratory
rate confounders, making it suitable for the 20-beat sliding windows used in
this project.

**SDNN** (Standard Deviation of NN intervals) is also computed:

```
        ┌──────────────────────────────────┐
        │      1      N                    │
SDNN =  │   √ ───────  Σ  (RR[i] - RR̄)²    │
        │     N-1   i=1                    │
        └──────────────────────────────────┘
```

SDNN reflects **overall HRV** including both sympathetic and parasympathetic
influences. It is a useful complement to RMSSD: while RMSSD captures fast
(vagal) fluctuations, SDNN also captures slower oscillations associated with
thermoregulation, blood pressure control, and circadian rhythms.

### 4.3 LF/HF Ratio — Frequency Domain Analysis

Frequency domain analysis decomposes the HRV power spectrum into frequency
bands corresponding to different physiological control mechanisms:

| Band | Frequency range | Physiological origin |
|---|---|---|
| VLF (Very Low Frequency) | 0.003–0.04 Hz | Thermoregulation, renin-angiotensin system |
| LF (Low Frequency) | 0.04–0.15 Hz | Mixed sympathetic + parasympathetic, baroreceptor reflex |
| HF (High Frequency) | 0.15–0.40 Hz | Parasympathetic / vagal activity, respiratory sinus arrhythmia |

The **LF/HF ratio** is calculated as:

```
LF/HF = Power(LF band) / Power(HF band)
```

A high LF/HF ratio (> 2.0) suggests sympathetic dominance (stress, cognitive
load, physical exertion). A low ratio (< 1.0) suggests parasympathetic dominance
(relaxation, recovery).

**Welch Power Spectral Density**  
Power in each band is estimated using Welch's method, which divides the RR
interval series into overlapping segments, computes the periodogram of each
segment, and averages them. This reduces the variance of the spectral estimate
compared to a direct FFT.

```
S(f) = (1/K) · Σ |DFT{w(n) · x_k(n)}|² / (fs · ||w||²)
```

Where `x_k(n)` is the k-th windowed segment, `w(n)` is the window function
(Hann), and `fs` is the sampling frequency derived from the mean RR interval.

**Important limitation**: reliable LF/HF estimation requires at least 5 minutes
of continuous RR interval recording (~300–400 beats). With the 20-beat sliding
window used in this project, the spectral resolution is insufficient for a
clinically certified LF/HF ratio. This is explicitly flagged in every payload
via `"lf_hf_is_estimated": true`. See Section 15 for full disclosure.

### 4.4 SpO2 and Pulse Oximetry

**SpO2** (peripheral oxygen saturation) measures the percentage of hemoglobin
molecules in arterial blood that are carrying oxygen. It is measured
non-invasively by pulse oximetry, which exploits the differential absorption of
red (~660 nm) and infrared (~940 nm) light by oxygenated and deoxygenated
hemoglobin.

```
SpO2 = (HbO2) / (HbO2 + Hb) × 100 %
```

**Clinical reference ranges**:

| SpO2 (%) | Clinical significance |
|---|---|
| 97–100 | Normal |
| 95–96 | Acceptable lower boundary |
| 92–94 | Mild hypoxemia — monitoring required |
| < 92 | Clinically significant hypoxemia — intervention warranted |
| < 90 | Severe hypoxemia — medical emergency |

In occupational settings, SpO2 monitoring is particularly relevant in
environments with poor ventilation, high altitude, or exposure to respiratory
hazards. The system generates a critical alert when SpO2 drops below 92% and a
warning alert below 95%.

### 4.5 Postural Load and Ergonomics

Work-related musculoskeletal disorders (WMSDs) are the most prevalent
occupational health problem in developed countries, accounting for a significant
fraction of all work-related disability and sick leave. Poor posture — sustained
forward trunk flexion, asymmetric loading, prolonged static postures — is a
primary biomechanical risk factor.

**Trunk inclination** is the primary postural metric in this project. It is
estimated from the accelerometer's x and z axes (assuming the sensor is mounted
on the torso with z aligned to the vertical axis):

```
θ = arctan(|acc_x| / |acc_z|) × (180/π)   [degrees]
```

Where θ = 0° corresponds to upright posture and θ = 90° to fully horizontal.

**REBA (Rapid Entire Body Assessment)** and **OWAS (Ovako Working posture
Analysing System)** are established ergonomic assessment tools that classify
postural risk by trunk inclination angle. This project uses simplified threshold
categories inspired by these frameworks:

| Trunk inclination | REBA-inspired risk level | Action |
|---|---|---|
| 0°–10° | Negligible | No action required |
| 10°–30° | Low | Acceptable for short durations |
| 30°–45° | Medium | Redesign recommended |
| > 45° | High | Immediate intervention required |

**Activity level** is derived from the variance of the accelerometer magnitude
over a 10-sample window, normalized to [0, 1]. High activity level (dynamic
movement) combined with high trunk inclination produces the maximum postural
load score, reflecting the biomechanical principle that dynamic loads on the
spine are generally more damaging than equivalent static loads.

---

## 5. Mathematical Models

### 5.1 Ornstein-Uhlenbeck Process for HRV Simulation

The RR interval series in the fog sensor is generated using an
**Ornstein-Uhlenbeck (OU) process**, a stochastic differential equation that
produces mean-reverting noise — the same class of process used in stochastic
physiology models of heart rate dynamics.

The continuous-time OU process is:

```
dX(t) = θ(μ - X(t)) dt + σ dW(t)
```

Where:
- `X(t)` = current RR interval (ms)
- `θ` = mean reversion speed (rate at which X returns to μ)
- `μ` = long-run mean (baseline RR interval, e.g. 857 ms at 70 bpm)
- `σ` = volatility (controls amplitude of HRV fluctuations, set to 30 ms)
- `dW(t)` = Wiener process increment (standard Brownian motion)

The Euler-Maruyama discretization used in the implementation is:

```
X[t+1] = X[t] + θ(μ - X[t])Δt + σ√Δt · Z
```

Where `Z ~ N(0,1)` is a standard normal random variable.

The OU process is physiologically superior to simple Gaussian noise because:
1. It is **mean-reverting**: extreme values are pulled back toward the baseline,
   preventing the RR series from drifting outside physiological bounds over time
2. It has **tunable autocorrelation**: the parameter θ controls how quickly the
   process returns to the mean, approximating the temporal correlation structure
   of real HRV series
3. It can simulate both **low-stress** (high σ, low θ) and **high-stress**
   (low σ, high θ — tightly constrained RR intervals) states by adjusting
   parameters

### 5.2 Fatigue Accumulation Model

The fatigue model is inspired by the **Two-Process Model of Sleep Regulation**
(Borbély, 1982; Daan, Beersma & Borbély, 1984), which describes sleep pressure
(Process S) as an exponential saturation function that rises during waking and
decays during sleep. This project adapts the mathematical structure to model
intra-shift fatigue accumulation:

```
         ┌────────────────────────────────────────────────────────────┐
         │           -Δt/τ_rec                         -Δt/τ_acc      │
S(t) =   │ S(t-1) · e          +  stress_input · (1 - e          )    │
         │                                                            │
         └────────────────────────────────────────────────────────────┘
```

Where:
- `S(t)` = fatigue score at time t, bounded in [0, 100]
- `S(t-1)` = fatigue score at the previous update
- `Δt` = elapsed time since last update (minutes)
- `τ_rec` = recovery time constant = **30 minutes**
- `τ_acc` = accumulation time constant = **10 minutes**
- `stress_input` = instantaneous stress signal ∈ [0, 1], derived from RMSSD

**Interpretation of the two terms:**

The first term `S(t-1) · exp(-Δt/τ_rec)` represents **passive decay**: if no
new stress input arrives, the fatigue score decays exponentially toward zero
with a half-life of `τ_rec · ln(2) ≈ 20.8 minutes`. This models the biological
recovery process during rest periods.

The second term `stress_input · (1 - exp(-Δt/τ_acc))` represents **active
accumulation**: under sustained stress, the fatigue score is driven toward
`stress_input × 100` with a rise time governed by τ_acc. The saturation
structure prevents unbounded growth.

**Physiological motivation for τ_rec > τ_acc:**  
Fatigue accumulates faster than it recovers — a well-established asymmetry in
exercise physiology and occupational health literature. Setting `τ_acc = 10 min`
and `τ_rec = 30 min` (ratio 1:3) reflects the empirical observation that a
30-minute rest is needed to recover from approximately 10 minutes of high-stress
exertion.

**Robustness to irregular update intervals:**  
The model handles irregular Δt naturally: if the gateway delays a message,
the model computes a larger Δt and the fatigue evolves proportionally. A
safety clamp limits Δt to 5 minutes to prevent unrealistic jumps after
prolonged system downtime.

### 5.3 Stress Index Normalization

The stress index is derived from RMSSD via min-max normalization, inverted to
reflect the inverse relationship between RMSSD and stress:

```
                  RMSSD_clamped - RMSSD_min
stress_index = 1 - ──────────────────────────
                   RMSSD_max - RMSSD_min
```

Where:
- `RMSSD_clamped` = RMSSD clamped to [RMSSD_min, RMSSD_max]
- `RMSSD_min` = 10 ms (extreme stress / near-pathological state)
- `RMSSD_max` = 100 ms (excellent HRV / strong recovery)

This produces a stress_index ∈ [0, 1]:
- RMSSD = 10 ms → stress_index = 1.0 (maximum stress)
- RMSSD = 55 ms → stress_index ≈ 0.5 (moderate)
- RMSSD = 100 ms → stress_index = 0.0 (minimum stress)

### 5.4 Composite Score

The composite score integrates three independent physiological dimensions into
a single actionable indicator:

```
composite = w_f · fatigue_score + w_s · stress_index · 100 + w_p · postural_load
```

With weights:
- `w_f = 0.45` (fatigue — dominant component, captures cumulative shift effect)
- `w_s = 0.35` (stress — captures acute physiological arousal)
- `w_p = 0.20` (postural load — captures biomechanical risk)

The weights are configurable and reflect a deliberate design choice: cumulative
fatigue is weighted most heavily because it is the most dangerous in long shifts
(progressive impairment of cognitive and motor performance), while postural load
receives the lowest weight because its effects are more immediately recoverable
with a brief posture correction.

### 5.5 Postural Load Score

The postural load score is a piecewise linear function of trunk inclination
angle, modulated by activity level:

```
           ⎧ (θ / θ_opt) · 20                           if θ ≤ θ_opt
base(θ) =
           ⎨ 20 + ((θ - θ_opt) / (θ_mod - θ_opt)) · 40  if θ_opt < θ ≤ θ_mod
           ⎩ 60 + ((θ - θ_mod) / (θ_crit - θ_mod)) · 40 if θ_mod < θ ≤ θ_crit
```

With thresholds: θ_opt = 10°, θ_mod = 30°, θ_crit = 45°

The final score incorporates dynamic loading:

```
postural_load = min(base(θ) · (1 + 0.2 · activity_level), 100)
```

The 20% activity multiplier reflects the biomechanical principle that dynamic
spinal loads during movement are higher than equivalent static loads at the
same trunk angle.

---

## 6. Data Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  FOG SENSORS  (1 Hz continuous)                                 │
│                                                                 │
│  sensor_hr_spo2.py:                                             │
│    RR[t] = RR[t-1] + θ(μ - RR[t-1])Δt + σ√Δt·Z  [OU process]    │
│    HR = 60000 / RR                                              │
│    SpO2 = SpO2[t-1] + N(0, 0.2)  [Gaussian walk + clamp]        │
│                                                                 │
│  sensor_accelerometer.py:                                       │
│    (acc_x, acc_y, acc_z) = posture_profile + N(0, 15 mg)        │
│    magnitude = √(x² + y² + z²)                                  │
│    posture profile rotates every ~30 seconds                    │
│                                                                 │
│  Anomaly injection (5% probability):                            │
│    HR spike: RR ∈ [200, 350] ms                                 │
│    HR flatline: RR ∈ [1600, 2000] ms                            │
│    Accelerometer impact: magnitude > 3000 milli-g               │
└────────────────────────────────┬────────────────────────────────┘
                                 │ MQTT QoS 1
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│  EDGE GATEWAY  (aggregates every 10 seconds)                    │
│                                                                 │
│  Pre-filter (physiological impossibility check):                │
│    Discard RR < 300 ms or RR > 1600 ms                          │
│    Discard SpO2 < 85%                                           │
│    Discard magnitude > 6000 milli-g                             │
│                                                                 │
│  HRVEngine (sliding window, 20 beats):                          │
│    RMSSD = √(mean(diff(RR)²))                                   │
│    SDNN = std(RR, ddof=1)                                       │
│    LF/HF = Welch PSD integral over LF and HF bands              │
│                                                                 │
│  PostureEngine (10-sample window):                              │
│    θ = arctan(|mean_x| / |mean_z|)                              │
│    activity = clamp(var(magnitude) / 50000, 0, 1)               │
│    postural_load = piecewise(θ) · (1 + 0.2·activity)            │
└────────────────────────────────┬────────────────────────────────┘
                                 │ MQTT QoS 1
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│  FASTAPI BACKEND                                                │
│                                                                 │
│  1. Pandera validation (lazy=True, clinical contracts)          │
│     ├── Structural: types, nullability, required fields         │
│     ├── Clinical ranges: RMSSD ∈ [1, 300], HR ∈ [30, 220], ...  │
│     └── Cross-field: |HR - 60000/RR| ≤ 5 bpm                    │
│                                                                 │
│  2. OperatorTwin.update_hrv() / update_posture()                │
│     ├── stress_index = 1 - normalize(RMSSD, 10, 100)            │
│     ├── fatigue += exponential decay model (Borbély-inspired)   │
│     └── composite = 0.45·F + 0.35·S·100 + 0.20·P                │
│                                                                 │
│  3. Alert evaluation (4 dimensions × 2 levels)                  │
│     └── Publish to twin/alerts if triggered                     │
│                                                                 │
│  4. InfluxDB write (4 measurements)                             │
│  5. WebSocket broadcast to connected clients                    │
└────────────────────────────────┬────────────────────────────────┘
                                 │ Flux queries
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│  GRAFANA  (10s refresh)                                         │
│                                                                 │
│  Panel 1: Composite Score (Gauge, 0-100)                        │
│  Panel 2: Alert Level (Stat, background color mapping)          │
│  Panel 3: Session Duration (Stat, minutes)                      │
│  Panel 4: Fatigue Score (Time series, threshold coloring)       │
│  Panel 5: Stress Index (Time series, threshold coloring)        │
│  Panel 6: RMSSD (Time series, inverted threshold: red=low)      │
│  Panel 7: Heart Rate (Time series)                              │
│  Panel 8: Postural Load (Time series)                           │
│                                                                 │
│  Alert rules (evaluation every 30s):                            │
│  - Fatigue > 80 for 1 min → CRITICAL                            │
│  - Stress index > 0.85 for 2 min → CRITICAL                     │
│  - SpO2 < 95% immediately → WARNING                             │
└─────────────────────────────────────────────────────────────────┘
```

---

## 7. Data Validation & Contracts

This project treats data validation as a formal **Data Contract** between the
data producer (the edge gateway) and the data consumer (the backend). A data
contract explicitly specifies not just the structure of the data (field names
and types) but also the semantic constraints that a valid payload must satisfy.

**Why data contracts matter in biomedical IoT:**  
In standard IoT pipelines, a missing or out-of-range sensor reading might be
silently stored as-is, corrupting downstream analytics. In a healthcare context,
this is unacceptable: a falsely low RMSSD value could trigger an unnecessary
alert, while a falsely normal value might mask a genuine physiological event.
Data contracts enforce quality at the entry point, guaranteeing that everything
stored in InfluxDB and visualized in Grafana represents physiologically plausible,
structurally complete data.

**Validation is implemented with [Pandera](https://pandera.readthedocs.io/)**,
a statistical data validation library for Python that extends Pandas with
declarative schema definitions.

### Validation layers

This project implements three distinct validation layers, each with a different
scope and responsibility:

**Layer 1 — Edge pre-filter** (gateway.py)  
Discards samples that are physiologically impossible before they enter the
RMSSD computation. Operates on individual raw samples. Purpose: protect the
mathematical model from corrupted inputs.

```
RR interval:  [300 ms, 1600 ms]   → corresponds to [37.5, 200 bpm]
SpO2:         [85%, 100%]
Acc magnitude: [0, 6000 milli-g]
```

**Layer 2 — Pandera schema validation** (validator.py)  
Validates aggregated payloads against JSON-defined schemas. Operates on complete
message payloads. Uses `lazy=True` to collect all violations in a single pass,
providing a complete error report rather than stopping at the first failure.

```python
# Example: HRV schema excerpt
"rmssd_ms":  { "type": "float", "checks": { "in_range": [1.0, 300.0] } }
"mean_hr_bpm": { "type": "float", "checks": { "in_range": [30.0, 220.0] } }
"operator_id": { "type": "str",   "checks": { "str_matches": "^operator_[a-zA-Z0-9_]+$" } }
```

**Layer 3 — Cross-field consistency check** (validator.py)  
Validates relationships between fields that Pandera cannot express in a
single-column check. Specifically, verifies that heart rate and RR interval
are mutually consistent:

```
|HR_measured - (60000 / RR_measured)| ≤ 5 bpm
```

This cross-field check catches cases where HR and RR were computed from
different time windows or corrupted independently — a subtle error that
single-field range checks cannot detect.

**Validation error taxonomy:**

| Error type | Severity | Example |
|---|---|---|
| Missing required field | critical | `rmssd_ms` absent |
| Wrong type | critical | `rmssd_ms: "hello"` |
| Clinical range violation on vital field | critical | `mean_spo2_percent: 70.0` |
| Clinical range violation on secondary field | warning | `lf_hf_ratio: 25.0` |
| Cross-field inconsistency | warning | HR and RR mismatch |
| Invalid operator_id format | critical | `"INVALID ID"` |

Failed validations are persisted in InfluxDB under the `validation_log`
measurement, enabling audit trail analysis and data quality monitoring over time.

---

## 8. Tech Stack

| Category | Technology | Version | Role |
|---|---|---|---|
| **IoT Simulation** | Python | 3.11 | Fog sensor simulation |
| | paho-mqtt | 2.1.0 | MQTT client (publish) |
| | numpy | 1.26.4 | Ornstein-Uhlenbeck process |
| **Edge Processing** | Python | 3.11 | Gateway logic |
| | scipy | 1.13.0 | Welch PSD for LF/HF |
| | numpy | 1.26.4 | RMSSD, SDNN, postural math |
| **Message Broker** | Eclipse Mosquitto | 2.0 | MQTT broker |
| **Backend** | FastAPI | 0.116.1 | REST API + WebSocket + lifespan |
| | uvicorn | 0.35.0 | ASGI server |
| | paho-mqtt | 2.1.0 | MQTT subscriber (thread-safe bridge) |
| | asyncio | stdlib | Async event loop |
| **Validation** | Pandera | 0.25.0 | Clinical data contracts |
| | Pandas | 2.3.1 | DataFrame-based validation |
| **Database** | InfluxDB | 2.7 | Time-series storage (Flux query) |
| | influxdb-client | 1.49.0 | Python write API |
| **Visualization** | Grafana | latest | Dashboard + alert rules |
| **Orchestration** | Docker Compose | v3.8 | Single-command deployment |
| **Testing** | pytest | latest | Unit tests (validator + twin) |

---

## 9. Project Structure

```
telemedical-digital-twin/
│
├── docker-compose.yml              # Full stack orchestration
├── .env.example                    # Environment variables template
├── .gitignore
├── README.md
│
├── fog_sensors/                    # FOG LAYER — wearable simulation
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── config.py                   # MQTT settings, topic names, constants
│   ├── main.py                     # Launches both sensors in parallel threads
│   ├── sensor_hr_spo2.py           # HR + RR interval (OU process) + SpO2
│   └── sensor_accelerometer.py    # IMU 3-axis + posture profiles + anomalies
│
├── edge_gateway/                   # EDGE LAYER — aggregation + HRV computation
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── config.py
│   ├── hrv_engine.py               # RMSSD, SDNN, LF/HF — independently testable
│   ├── posture_engine.py           # Trunk inclination, activity, postural load
│   └── gateway.py                  # MQTT subscriber + aggregation loop (threading)
│
├── backend/                        # CLOUD LAYER — twin, validation, persistence
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── config.py
│   ├── main.py                     # FastAPI app, lifespan, WebSocket, consumer
│   ├── mqtt_manager.py             # paho ↔ asyncio bridge (call_soon_threadsafe)
│   ├── influx_writer.py            # 4 measurements: hrv, posture, twin, validation
│   ├── validator.py                # Pandera builder + cross-field checks
│   ├── digital_twin.py             # OperatorTwin + TwinState + AlertThresholds
│   ├── schemas/
│   │   ├── hrv_schema.json         # Clinical data contract (HRV)
│   │   └── posture_schema.json     # Clinical data contract (posture)
│   └── tests/
│       ├── test_validator.py       # 10 tests: valid, range violations, cross-field
│       └── test_digital_twin.py    # 10 tests: fatigue model, alerts, history
│
├── mosquitto/
│   └── config/mosquitto.conf       # Broker: port 1883 + WebSocket 9001
│
└── grafana/
    └── provisioning/
        ├── datasources/
        │   └── influxdb.yml        # Auto-configured InfluxDB datasource (Flux)
        ├── dashboards/
        │   ├── dashboard_provider.yml
        │   └── operator_twin.json  # 8-panel dashboard, auto-provisioned
        └── alerting/
            └── rules.yml           # 3 alert rules: fatigue, stress, SpO2
```

---

## 10. Quick Start

### Prerequisites

- **Docker Desktop** (Windows / macOS) or **Docker Engine + Compose plugin**
  (Linux). Docker Desktop includes Compose; for Linux follow the
  [official installation guide](https://docs.docker.com/compose/install/).
- Ports **3000**, **8000**, **8086**, **1883** available on the host machine.
  If port 1883 is occupied, change the host mapping in `docker-compose.yml`
  (e.g. `"1884:1883"`) — the internal container port remains 1883.

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/telemedical-digital-twin.git
cd telemedical-digital-twin

# 2. Create the environment file from the template
cp .env.example .env
# Edit .env if you want custom credentials (not required for local dev)

# 3. Build and start the full stack
docker-compose up --build

# To run in background:
docker-compose up --build -d

# 4. Verify all containers are running
docker-compose ps
```

You should see 5 containers running: `mosquitto`, `fog_sensors`,
`edge_gateway`, `influxdb`, `backend`, `grafana`.

### Access the services

| Service | URL | Default credentials |
|---|---|---|
| **Grafana Dashboard** | http://localhost:3000 | `admin` / `admin` |
| **FastAPI Swagger UI** | http://localhost:8000/docs | — |
| **FastAPI ReDoc** | http://localhost:8000/redoc | — |
| **InfluxDB UI** | http://localhost:8086 | from `.env` |
| **WebSocket stream** | `ws://localhost:8000/ws/live` | — |

### View live logs

```bash
# All containers
docker-compose logs -f

# Specific container
docker-compose logs -f backend
docker-compose logs -f edge_gateway
docker-compose logs -f fog_sensors
```

### Shutdown

```bash
docker-compose down          # Stop containers, preserve volumes
docker-compose down -v       # Stop containers AND delete all data volumes
```

---

## 11. REST API Reference

Full interactive documentation available at `http://localhost:8000/docs`.

### `GET /health`

Returns backend status and operator ID.

```json
{
  "status": "ok",
  "operator_id": "operator_001"
}
```

### `GET /twin/state`

Returns the current Digital Twin state snapshot.

```json
{
  "operator_id": "operator_001",
  "timestamp_ms": 1700000000000,
  "fatigue_score": 34.7,
  "stress_index": 0.42,
  "postural_load": 28.5,
  "composite_score": 41.2,
  "alert_active": false,
  "alert_level": "none",
  "alert_type": null,
  "rmssd_ms": 48.3,
  "mean_hr_bpm": 71.2,
  "mean_spo2_percent": 98.1,
  "session_minutes": 47.3
}
```

### `GET /twin/history?n=50`

Returns the last `n` Digital Twin state snapshots (default: 50).
Useful for building trend charts or exporting session data.

```json
{
  "history": [ { ...state_1 }, { ...state_2 }, ... ]
}
```

---

## 12. WebSocket Live Stream

Connect to `ws://localhost:8000/ws/live` to receive real-time updates as JSON.

Upon connection, the server immediately sends an `initial_state` message with
the current twin state. Subsequently, one message is broadcast for each
processed data batch (~every 10 seconds, matching the gateway aggregation
interval).

### Message types

**`hrv_update`** — new HRV data processed:
```json
{
  "type": "hrv_update",
  "payload": { "rmssd_ms": 45.2, "mean_hr_bpm": 72.1, ... },
  "twin_state": { "fatigue_score": 31.4, "composite_score": 38.7, ... }
}
```

**`posture_update`** — new postural data processed:
```json
{
  "type": "posture_update",
  "payload": { "trunk_inclination_deg": 18.3, "postural_load_score": 35.1, ... },
  "twin_state": { ... }
}
```

**`alert`** — clinical threshold crossed:
```json
{
  "type": "alert",
  "alert": {
    "operator_id": "operator_001",
    "alert_level": "warning",
    "alert_type": "elevated_fatigue",
    "fatigue_score": 63.2,
    "recommendation": "Fatigue is increasing. Plan a break within the next 20 minutes."
  }
}
```

**`validation_error`** — payload rejected by Pandera:
```json
{
  "type": "validation_error",
  "topic": "iot/operator_001/aggregated/hrv",
  "errors": [
    {
      "field": "rmssd_ms",
      "check": "in_range",
      "value": 450.0,
      "severity": "critical",
      "message": "Field 'rmssd_ms' fails check 'in_range' with value '450.0'"
    }
  ]
}
```

**`initial_state`** — sent immediately upon WebSocket connection:
```json
{
  "type": "initial_state",
  "state": { ...full twin state... }
}
```

---

## 13. Grafana Dashboard & Alerts

The dashboard is fully provisioned via code — no manual configuration required.
It is available at `http://localhost:3000` immediately after `docker-compose up`.

### Dashboard panels

| # | Panel | Type | Measurement | Description |
|---|---|---|---|---|
| 1 | Composite Score | Gauge | `twin_state` | Weighted aggregate 0-100, color-coded by threshold |
| 2 | Alert Level | Stat | `twin_state` | Current alert state with background color |
| 3 | Session Duration | Stat | `twin_state` | Minutes since session start |
| 4 | Fatigue Score | Time series | `twin_state` | Fatigue trajectory over shift |
| 5 | Stress Index | Time series | `twin_state` | HRV-derived stress, 0-1 |
| 6 | RMSSD | Time series | `hrv_metrics` | Raw HRV metric (inverted threshold: red=low) |
| 7 | Heart Rate | Time series | `hrv_metrics` | Mean HR per aggregation window |
| 8 | Postural Load | Time series | `posture_metrics` | Biomechanical risk score |

### Threshold color scheme (consistent across panels)

| Score range | Color | Clinical meaning |
|---|---|---|
| 0–60 | Green | Normal operating range |
| 60–70 | Yellow | Elevated — monitor closely |
| 70–82 | Orange | Warning threshold approaching |
| 82–100 | Red | Critical — intervention recommended |

### Alert rules

| Alert | Condition | Pending period | Severity |
|---|---|---|---|
| High Fatigue | fatigue_score > 80 | 1 minute | Critical |
| Critical Stress | stress_index > 0.85 | 2 minutes | Critical |
| Low SpO2 | mean_spo2_percent < 95 | Immediate | Warning |

The pending period prevents alert flapping from transient signal spikes. The
2-minute pending period for stress alerts reflects the clinical guideline that
a single elevated HRV reading is less meaningful than sustained sympathetic
dominance over multiple consecutive windows.

---

## 14. Running the Tests

```bash
# Navigate to the backend directory
cd backend

# Install test dependencies (if running outside Docker)
pip install pytest pandera pandas numpy

# Run all tests with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_validator.py -v
pytest tests/test_digital_twin.py -v
```

### Test coverage summary

**`test_validator.py`** (10 tests):
- Valid HRV payload → passes validation
- RMSSD too low / too high → fails with field-level error
- SpO2 below critical threshold → fails with `severity: critical`
- SpO2 null → accepted (nullable field)
- HR / RR cross-field inconsistency → fails with `cross_field_consistency`
- Invalid `operator_id` format → fails regex check
- Missing required field → fails validation
- Valid posture payload → passes
- Trunk inclination > 90° → fails range check
- Activity level > 1.0 → fails range check

**`test_digital_twin.py`** (10 tests):
- Initial fatigue score is zero
- Stress index low for high RMSSD
- Stress index high for low RMSSD
- Fatigue accumulates under sustained stress
- Fatigue remains low under normal HRV conditions
- No alert under normal conditions
- Critical alert fires under extreme stress with lowered thresholds
- Postural alert fires when load exceeds critical threshold
- History grows with each update
- Reset session clears state and history

---

## 15. Known Limitations & Honest Disclaimers

This section is provided in the spirit of scientific integrity. These
limitations do not diminish the engineering value of the project, but they must
be clearly communicated to avoid misrepresentation.

**LF/HF ratio is a frequency-domain estimate, not a clinical measurement.**  
Reliable LF/HF analysis requires at minimum 5 continuous minutes of RR interval
data (~300–400 beats) at stationarity (Task Force, 1996). The 20-beat sliding
window used in this project provides a spectral resolution of approximately
0.05 Hz, which is insufficient to cleanly separate the LF (0.04–0.15 Hz) and
HF (0.15–0.40 Hz) bands. The computed LF/HF values should be interpreted as
directional indicators only. Every payload explicitly carries
`"lf_hf_is_estimated": true` to communicate this limitation downstream.

**The fatigue model is not individually calibrated.**  
The parameters τ_recovery = 30 min and τ_accumulation = 10 min are literature-
derived population averages. Individual fatigue dynamics vary significantly
based on fitness level, sleep quality, age, medication, and prior exertion.
In a production deployment, these parameters would require a personalized
calibration phase using historical data for each operator.

**Sensor data is simulated.**  
The fog layer uses a mathematical model (Ornstein-Uhlenbeck) that approximates
the statistical properties of real HRV series but does not capture all
physiological phenomena (e.g., respiratory sinus arrhythmia, postural changes
in HR, circadian rhythms). The accelerometer model uses fixed archetypal
posture profiles rather than continuous biomechanical simulation. Integration
with physical BLE wearables would require a hardware gateway (e.g., Raspberry Pi
with a BLE-to-MQTT bridge) not implemented here.

**This system is not a medical device.**  
The outputs of this system — fatigue score, stress index, alerts — are
indicative metrics for occupational wellness monitoring and are not intended
for clinical diagnosis, treatment decisions, or any regulatory-approved
medical use. They do not constitute a substitute for professional medical
assessment.

**Single-operator architecture.**  
The current implementation supports a single operator instance per deployment.
Multi-operator support would require topic-level routing by `operator_id`,
multiple `OperatorTwin` instances managed by a registry, and per-operator
threshold configuration.

---

## 16. Future Work

- **Multi-operator support**: `operator_id`-keyed twin registry, per-operator
  threshold profiles, aggregated team-level dashboard.

- **BLE gateway integration**: Raspberry Pi container with `bluepy` or
  `bleak` library bridging real wearable data to MQTT, replacing the fog
  simulation layer.

- **Personalized fatigue calibration**: Bayesian parameter estimation of
  τ_recovery and τ_accumulation from historical session data, producing
  operator-specific model parameters.

- **Extended HRV analysis**: 5-minute analysis windows for clinically valid
  LF/HF computation; addition of pNN50, triangular interpolation index (TINN),
  and approximate entropy (ApEn) as complexity metrics.

- **Machine learning fatigue classifier**: Replace the parametric fatigue model
  with a supervised classifier (LSTM or gradient boosting) trained on labeled
  HRV sessions, with RMSSD, SDNN, LF/HF, and postural load as features.

- **Shift-level reporting**: Automated end-of-shift PDF report summarizing
  fatigue trajectory, peak stress events, postural risk exposure time, and
  recommended recovery actions.

- **Cloud deployment**: AWS/GCP deployment with InfluxDB Cloud, Grafana Cloud,
  and Fargate/Cloud Run containers, replacing the local Docker Compose stack.

---

## 17. References

**HRV Standards and Clinical Guidelines**

- Task Force of the European Society of Cardiology and the North American
  Society of Pacing and Electrophysiology. (1996). *Heart Rate Variability:
  Standards of Measurement, Physiological Interpretation, and Clinical Use.*
  Circulation, 93(5), 1043–1065.

- Shaffer, F., & Ginsberg, J. P. (2017). *An Overview of Heart Rate Variability
  Metrics and Norms.* Frontiers in Public Health, 5, 258.

- Camm, A. J., et al. (1996). *Heart rate variability: standards of measurement,
  physiological interpretation and clinical use.* European Heart Journal, 17(3),
  354–381.

**Fatigue and Sleep Regulation Models**

- Borbély, A. A. (1982). *A two process model of sleep regulation.*
  Human Neurobiology, 1(3), 195–204.

- Daan, S., Beersma, D. G., & Borbély, A. A. (1984). *Timing of human sleep:
  recovery process gated by a circadian pacemaker.* American Journal of
  Physiology, 246(2), R161–R183.

- Åkerstedt, T., & Folkard, S. (1997). *The three-process model of alertness
  and its use in practical applications.* Acta Physiologica Scandinavica,
  Supplement, 640, 49–56.

**Stochastic Processes and HRV Simulation**

- Uhlenbeck, G. E., & Ornstein, L. S. (1930). *On the Theory of the Brownian
  Motion.* Physical Review, 36(5), 823–841.

- McSharry, P. E., Clifford, G. D., Tarassenko, L., & Smith, L. A. (2003).
  *A dynamical model for generating synthetic electrocardiogram signals.*
  IEEE Transactions on Biomedical Engineering, 50(3), 289–294.

**Ergonomics and Postural Assessment**

- Hignett, S., & McAtamney, L. (2000). *Rapid Entire Body Assessment (REBA).*
  Applied Ergonomics, 31(2), 201–205.

- Karhu, O., Kansi, P., & Kuorinka, I. (1977). *Correcting working postures in
  industry: A practical method for analysis.* Applied Ergonomics, 8(4), 199–201.
  [OWAS method]

- Waters, T. R., Putz-Anderson, V., & Garg, A. (1994). *Applications Manual for
  the Revised NIOSH Lifting Equation.* National Institute for Occupational
  Safety and Health.

**Digital Twin and IoT Architecture**

- Grieves, M. (2014). *Digital twin: Manufacturing excellence through virtual
  factory replication.* White paper, 1–7.

- ISO 23247-1:2021. *Automation systems and integration — Digital twin framework
  for manufacturing — Part 1: Overview and general principles.*

- Shi, W., Cao, J., Zhang, Q., Li, Y., & Xu, L. (2016). *Edge Computing: Vision
  and Challenges.* IEEE Internet of Things Journal, 3(5), 637–646.

- OASIS MQTT Technical Committee. (2019). *MQTT Version 5.0.*
  OASIS Standard. https://docs.oasis-open.org/mqtt/mqtt/v5.0/

**Software and Libraries**

- Nikas, N. (2021). *Pandera: Statistical Data Validation for Pandas.*
  Journal of Open Source Software, 6(58), 2852.

- Ahmeterenokur9. *Data Validation and Data Contracts.*
  GitHub repository (reference architecture for the validation layer).
  https://github.com/ahmeterenokur9/Data-Validation-and-Data-Contracts

---
## Author

<div style="display: flex; flex-direction: column; gap: 25px;">
    <!-- Davide Ziglioli -->
    <div style="display: flex; align-items: center; gap: 15px;">
        <img src="ziglioli.jpg" width="60" style="border-radius: 50%; border: 2px solid #eee;"/>
        <div>
        <h3 style="margin: 0;">Davide Ziglioli</h3>
        <p style="margin: 4px 0;">Digital Automation Engineering Graduated Student<br> University of Modena and Reggio Emilia, Department of Sciences and Methods for Engineering (DISMI)</p>
        <div>
            <a href="https://www.linkedin.com/in/davide-ziglioli/">
            <img src="https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat-square&logo=linkedin"/>
            </a>
            <a href="https://github.com/davide-z99" style="margin-left: 8px;">
            <img src="https://img.shields.io/badge/GitHub-Profile-black?style=flat-square&logo=github"/>
            </a>
        </div>
        </div>
    </div>
</div>

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built with Python 3.11, FastAPI, InfluxDB 2.7, Grafana, Eclipse Mosquitto,
and Docker Compose. Designed as a portfolio project demonstrating IoT systems
engineering, biomedical signal processing, and Digital Twin modeling.*
