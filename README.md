# Smart Adaptive Traffic Control System (TÜBİTAK 2209-A)

An AI-assisted adaptive 4-way intersection control system combining **YOLOv8** real-time vehicle and ambulance detection, an **Arduino Uno** hardware signal controller, and a **discrete-event simulation & statistical benchmark suite** ($N = 180$ paired trials).

![Live Prototype Demo](live_prototype_evp_demo.png)

## Key Results

| Metric | Fixed-Time (20 s) | Adaptive YOLOv8 (`v8.3`) | Improvement |
| :--- | :---: | :---: | :---: |
| **Overall Mean Wait Time** ($N = 180$) | 38.88 s | **19.00 s** | **-51.13%** ($t = 35.86,\ p < 0.0001,\ d = 3.92$) |
| **Unbalanced Scenario Wait** ($n = 60$) | 43.1 s | **15.3 s** | Highest gain under asymmetric load |
| **Balanced Scenario Wait** ($n = 60$) | 35.1 s | **20.2 s** | Consistent reduction under uniform load |
| **Emergency Scenario Wait** ($n = 60$) | 38.5 s | **21.5 s** | Maintained while prioritizing ambulances |
| **Ambulance EVP Wait Time** ($n = 60$) | 39.56 s | **9.96 s** | **-74.8%** |
| **Detection Sensitivity (95% / 90% Recall)** | 38.88 s | **19.70 s / 20.38 s** | **-49.33% / -47.58%** (robust under missed detections) |
| **Conservative Hourly CO₂ Savings** | Baseline | **4.77 – 6.46 kg/h** | **~5.38 kg/h** average per intersection |
| **CPU Model Optimization (Intel Xeon @ 2.20 GHz)** | Target $\ge 3$ FPS | **6.46 FPS (ONNX) / 4.28 FPS (LiteRT INT8)** | **3.16 MB** compact INT8 footprint |

---

## Core Control Logic (`live_test_v8.3.py` & `smart_traffic.ino`)

* **Dynamic Green Allocation:** $T_{\text{green}} = \min(27, \max(6, 3 + 2(n - 1)))\,\text{s}$
* **Smart Round-Robin + Density Override:** Follows sequential service (`Lane 1 -> 4`), overriding to the heaviest waiting lane only when the queue difference is $\ge 2$ vehicles relative to the next sequential lane.
* **Anti-Starvation Guarantee:** Forces service for any waiting lane skipped for `STARVATION_LIMIT = 2` consecutive cycles.
* **Emergency Vehicle Preemption (EVP):** Geometric validation (aspect ratio `0.5–4.0`, max `35%` ROI area), temporal confirmation (`0.4 s`), active-cycle lock to prevent multi-ambulance ping-pong, and `+5.0 s` emergency base time.
* **Fail-Safe & Energy Saving:** Automatic `20 s` fixed-cycle fallback on camera disconnect; Deep Sleep mode (serial command `'8'`) after `2.0 s` of an empty intersection.

---

## Visual Benchmarks

### Edge CPU Model Optimization
![Model Optimization Benchmark](model_optimization_benchmark.png)

### Phase II Simulation: Waiting Time, EVP, Emissions & Recall Sensitivity
![Waiting Time Comparison](phase2_waiting_time_comparison_clean.png)
![EVP and CO2 Savings](phase2_evp_and_emissions_clean.png)
![Sensitivity Analysis](phase2_sensitivity_analysis_clean.png)

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `live_test_v8.3.py` | Real-time YOLOv8 (ONNX 640) perception, decision engine, dashboard, and serial interface |
| `smart_traffic.ino` | Arduino Uno 4-lane (12-LED) controller (`9600` baud, boot sync, amber clearance, deep sleep) |
| `phase2_simulation.py` | Standalone discrete-event simulation reproducing all 180 paired trials, statistics, CSVs, and charts |
| `phase2_180_trials_results_clean.csv` | Complete dataset of all 180 paired simulation trials (Unbalanced, Balanced, Emergency) |
| `phase2_sensitivity_summary.csv` | Aggregated statistical summary across 100%, 95%, and 90% detection recall levels |
| `Traffic_Model_Best.pt` | Trained YOLOv8 weights (PyTorch FP16, 5.96 MB) |
| `Traffic_Model_Best.onnx` | Exported ONNX model used in `v8.3` real-time inference (11.70 MB, 6.46 FPS on CPU) |
| `Traffic_Model_Best.tflite` | Exported LiteRT / TFLite FP32 weights (11.68 MB) |
| `Traffic_Model_Best_w8a32.tflite` | Quantized LiteRT INT8 (`w8a32`) edge weights (3.16 MB, 4.28 FPS on CPU) |
| `Accuracy.jpg` | Physical intersection prototype detection verification (cars & ambulance, `0.90–0.94` confidence) |
| `Arduino.jpg` | Arduino Uno 12-LED wiring diagram and physical hardware implementation |
| `live_prototype_evp_demo.png` | Live hardware-in-the-loop prototype test showing ROI counting and ambulance preemption |
| `model_optimization_benchmark.png` | Size and CPU FPS comparison across 6 exported model formats |
| `phase2_waiting_time_comparison_clean.png` | Mean waiting time by scenario and ANOVA reduction distribution |
| `phase2_evp_and_emissions_clean.png` | Ambulance EVP waiting time reduction and conservative hourly CO₂ savings |
| `phase2_sensitivity_analysis_clean.png` | Robustness analysis under 100%, 95%, and 90% detection recall |

---

## Reproducing the Simulation & Live System

### 1. Reproduce Phase II Simulation & Charts
```bash
pip install numpy pandas scipy matplotlib
python phase2_simulation.py
### 2. Run Live Prototype Controller
```bash
pip install ultralytics opencv-python onnxruntime pyserial numpy
python live_test_v8.3.py
```
*(Update `ARDUINO_PORT` in `live_test_v8.3.py` if needed; the script automatically enters simulation mode if no Arduino is connected.)*

## Physical Prototype Demo Video
Live demonstration of the 4-lane intersection prototype (real-time YOLOv8 detection, Arduino Uno 12-LED signaling, and Emergency Vehicle Priority / EVP):
- **Demo Video:** [`Realsimulation.mp4`](./Realsimulation.mp4) *(Hosted via Git LFS — click **View raw** to download and play)*
