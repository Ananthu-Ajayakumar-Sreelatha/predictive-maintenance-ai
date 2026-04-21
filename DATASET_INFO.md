# 🚗 Vehicle Predictive Maintenance Intelligence System

An end-to-end data engineering and AI pipeline that monitors 
engine health, detects anomalies, and forecasts remaining 
useful life using real NASA turbofan sensor data.

---

## 🎯 Business Problem
Unplanned vehicle failures cost the automotive industry 
billions annually. This system predicts failures **before** 
they happen — enabling proactive maintenance scheduling.

---

## 🤖 AI Techniques Used

| Technique | Purpose |
|-----------|---------|
| **Isolation Forest** | Unsupervised anomaly detection on 21-sensor time-series data |
| **Meta Prophet** | Time-series forecasting of Remaining Useful Life (RUL) |
| **Feature Engineering** | Rolling averages, RUL calculation, failure flagging |

### Key Results
- Anomaly rate on **healthy engines : 0.4%**
- Anomaly rate on **at-risk engines : 31.3%**
- Predicted failure cycles for Engine 1: **Cycle 192**

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python + Pandas | Data pipeline |
| scikit-learn | Anomaly detection |
| Prophet | RUL forecasting |
| Streamlit | Interactive dashboard |
| Plotly | Visualizations |

---

## 📁 Dataset
**NASA CMAPSS Turbofan Engine Degradation Dataset**
- 100 engines
- 21 sensors per engine
- 20,631 total readings
- Run-to-failure recordings

---

## 🚀 How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run pipeline
python 02_pipeline.py

# Run anomaly detection
python 03_anomaly_detection.py

# Run forecasting
python 04_forecasting.py

# Launch dashboard
streamlit run 05_dashboard.py
```

---

## 👤 Author
MSc Data Science — University of Europe for Applied Sciences, 
Potsdam, Germany