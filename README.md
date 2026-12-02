# Smart Hospital Emergency Triage AI Agent (BTAM531 - CIA 3)

A **Utility-Based Intelligent AI Agent** built in Python that evaluates incoming emergency room patients using a Multi-Attribute Clinical Utility Function and allocates scarce ICU beds and doctors via a priority queue.

## Key Features
- **Multi-Criteria Utility Scoring:** Evaluates Oxygen Saturation ($SpO_2$), Heart Rate, Systolic Blood Pressure, Pain Intensity, and Age Vulnerability on a 0–100 scale.
- **Rational Resource Allocation:** Uses a max-priority queue (`heapq`) to assign ICU bays and doctors to the highest-utility patients first.
- **Performance Benchmarking:** Compares patient wait times under AI Utility Triage against a standard First-Come-First-Served (FIFO) queue.

## Files Included
- `agent.py` — Core `TriageAgent` and `Patient` classes implementing utility evaluation and priority-queue scheduling.
- `app.py` — Interactive Streamlit dashboard with live patient admission and Matplotlib analytics.
- `requirements.txt` — Required Python libraries (`streamlit`, `pandas`, `numpy`, `matplotlib`).

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt