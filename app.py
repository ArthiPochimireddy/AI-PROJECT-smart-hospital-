import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from agent import TriageAgent, Patient

st.set_page_config(page_title="Smart Hospital Triage AI Agent", layout="wide")
st.title("Smart Hospital Emergency Triage AI Agent")
st.markdown(
    "A **Utility-Based AI Agent** that perceives patient vitals, computes clinical urgency scores, "
    "and dynamically prioritizes limited ICU beds and doctors over standard First-Come-First-Served queues."
)

# Sidebar Resource Controls
st.sidebar.header("Hospital Resource Settings")
num_patients = st.sidebar.slider("Incoming ER Patients", min_value=5, max_value=15, value=8)
icu_beds = st.sidebar.slider("Available ICU Beds", min_value=1, max_value=5, value=2)
doctors = st.sidebar.slider("Available ER Doctors", min_value=1, max_value=6, value=3)

SAMPLE_NAMES = [
    "Aarav Sharma", "Priya Nair", "Rohan Verma", "Ananya Iyer", "Karthik Reddy",
    "Meera Menon", "Vikram Singh", "Divya Krishnan", "Siddharth Joshi", "Sneha Pillai",
    "Rahul Das", "Nandini Rao", "Arjun Patel", "Kavya Hegde", "Nikhil Kumar"
]

def generate_er_wave(count: int) -> list[Patient]:
    patients = []
    for i in range(count):
        # Mix critical, urgent, and minor cases realistically
        severity = np.random.choice(["critical", "urgent", "minor"], p=[0.25, 0.40, 0.35])
        if severity == "critical":
            hr = int(np.random.randint(125, 160))
            spo2 = int(np.random.randint(82, 90))
            bp = int(np.random.choice([np.random.randint(70, 85), np.random.randint(170, 200)]))
            pain = int(np.random.randint(8, 11))
            age = int(np.random.randint(55, 85))
        elif severity == "urgent":
            hr = int(np.random.randint(102, 128))
            spo2 = int(np.random.randint(90, 95))
            bp = int(np.random.randint(142, 170))
            pain = int(np.random.randint(5, 9))
            age = int(np.random.randint(25, 70))
        else:
            hr = int(np.random.randint(65, 98))
            spo2 = int(np.random.randint(96, 100))
            bp = int(np.random.randint(105, 135))
            pain = int(np.random.randint(1, 5))
            age = int(np.random.randint(18, 50))

        patients.append(Patient(
            patient_id=f"ER-{101 + i}",
            name=SAMPLE_NAMES[i % len(SAMPLE_NAMES)],
            age=age,
            heart_rate=hr,
            spo2=spo2,
            systolic_bp=bp,
            pain_level=pain,
            arrival_order=i + 1
        ))
    return patients

if "patients" not in st.session_state or st.sidebar.button("Simulate New Emergency Wave"):
    st.session_state.patients = generate_er_wave(num_patients)

# Optional: Live Custom Patient Admission (Great for Viva Demonstrations)
with st.sidebar.expander("Admit Custom Emergency Patient"):
    c_name = st.text_input("Patient Name", value="Lakshmi Narayanan")
    c_age = st.number_input("Age", min_value=1, max_value=100, value=72)
    c_hr = st.number_input("Heart Rate (bpm)", min_value=30, max_value=200, value=145)
    c_spo2 = st.number_input("Oxygen SpO2 (%)", min_value=70, max_value=100, value=85)
    c_bp = st.number_input("Systolic BP (mmHg)", min_value=50, max_value=230, value=80)
    c_pain = st.slider("Pain Level (1-10)", 1, 10, 9)
    if st.button("Admit Patient Now"):
        next_idx = len(st.session_state.patients) + 1
        st.session_state.patients.append(Patient(
            patient_id=f"ER-{100 + next_idx}",
            name=c_name,
            age=int(c_age),
            heart_rate=int(c_hr),
            spo2=int(c_spo2),
            systolic_bp=int(c_bp),
            pain_level=int(c_pain),
            arrival_order=next_idx
        ))
        st.success(f"Admitted {c_name} to ER!")

# Run Utility-Based Triage Agent
agent = TriageAgent(icu_beds=icu_beds, doctors=doctors)
results, avg_wait_saved = agent.allocate_resources(st.session_state.patients)
df = pd.DataFrame(results)

# Top Performance Metrics
critical_count = sum(1 for r in results if r["Triage Level"] == "Critical (Level 1)")
assigned_count = sum(1 for r in results if "Waiting Queue" not in r["Agent Action"])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total ER Patients", len(results))
col2.metric("Critical Cases (Level 1)", critical_count)
col3.metric("Patients Immediately Treated", f"{assigned_count} / {len(results)}")
col4.metric("Avg Critical Wait Saved vs FIFO", f"{avg_wait_saved} min")

# Prioritized Triage Table
st.subheader("AI-Prioritized Emergency Triage Queue")

def highlight_triage(val):
    colors = {
        "Critical (Level 1)": "background-color: #ff4b4b; color: white; font-weight: bold;",
        "Urgent (Level 2)": "background-color: #ffa421; color: black; font-weight: bold;",
        "Semi-Urgent (Level 3)": "background-color: #ffe169; color: black;",
        "Non-Urgent (Level 4)": "background-color: #d4edda; color: black;",
    }
    return colors.get(val, "")

styled_df = df.style.map(highlight_triage, subset=["Triage Level"])
st.dataframe(styled_df, hide_index=True)

# Visual Charts for Report Screenshots
col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    st.subheader("Clinical Utility Score by Patient")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    bar_colors = []
    for lvl in df["Triage Level"]:
        if "Critical" in lvl:
            bar_colors.append("#ff4b4b")
        elif "Urgent" in lvl and "Semi" not in lvl and "Non" not in lvl:
            bar_colors.append("#ffa421")
        elif "Semi-Urgent" in lvl:
            bar_colors.append("#f5c71a")
        else:
            bar_colors.append("#4caf50")

    ax1.barh(df["Patient ID"][::-1], df["Utility Score"][::-1], color=bar_colors[::-1])
    ax1.set_xlabel("Clinical Utility Score (0 - 100)")
    ax1.set_xlim(0, 105)
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    st.pyplot(fig1)

with col_chart2:
    st.subheader("Wait Time Comparison: AI Triage vs. FIFO")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    x = np.arange(len(df))
    width = 0.38
    ax2.bar(x - width/2, df["AI Wait (min)"], width, label="AI Utility Triage", color="#1f77b4")
    ax2.bar(x + width/2, df["FIFO Wait (min)"], width, label="Standard FIFO Queue", color="#b0b0b0")
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["Patient ID"], rotation=45)
    ax2.set_ylabel("Estimated Wait Time (minutes)")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    st.pyplot(fig2)