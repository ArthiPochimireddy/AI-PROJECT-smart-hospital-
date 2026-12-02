import heapq
from dataclasses import dataclass

@dataclass
class Patient:
    patient_id: str
    name: str
    age: int
    heart_rate: int       # bpm (Normal: 60-100)
    spo2: int             # % Oxygen saturation (Normal: 95-100)
    systolic_bp: int      # mmHg (Normal: 90-140)
    pain_level: int       # Scale 1-10
    arrival_order: int    # Order of arrival at ER

class TriageAgent:
    """
    A Utility-Based AI Agent that evaluates patient vitals using a weighted
    clinical utility function and allocates limited hospital resources via a priority queue.
    """
    def __init__(self, icu_beds: int, doctors: int):
        self.icu_beds = icu_beds
        self.doctors = doctors

    def calculate_utility(self, p: Patient) -> float:
        """
        Computes a Clinical Urgency Utility Score (0 to 100) across 5 weighted factors:
        - Oxygen Saturation (SpO2): up to 35 pts
        - Heart Rate Deviation: up to 25 pts
        - Blood Pressure Deviation: up to 20 pts
        - Reported Pain Level: up to 12 pts
        - Age Vulnerability: up to 8 pts
        """
        # 1. Oxygen Saturation Risk (Max 35)
        spo2_score = min(35.0, max(0.0, (95 - p.spo2) * 3.5))

        # 2. Heart Rate Risk (Max 25)
        if p.heart_rate < 60:
            hr_score = min(25.0, (60 - p.heart_rate) * 0.8)
        elif p.heart_rate > 100:
            hr_score = min(25.0, (p.heart_rate - 100) * 0.5)
        else:
            hr_score = 0.0

        # 3. Systolic Blood Pressure Risk (Max 20)
        if p.systolic_bp < 90:
            bp_score = min(20.0, (90 - p.systolic_bp) * 0.8)
        elif p.systolic_bp > 140:
            bp_score = min(20.0, (p.systolic_bp - 140) * 0.35)
        else:
            bp_score = 0.0

        # 4. Pain Intensity (Max 12)
        pain_score = (p.pain_level / 10.0) * 12.0

        # 5. Age Vulnerability (Max 8)
        if p.age >= 65 or p.age <= 5:
            age_score = 8.0
        elif p.age >= 50:
            age_score = 4.0
        else:
            age_score = 0.0

        total_utility = round(spo2_score + hr_score + bp_score + pain_score + age_score, 1)
        return min(100.0, total_utility)

    def classify_triage_level(self, utility: float) -> str:
        """Maps utility score to standard Emergency Severity Index (ESI) levels."""
        if utility >= 65.0:
            return "Critical (Level 1)"
        elif utility >= 40.0:
            return "Urgent (Level 2)"
        elif utility >= 20.0:
            return "Semi-Urgent (Level 3)"
        return "Non-Urgent (Level 4)"

    def allocate_resources(self, patients: list[Patient]) -> tuple[list[dict], float]:
        """
        Uses a max-priority queue to assign scarce ICU beds and doctors to the
        highest-utility patients first, comparing wait times against FIFO order.
        """
        priority_queue = []
        for p in patients:
            utility = self.calculate_utility(p)
            # Negative utility turns Python's min-heap into a max-priority queue
            heapq.heappush(priority_queue, (-utility, p.arrival_order, p))

        icu_left = self.icu_beds
        docs_left = self.doctors
        waiting_count = 0
        results = []

        while priority_queue:
            neg_util, _, p = heapq.heappop(priority_queue)
            utility = -neg_util
            level = self.classify_triage_level(utility)

            if level == "Critical (Level 1)" and icu_left > 0:
                action = "ICU / Resuscitation Bay"
                icu_left -= 1
                ai_wait = 0
            elif docs_left > 0:
                action = "Emergency Doctor Assigned"
                docs_left -= 1
                ai_wait = 5
            else:
                waiting_count += 1
                action = f"Waiting Queue (#{waiting_count})"
                ai_wait = 15 + (waiting_count * 10)

            # Calculate what the wait time would have been under naive First-Come-First-Served
            total_immediate_slots = self.icu_beds + self.doctors
            if p.arrival_order <= total_immediate_slots:
                fifo_wait = 5
            else:
                fifo_wait = 15 + ((p.arrival_order - total_immediate_slots) * 10)

            results.append({
                "Priority Rank": len(results) + 1,
                "Patient ID": p.patient_id,
                "Name": p.name,
                "Age": p.age,
                "Vitals (HR / SpO2 / BP)": f"{p.heart_rate} bpm | {p.spo2}% | {p.systolic_bp}",
                "Pain (1-10)": p.pain_level,
                "Utility Score": utility,
                "Triage Level": level,
                "Agent Action": action,
                "AI Wait (min)": ai_wait,
                "FIFO Wait (min)": fifo_wait,
            })

        # Average wait-time saved for Critical patients compared to FIFO
        critical_cases = [r for r in results if r["Triage Level"] == "Critical (Level 1)"]
        if critical_cases:
            avg_saved = round(
                sum(r["FIFO Wait (min)"] - r["AI Wait (min)"] for r in critical_cases) / len(critical_cases),
                1
            )
        else:
            avg_saved = 0.0

        return results, max(0.0, avg_saved)