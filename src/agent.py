"""Maintenance agent: score machines, diagnose the likely failure mode,
and raise a ServiceNow incident for high-risk equipment."""
import os

import pandas as pd
import requests
from dotenv import load_dotenv

from model import ALL_FEATURES, add_features, load_model

load_dotenv()


def diagnose(row: pd.Series) -> list[str]:
    """Explain WHY a machine is at risk, using engineering rules that match
    the dataset's documented failure modes."""
    reasons = []
    wear, torque = row["Tool wear [min]"], row["Torque [Nm]"]
    power = row["Power [W]"]
    if wear >= 200:
        reasons.append(f"Tool wear is {wear:.0f} min (replacement zone is 200-240 min)")
    if row["Temp difference [K]"] < 8.6 and row["Rotational speed [rpm]"] < 1380:
        reasons.append("Poor heat dissipation: small process/air temperature gap at low speed")
    if power < 3500 or power > 9000:
        reasons.append(f"Power {power:,.0f} W is outside the safe 3,500-9,000 W band")
    limit = {"L": 11000, "M": 12000, "H": 13000}[row["Type"]]
    if wear * torque > limit * 0.9:
        reasons.append(f"Overstrain risk: wear x torque = {wear*torque:,.0f} (limit {limit:,})")
    return reasons or ["Combined sensor pattern resembles past failures"]


def recommend(reasons: list[str]) -> str:
    text = " ".join(reasons).lower()
    if "tool wear" in text or "overstrain" in text:
        return "Schedule tool replacement and inspect spindle load."
    if "heat" in text:
        return "Check cooling system and increase rotational speed if within spec."
    if "power" in text:
        return "Check drive/motor settings and load; verify torque sensor calibration."
    return "Perform a general inspection at the next maintenance window."


def score_fleet(df: pd.DataFrame) -> pd.DataFrame:
    """Add risk score, priority and diagnosis to each machine."""
    bundle = load_model()
    df = add_features(df)
    df["Failure risk"] = bundle["pipeline"].predict_proba(df[ALL_FEATURES])[:, 1].round(3)
    df["Priority"] = pd.cut(df["Failure risk"], [-0.01, 0.3, 0.5, 0.8, 1.0],
                            labels=["4 - Low", "3 - Moderate", "2 - High", "1 - Critical"])
    return df


def build_ticket(row: pd.Series) -> dict:
    reasons = diagnose(row)
    action = recommend(reasons)
    machine = row.get("Product ID", f"UDI-{row.get('UDI')}")
    return {
        "short_description": f"Predicted failure risk {row['Failure risk']:.0%} on machine {machine}",
        "description": (
            f"Raised automatically by the AI Predictive Maintenance Agent.\n\n"
            f"Machine: {machine} (type {row['Type']})\n"
            f"Predicted failure risk: {row['Failure risk']:.0%}\n\n"
            "Why:\n- " + "\n- ".join(reasons) + "\n\n"
            f"Recommended action: {action}\n\n"
            "Readings: "
            f"air {row['Air temperature [K]']} K, process {row['Process temperature [K]']} K, "
            f"speed {row['Rotational speed [rpm]']:.0f} rpm, torque {row['Torque [Nm]']} Nm, "
            f"tool wear {row['Tool wear [min]']} min."
        ),
        "urgency": "1" if row["Failure risk"] >= 0.8 else "2",
        "impact": "2",
        "category": "hardware",
    }


def create_incident(ticket: dict) -> dict:
    """Create the incident in ServiceNow. Without credentials it runs in
    dry-run mode and just returns the ticket."""
    inst, user, pwd = (os.getenv("SN_INSTANCE"), os.getenv("SN_USER"), os.getenv("SN_PASSWORD"))
    if not (inst and user and pwd) or pwd == "your-password-here":
        return {"mode": "dry-run", "number": None, **ticket}
    r = requests.post(
        f"https://{inst}.service-now.com/api/now/table/incident",
        auth=(user, pwd), json=ticket, timeout=30,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
    )
    r.raise_for_status()
    res = r.json()["result"]
    return {"mode": "live", "number": res["number"], "sys_id": res["sys_id"], **ticket}


def run(top_n: int = 3) -> list[dict]:
    from data import load_data
    df, _ = load_data()
    threshold = float(os.getenv("RISK_THRESHOLD", 0.5))
    scored = score_fleet(df.sample(500, random_state=7))
    risky = scored[scored["Failure risk"] >= threshold].nlargest(top_n, "Failure risk")
    results = [create_incident(build_ticket(r)) for _, r in risky.iterrows()]
    for res in results:
        tag = res["number"] or "DRY-RUN"
        print(f"[{tag}] {res['short_description']}")
    return results


if __name__ == "__main__":
    run()
