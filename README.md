# AI Predictive Maintenance Agent

An AI agent that predicts industrial equipment failures and **automatically raises maintenance incidents in ServiceNow**, connecting machine learning to the enterprise workflow where maintenance teams actually work.

![Fleet overview](Fleet%20Overview.png)

| Machine diagnosis | Model performance |
|---|---|
| ![Machine diagnosis](Machine%20Diagnosis.png) | ![Model performance](Model%20Performance.png) |

## Why
In asset-heavy industries (oil & gas, utilities, manufacturing), unplanned equipment failure is expensive and unsafe. Predictive models alone are not enough: the insight has to reach the maintenance team inside their system of record. This project closes that loop:

**Sensor data → ML failure-risk model → diagnosis of the likely failure mode → ServiceNow incident with recommended action**

## What it does
- Trains a Random Forest model on the **AI4I 2020 Predictive Maintenance dataset** (UCI, 10,000 machine records) to predict machine failure.
- Adds engineering features: temperature gap, mechanical power, wear × torque.
- Explains **why** each machine is at risk (tool wear, heat dissipation, power band, overstrain) and recommends an action.
- Creates a prioritized **ServiceNow incident** through the ServiceNow REST Table API (urgency set from the risk score).
- Streamlit dashboard: fleet health, adjustable risk threshold, one-click ticket creation.

## Architecture
```
data.py   -> loads AI4I 2020 dataset (UCI)
model.py  -> feature engineering + Random Forest, saves model and metrics
agent.py  -> scores the fleet, diagnoses failure modes, builds & posts ServiceNow incidents
app.py    -> Streamlit dashboard
```

## Results
Trained on the UCI AI4I 2020 dataset (10,000 machine records, 3.4% failure rate), evaluated on a held-out 20% test set:

| Metric | Score |
|---|---|
| ROC-AUC | **0.977** |
| Precision (failure class, threshold 0.5) | **96.4%** |
| Recall (failure class, threshold 0.5) | **79.4%** |

The dashboard's *Model performance* tab shows the precision/recall trade-off live: lowering the alert threshold catches more failures at the cost of more false alarms.

## Dashboard
- **Fleet overview**: KPI cards, torque-vs-speed risk map, fleet by priority, risk distribution, and a ranked list of at-risk machines with the likely cause.
- **Machine diagnosis**: risk score, live readings, engineering explanation of *why* the machine was flagged, recommended action, and one-click ServiceNow incident creation.
- **Model performance**: threshold trade-off curve, feature importance, confusion matrix.
- **Incident log**: every incident raised in the session.

## Run it
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/model.py          # train + print metrics
cp .env.example .env         # add your ServiceNow developer instance details
python src/agent.py          # raise incidents for the riskiest machines
streamlit run app.py         # dashboard
```
Without ServiceNow credentials the agent runs in **dry-run mode** and shows the ticket it would create.

## Tech
Python, pandas, scikit-learn, Streamlit, ServiceNow REST API (Table API), python-dotenv.

## Author
Karim Abdelfattah, Computer Engineering, American University of Sharjah
