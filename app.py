"""AI Predictive Maintenance Agent: operations dashboard.

Run:  streamlit run app.py
"""
import os
import sys
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent / "src"))
from agent import build_ticket, create_incident, diagnose, recommend, score_fleet  # noqa: E402
from data import TARGET, load_data  # noqa: E402
from model import ALL_FEATURES, add_features, load_model  # noqa: E402

st.set_page_config(page_title="AI Predictive Maintenance Agent", page_icon="⚙️", layout="wide")

PRIORITY_COLORS = {
    "1 - Critical": "#d64545",
    "2 - High": "#ef8a3c",
    "3 - Moderate": "#e3c04b",
    "4 - Low": "#3f9e6e",
}
PRIORITY_LABEL = {
    "1 - Critical": "🔴 Critical",
    "2 - High": "🟠 High",
    "3 - Moderate": "🟡 Moderate",
    "4 - Low": "🟢 Low",
}

# ---------- styling ----------
st.markdown(
    """
<style>
.block-container {padding-top: 3.2rem; padding-bottom: 2rem;}
.hero {background: linear-gradient(120deg, #0f2440 0%, #1c3d66 60%, #24507f 100%);
       color: #fff; padding: 22px 28px; border-radius: 14px; margin-bottom: 18px;
       display: flex; justify-content: space-between; align-items: center;}
.hero h1 {color: #fff; font-size: 1.75rem; margin: 0; padding: 0; font-weight: 700;}
.hero p {color: #c9d7ea; margin: 4px 0 0 0; font-size: 0.95rem;}
.pill {padding: 6px 14px; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
       white-space: nowrap;}
.pill.live {background: #1f7a4d; color: #e8fff2;}
.pill.dry {background: #5b6b80; color: #eef3f9;}
.kpi {background: #ffffff; border: 1px solid #e4e8ee; border-radius: 12px;
      padding: 14px 18px; box-shadow: 0 1px 2px rgba(16,24,40,.04);}
.kpi .label {color: #5b6574; font-size: 0.8rem; text-transform: uppercase;
             letter-spacing: .04em; font-weight: 600;}
.kpi .value {font-size: 1.9rem; font-weight: 700; color: #14213d; line-height: 1.2;
             margin-top: 4px;}
.kpi .sub {color: #7a8494; font-size: 0.8rem; margin-top: 2px;}
.kpi.red {border-left: 5px solid #d64545;}
.kpi.orange {border-left: 5px solid #ef8a3c;}
.kpi.blue {border-left: 5px solid #24507f;}
.kpi.green {border-left: 5px solid #3f9e6e;}
.reason {background: #fff5f2; border-left: 4px solid #d64545; padding: 10px 14px;
         border-radius: 8px; margin-bottom: 8px; color: #3a2a28;}
.action {background: #eef6ff; border-left: 4px solid #24507f; padding: 10px 14px;
         border-radius: 8px; color: #1b2d45;}
.riskbar {height: 14px; background: #edf0f4; border-radius: 999px; overflow: hidden;}
.riskbar > div {height: 100%; border-radius: 999px;}
.section-title {font-weight: 700; font-size: 1.05rem; color: #14213d; margin: 6px 0 8px 0;}
</style>
""",
    unsafe_allow_html=True,
)


def kpi(col, label, value, sub="", tone="blue"):
    col.markdown(
        f'<div class="kpi {tone}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


# ---------- data & model (cached) ----------
@st.cache_data(show_spinner="Loading sensor data…")
def get_data():
    return load_data()


@st.cache_resource(show_spinner="Loading model…")
def get_model():
    return load_model()


@st.cache_data
def get_fleet(size, seed):
    df, _ = get_data()
    return score_fleet(df.sample(size, random_state=seed))


@st.cache_data(show_spinner="Evaluating model…")
def evaluate():
    """Re-create the held-out test split used in training (same seed) so the
    dashboard can show honest test-set performance."""
    df, _ = get_data()
    df = add_features(df)
    X, y = df[ALL_FEATURES], df[TARGET]
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    proba = get_model()["pipeline"].predict_proba(X_te)[:, 1]
    rows = []
    for t in [round(0.1 + 0.05 * i, 2) for i in range(17)]:
        pred = proba >= t
        rows.append({
            "Threshold": t,
            "Recall": recall_score(y_te, pred, zero_division=0),
            "Precision": precision_score(y_te, pred, zero_division=0),
        })
    return y_te.to_numpy(), proba, pd.DataFrame(rows)


@st.cache_data
def feature_importance():
    pipe = get_model()["pipeline"]
    names = pipe.named_steps["pre"].get_feature_names_out()
    names = [n.split("__", 1)[-1].replace("Type_", "Machine type ") for n in names]
    imp = pipe.named_steps["clf"].feature_importances_
    return (pd.DataFrame({"Feature": names, "Importance": imp})
            .sort_values("Importance", ascending=False))


df_all, source = get_data()
metrics = get_model()["metrics"]
live = bool(os.getenv("SN_INSTANCE") and os.getenv("SN_PASSWORD")
            and os.getenv("SN_PASSWORD") != "your-password-here")
if "incidents" not in st.session_state:
    st.session_state.incidents = []

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### ⚙️ Control panel")
    fleet_size = st.slider("Machines in today's fleet", 50, 1000, 300, step=50)
    threshold = st.slider("Raise a ticket when risk ≥", 0.10, 0.95, 0.50, step=0.05,
                          help="Lower = catch more failures (higher recall) but more tickets.")
    types = st.multiselect("Machine quality type", ["L", "M", "H"], default=["L", "M", "H"],
                           help="L = low, M = medium, H = high quality variant")
    seed = st.number_input("Shift (random fleet sample)", 1, 99, 1)
    st.divider()
    st.markdown("**Model**")
    st.caption(
        f"Random Forest · {metrics['rows']:,} records · "
        f"{'UCI AI4I 2020' if source == 'uci' else 'simulated'} data · "
        f"failure rate {metrics['failure_rate']:.1%}"
    )
    st.markdown("**ServiceNow**")
    st.caption(f"Instance: {os.getenv('SN_INSTANCE', 'not set')} · "
               f"{'live' if live else 'dry-run'} mode")

# ---------- scoring ----------
fleet = get_fleet(fleet_size, int(seed))
fleet = fleet[fleet["Type"].isin(types)] if types else fleet.iloc[0:0]
risky = fleet[fleet["Failure risk"] >= threshold].sort_values("Failure risk", ascending=False)
critical = int((fleet["Priority"] == "1 - Critical").sum())

# ---------- header ----------
pill = (f'<span class="pill live">● Connected to ServiceNow · {os.getenv("SN_INSTANCE")}</span>'
        if live else '<span class="pill dry">● ServiceNow dry-run mode</span>')
st.markdown(
    f"""<div class="hero"><div>
    <h1>AI Predictive Maintenance Agent</h1>
    <p>Predicts machine failures before they happen and raises ServiceNow incidents automatically.</p>
    </div>{pill}</div>""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
kpi(k1, "Machines monitored", f"{len(fleet):,}", "in today's fleet", "blue")
kpi(k2, "Need attention", f"{len(risky)}", f"risk ≥ {threshold:.0%}", "orange")
kpi(k3, "Critical", f"{critical}", "risk ≥ 80%", "red")
kpi(k4, "Model ROC-AUC", f"{metrics['roc_auc']:.3f}", "on held-out test data", "green")
kpi(k5, "Incidents raised", f"{len(st.session_state.incidents)}", "this session", "blue")
st.write("")

tab_fleet, tab_diag, tab_model, tab_log = st.tabs(
    ["📊 Fleet overview", "🔧 Machine diagnosis", "🧠 Model performance", "🎫 Incident log"])

# ---------- tab 1: fleet ----------
with tab_fleet:
    left, right = st.columns([3, 2])
    plot_df = fleet.assign(Priority=fleet["Priority"].astype(str))
    color = alt.Color("Priority:N", scale=alt.Scale(domain=list(PRIORITY_COLORS),
                                                    range=list(PRIORITY_COLORS.values())),
                      legend=alt.Legend(orient="bottom", title=None))
    with left:
        st.markdown('<div class="section-title">Where the risk sits: torque vs speed</div>',
                    unsafe_allow_html=True)
        pts = plot_df.rename(columns={"Rotational speed [rpm]": "speed", "Torque [Nm]": "torque",
                                      "Failure risk": "risk", "Tool wear [min]": "wear",
                                      "Product ID": "machine"})
        scatter = (
            alt.Chart(pts).mark_circle(opacity=0.8, stroke="white", strokeWidth=0.5)
            .encode(
                x=alt.X("speed:Q", title="Rotational speed (rpm)", scale=alt.Scale(zero=False)),
                y=alt.Y("torque:Q", title="Torque (Nm)", scale=alt.Scale(zero=False)),
                size=alt.Size("risk:Q", scale=alt.Scale(range=[20, 380]), legend=None),
                color=color,
                order=alt.Order("risk:Q"),
                tooltip=[alt.Tooltip("machine:N", title="Machine"), "Type:N",
                         alt.Tooltip("risk:Q", title="Failure risk", format=".0%"), "Priority:N",
                         alt.Tooltip("wear:Q", title="Tool wear (min)"),
                         alt.Tooltip("torque:Q", title="Torque (Nm)"),
                         alt.Tooltip("speed:Q", title="Speed (rpm)")],
            ).properties(height=340)
        )
        st.altair_chart(scatter, use_container_width=True)
    with right:
        st.markdown('<div class="section-title">Fleet by priority</div>', unsafe_allow_html=True)
        counts = (plot_df["Priority"].value_counts()
                  .reindex(list(PRIORITY_COLORS), fill_value=0).reset_index())
        counts.columns = ["Priority", "Machines"]
        bars = (
            alt.Chart(counts).mark_bar(cornerRadiusEnd=4)
            .encode(y=alt.Y("Priority:N", sort=list(PRIORITY_COLORS), title=None),
                    x=alt.X("Machines:Q", title="Machines"),
                    color=alt.Color("Priority:N", scale=alt.Scale(
                        domain=list(PRIORITY_COLORS), range=list(PRIORITY_COLORS.values())),
                        legend=None),
                    tooltip=["Priority", "Machines"])
            .properties(height=180)
        )
        labels = bars.mark_text(align="left", dx=4, color="#14213d").encode(text="Machines:Q")
        st.altair_chart(bars + labels, use_container_width=True)
        st.markdown('<div class="section-title">Risk distribution</div>', unsafe_allow_html=True)
        hist = (
            alt.Chart(pts).mark_bar(color="#24507f", opacity=0.85)
            .encode(x=alt.X("risk:Q", bin=alt.Bin(step=0.05), title="Failure risk",
                            axis=alt.Axis(format="%")),
                    y=alt.Y("count():Q", title="Machines", scale=alt.Scale(type="symlog")))
            .properties(height=130)
        )
        rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
            color="#d64545", strokeDash=[4, 3], size=2).encode(x=alt.X("t:Q", title=None))
        st.altair_chart(hist + rule, use_container_width=True)

    st.markdown(f'<div class="section-title">{len(risky)} machines need attention '
                f'(risk ≥ {threshold:.0%})</div>', unsafe_allow_html=True)
    if len(risky):
        table = risky.assign(
            Status=risky["Priority"].astype(str).map(PRIORITY_LABEL),
            **{"Likely cause": [diagnose(r)[0] for _, r in risky.iterrows()]},
        )
        st.dataframe(
            table[["Product ID", "Type", "Status", "Failure risk", "Likely cause",
                   "Tool wear [min]", "Torque [Nm]", "Rotational speed [rpm]"]],
            hide_index=True, width="stretch",
            column_config={
                "Failure risk": st.column_config.ProgressColumn(
                    "Failure risk", format="%.2f", min_value=0, max_value=1),
                "Likely cause": st.column_config.TextColumn(width="large"),
            },
        )
    else:
        st.success("No machines above the threshold. The fleet looks healthy.")

# ---------- tab 2: diagnosis ----------
with tab_diag:
    if not len(risky):
        st.info("No at-risk machines at this threshold. Lower it in the control panel.")
    else:
        options = risky["Product ID"].tolist()
        pick = st.selectbox(
            "Select a machine", options,
            format_func=lambda p: f"{p}  ·  risk {risky.set_index('Product ID').loc[p, 'Failure risk']:.0%}")
        row = risky[risky["Product ID"] == pick].iloc[0]
        pr = str(row["Priority"])
        c = PRIORITY_COLORS[pr]
        a, b = st.columns([2, 3])
        with a:
            st.markdown(
                f'<div class="kpi" style="border-left:5px solid {c}">'
                f'<div class="label">Machine {pick} · type {row["Type"]}</div>'
                f'<div class="value" style="color:{c}">{row["Failure risk"]:.0%}</div>'
                f'<div class="sub">{PRIORITY_LABEL[pr]} priority</div>'
                f'<div class="riskbar" style="margin-top:10px"><div style="width:'
                f'{row["Failure risk"] * 100:.0f}%;background:{c}"></div></div></div>',
                unsafe_allow_html=True)
            st.write("")
            st.markdown('<div class="section-title">Live readings</div>', unsafe_allow_html=True)
            r1, r2 = st.columns(2)
            r1.metric("Tool wear", f"{row['Tool wear [min]']:.0f} min")
            r2.metric("Torque", f"{row['Torque [Nm]']:.1f} Nm")
            r1.metric("Speed", f"{row['Rotational speed [rpm]']:.0f} rpm")
            r2.metric("Power", f"{row['Power [W]']:,.0f} W")
            r1.metric("Process temp", f"{row['Process temperature [K]']:.1f} K")
            r2.metric("Temp gap", f"{row['Temp difference [K]']:.1f} K")
        with b:
            reasons = diagnose(row)
            st.markdown('<div class="section-title">Why the agent flagged it</div>',
                        unsafe_allow_html=True)
            for r in reasons:
                st.markdown(f'<div class="reason">⚠️ {r}</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Recommended action</div>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="action">🛠️ {recommend(reasons)}</div>',
                        unsafe_allow_html=True)
            st.write("")
            ticket = build_ticket(row)
            with st.expander("Preview the ServiceNow incident"):
                st.markdown(f"**Short description:** {ticket['short_description']}  \n"
                            f"**Urgency:** {ticket['urgency']} · **Impact:** {ticket['impact']} · "
                            f"**Category:** {ticket['category']}")
                st.code(ticket["description"], language=None)
            if st.button("🎫 Create ServiceNow incident", type="primary"):
                try:
                    res = create_incident(ticket)
                except Exception as e:  # network / auth errors shown, not crashed
                    st.error(f"ServiceNow rejected the request: {e}")
                else:
                    st.session_state.incidents.append({
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "Incident": res["number"] or "DRY-RUN",
                        "Machine": pick,
                        "Risk": row["Failure risk"],
                        "Urgency": ticket["urgency"],
                        "Summary": ticket["short_description"],
                    })
                    if res["mode"] == "live":
                        st.success(f"Incident **{res['number']}** created in ServiceNow.")
                    else:
                        st.info("Dry-run: add your ServiceNow details to `.env` "
                                "to create real incidents.")

# ---------- tab 3: model ----------
with tab_model:
    y_te, proba, curve = evaluate()
    m1, m2, m3, m4 = st.columns(4)
    pred = proba >= threshold
    kpi(m1, "ROC-AUC", f"{metrics['roc_auc']:.3f}", "1.0 = perfect ranking", "green")
    kpi(m2, f"Recall @ {threshold:.2f}", f"{recall_score(y_te, pred, zero_division=0):.0%}",
        "failures caught", "orange")
    kpi(m3, f"Precision @ {threshold:.2f}",
        f"{precision_score(y_te, pred, zero_division=0):.0%}", "alerts that were real", "blue")
    kpi(m4, "Test set", f"{len(y_te):,}", f"{int(y_te.sum())} real failures", "blue")
    st.write("")
    l, r = st.columns(2)
    with l:
        st.markdown('<div class="section-title">Threshold trade-off: catch more vs fewer '
                    'false alarms</div>', unsafe_allow_html=True)
        long = curve.melt("Threshold", var_name="Metric", value_name="Score")
        line = (alt.Chart(long).mark_line(point=True, strokeWidth=2.5)
                .encode(x=alt.X("Threshold:Q", title="Alert threshold"), y=alt.Y("Score:Q", axis=alt.Axis(format="%"),
                                                 scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color("Metric:N", scale=alt.Scale(
                            domain=["Recall", "Precision"], range=["#ef8a3c", "#24507f"]),
                            legend=alt.Legend(orient="bottom", title=None)),
                        tooltip=["Threshold", "Metric", alt.Tooltip("Score:Q", format=".0%")])
                .properties(height=300))
        st.altair_chart(line + rule, use_container_width=True)
        st.caption("Move the threshold in the control panel: the red line shows where you are.")
    with r:
        st.markdown('<div class="section-title">What the model looks at</div>',
                    unsafe_allow_html=True)
        fi = feature_importance().head(9)
        st.altair_chart(
            alt.Chart(fi).mark_bar(color="#24507f", cornerRadiusEnd=4)
            .encode(y=alt.Y("Feature:N", sort="-x", title=None),
                    x=alt.X("Importance:Q", axis=alt.Axis(format="%")),
                    tooltip=["Feature", alt.Tooltip("Importance:Q", format=".1%")])
            .properties(height=300), use_container_width=True)
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    st.markdown('<div class="section-title">Confusion matrix on the test set</div>',
                unsafe_allow_html=True)
    cm = pd.DataFrame({"": ["Actually OK", "Actually failed"],
                       "Predicted OK": [tn, fn], "Predicted failure": [fp, tp]})
    st.dataframe(cm, hide_index=True, width="content")
    st.caption(f"At this threshold the agent catches {tp} of {tp + fn} real failures "
               f"and raises {fp} false alarms out of {tn + fp:,} healthy machines.")

# ---------- tab 4: log ----------
with tab_log:
    if st.session_state.incidents:
        log = pd.DataFrame(st.session_state.incidents[::-1])
        st.dataframe(log, hide_index=True, width="stretch", column_config={
            "Risk": st.column_config.ProgressColumn("Risk", format="%.2f",
                                                    min_value=0, max_value=1)})
    else:
        st.info("No incidents raised yet. Open **Machine diagnosis** and create one.")
