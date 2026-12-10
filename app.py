"""EduRisk — Streamlit dashboard. Only UI logic lives here; all ML lives
in the edurisk package."""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import DATA_PATH, FEATURE_COLS, BINARY_COLS
from edurisk.risk.engine import RiskEngine
from edurisk.domain.risk_report import RiskReport
from utils.entities import render_predict_form

st.set_page_config(page_title="EduRisk", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Training models (first run only)…")
def get_engine() -> RiskEngine:
    return RiskEngine().train(DATA_PATH)


engine = get_engine()
split = engine.split
comparison = engine.comparison

st.title("🎓 EduRisk — Student Dropout Risk Dashboard")
st.caption(
    "Predictive decision-support for academic staff. "
    f"Model in use: **{comparison.best_name}** (selected by F1)."
)

tab_overview, tab_compare, tab_predict, tab_cohort = st.tabs(
    ["📊 Overview", "🧪 Model comparison", "🔮 Predict", "👥 Cohort"]
)

# ---------------------------------------------------------------- Overview
with tab_overview:
    col1, col2, col3 = st.columns(3)
    col1.metric("Students (cleaned)", f"{len(split.raw_frame):,}")
    col2.metric("Features (engineered)", split.X_train.shape[1])
    col3.metric("Dropout rate", f"{split.y_train.mean():.1%}")

    target_counts = split.raw_frame["dropout"].map({0: "Graduate/Enrolled", 1: "Dropout"}).value_counts()
    fig = px.bar(
        x=target_counts.index, y=target_counts.values,
        labels={"x": "Outcome", "y": "Count"},
        title="Target distribution",
    )
    st.plotly_chart(fig, width='stretch')

    cohort_counts = split.raw_frame["Daytime/evening attendance"].map(
        {1: "Daytime", 0: "Evening"}
    ).value_counts()
    fig2 = px.pie(
        values=cohort_counts.values, names=cohort_counts.index,
        title="Attendance mode",
    )
    st.plotly_chart(fig2, width='stretch')

# ---------------------------------------------------------------- Compare
with tab_compare:
    st.subheader("Metrics on held-out test set")
    df = comparison.summary_frame().set_index("model")
    st.dataframe(df.style.format("{:.3f}"), width='stretch')

    st.subheader("Confusion matrices")
    cm_cols = st.columns(len(comparison.results))
    for col, res in zip(cm_cols, comparison.results):
        with col:
            cm = res["confusion"]
            fig = px.imshow(
                cm, text_auto=True, color_continuous_scale="Blues",
                labels={"x": "Predicted", "y": "Actual"},
                x=["Not at risk", "At risk"], y=["Not at risk", "At risk"],
                title=res["model"],
            )
            st.plotly_chart(fig, width='stretch')

    st.info(
        f"**Selected model:** {comparison.best_name} "
        f"(F1 = {engine.best_metrics['f1']:.3f}, "
        f"recall on Dropout = {engine.best_metrics['recall']:.3f})."
    )

# ---------------------------------------------------------------- Predict
with tab_predict:
    st.subheader("Score a student")
    defaults = engine.preprocessor.get_defaults()
    form_data = render_predict_form(defaults)
    
    # 2. Handle result
    if form_data is not None:
        try:
            report: RiskReport = engine.predict_one(
                form_data["record"], 
                threshold=form_data["threshold"]
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Risk probability", f"{report.probability:.1%}")
            c2.metric("Risk level", report.risk_level)
            c3.metric("Prediction", report.predicted_text)

            st.subheader("Top drivers")
            drivers_df = pd.DataFrame(report.top_drivers, columns=["feature", "contribution"])
            fig = px.bar(
                drivers_df, x="contribution", y="feature", orientation="h",
                title="Signed contribution to dropout risk",
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.caption(f"Cohort: {report.cohort} • Model: {report.model_name}")
            
        except Exception as e:
            st.error(f"Error scoring student: {e}")
# ---------------------------------------------------------------- Cohort
with tab_cohort:
    probs = engine.test_probabilities()
    cohorts = engine.test_cohorts()
    df = pd.DataFrame({"probability": probs, "cohort": ["Daytime" if c == 1 else "Evening" for c in cohorts]})

    st.subheader("Predicted risk distribution (test set)")
    fig = px.histogram(df, x="probability", color="cohort", nbins=30, barmode="overlay")
    st.plotly_chart(fig, width='stretch')

    st.subheader("Average risk by cohort")
    avg = df.groupby("cohort")["probability"].mean().reset_index()
    st.dataframe(avg.style.format({"probability": "{:.3f}"}), width='stretch')
