"""Streamlit presentation of the original educational student dataset."""
import altair as alt
import pandas as pd
import streamlit as st
from model import train_models, scenario, THRESHOLD

st.set_page_config(page_title="Student Performance Studio", page_icon="📊", layout="wide")
st.markdown("""<style>
[data-testid="stAppViewContainer"] {background: #081426;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMainBlockContainer"] {max-width: 1300px; padding-top: 2.25rem;}
.stMetric {border: 1px solid #294365; border-radius: 1rem; padding: .8rem 1rem;
          background: linear-gradient(130deg, #12253e, #11203a);}
div[data-testid="stMetricLabel"] {color: #afc6e7;}
div[data-testid="stMetricValue"] {color: #f0fbff;}
h1 {letter-spacing: -.05em;}
.banner {border:1px solid #31577f; border-radius: 1.1rem; padding: 1.15rem 1.4rem;
background: radial-gradient(ellipse at 90% 5%, #18496d, #10243c 62%); margin-bottom: 1.3rem;}
.kicker {color:#68e5dc;font-size:.81rem;font-weight:800;letter-spacing:.15em;text-transform:uppercase;}
.banner h1 {font-size:2.5rem;margin:.4rem 0 .25rem;}
.banner p {font-size:1.04rem;color:#c1d7f6;margin:0;line-height:1.6;}
.note {border-left:3px solid #58dfd1;padding:.65rem 1rem;color:#afc8e6;font-size:.88rem;background:#11233d;
border-radius:0 .5rem .5rem 0;margin:1rem 0;}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Preparing a fixed train/test split…")
def load():
    return train_models()

try:
    models = load()
except (FileNotFoundError, ValueError) as err:
    st.error(f"Could not prepare the study dataset: {err}")
    st.stop()

s = models.summary
st.markdown("""<div class="banner"><div class="kicker">Analytics · Educational project</div>
<h1>Student Performance Studio</h1><p>Explore a hypothetical study routine, compare simple models, and inspect a hold-out evaluation on fictional data.</p>
</div>""", unsafe_allow_html=True)
m1,m2,m3,m4 = st.columns(4)
m1.metric("Valid unique rows", f"{s['rows']:,}")
m2.metric("Unseen test rows", f"{s['test_rows']:,}")
m3.metric("Score model MAE", f"{s['mae']:.2f} points")
m4.metric("KNN balanced accuracy", f"{s['balanced_accuracy']:.1%}")
st.caption("Aggregate held-out test results on the independently generated synthetic fixture; not real-world performance.")

studio, evaluation, info = st.tabs(["Scenario studio", "Model evaluation", "Methods & limitations"])
with studio:
    left,right = st.columns([1.1,1], gap="large")
    with left:
        st.subheader("01 · Hypothetical study routine")
        st.caption("Use fictional scenarios only. Inputs stay inside the current local session.")
        a,b = st.columns(2)
        with a:
            hours = st.slider("Study hours / week", 1, 44, 20)
            attendance = st.slider("Attendance (%)", 60, 100, 80)
            previous = st.slider("Previous score", 50, 100, 75)
        with b:
            sleep = st.slider("Sleep hours / night", 4, 10, 7)
            tutoring = st.slider("Tutoring sessions", 0, 8, 1)
            activity = st.slider("Physical activity", 0, 6, 3)
        extra = st.radio("Extracurricular activity", ["Yes","No"], horizontal=True)
        st.markdown('<div class="note">Sensitive and family-background features are deliberately excluded. This does not establish fairness.</div>', unsafe_allow_html=True)
    original = dict(Hours_Studied=hours, Attendance=attendance, Previous_Scores=previous,
                    Sleep_Hours=sleep, Tutoring_Sessions=tutoring,
                    Physical_Activity=activity, Extracurricular_Activities=extra)
    changed = dict(original)
    changed["Hours_Studied"] = min(44,hours+5)
    changed["Attendance"] = min(100,attendance+5)
    first, second = scenario(models, original), scenario(models, changed)
    with right:
        st.subheader("02 · Model output")
        st.caption("Illustrative linear regression estimate; KNN describes nearby training examples.")
        r1,r2=st.columns(2)
        r1.metric("Score estimate", f"{first['estimated_score']:.1f} / 100")
        r2.metric(f"Neighbors at ≥{THRESHOLD}", f"{first['neighbor_share']:.0%}")
        comp=pd.DataFrame({"Scenario":["Current routine","+5h study / +5pp attendance"],
                           "Estimated score":[first['estimated_score'],second['estimated_score']]})
        chart=alt.Chart(comp).mark_bar(size=31,cornerRadiusEnd=4).encode(
            x=alt.X("Estimated score:Q",scale=alt.Scale(domain=[0,100])),
            y=alt.Y("Scenario:N",sort=None,title=None),
            color=alt.Color("Scenario:N",scale=alt.Scale(range=["#6ea8ff","#58dfd1"]),legend=None),
            tooltip=["Scenario","Estimated score"]).properties(height=125)
        st.altair_chart(chart,width="stretch")
        st.write(f"Alternative uses **{changed['Hours_Studied']}h** study and **{changed['Attendance']}%** attendance (capped to observed range).")
        st.caption("Comparison is a model association, not a causal effect, probability of success, or recommendation for a real student.")
with evaluation:
    st.subheader("03 · Regression on unseen rows")
    st.dataframe(pd.DataFrame({
        "Metric":["Mean absolute error (points)","RMSE (points)","R²"],
        "Linear regression":[f"{s['mae']:.3f}",f"{s['rmse']:.3f}",f"{s['r2']:.3f}"],
        "Mean-only baseline":[f"{s['baseline_mae']:.3f}","Not reported","Not reported"]}),
        hide_index=True,width="stretch")
    results=pd.DataFrame({"Observed score":models.test_actual,"Estimated score":models.test_pred})
    scatter=alt.Chart(results).mark_circle(opacity=.35,size=34,color="#58dfd1").encode(
        x="Observed score:Q", y="Estimated score:Q",tooltip=["Observed score","Estimated score"])
    guide=pd.DataFrame({"x":[55,100],"y":[55,100]})
    line=alt.Chart(guide).mark_line(strokeDash=[4,4],color="#9eb5cf").encode(x="x:Q",y="y:Q")
    st.altair_chart((scatter+line).properties(height=330),width="stretch")
    st.subheader(f"04 · Classification at the illustrative {THRESHOLD}-point threshold")
    st.dataframe(pd.DataFrame({
        "Metric":["Accuracy","Balanced accuracy"],
        "5-neighbor model":[f"{s['accuracy']:.2%}",f"{s['balanced_accuracy']:.2%}"],
        "Majority-only baseline":[f"{s['baseline_accuracy']:.2%}",f"{s['baseline_balanced_accuracy']:.2%}"]}),
        hide_index=True,width="stretch")
    c=pd.DataFrame({"Observed category":["Below 67","Below 67","At/above 67","At/above 67"],
                    "Model category":["Below 67","At/above 67","Below 67","At/above 67"],"Count":models.matrix.flatten()})
    heat=alt.Chart(c).mark_rect().encode(x="Model category:N",y="Observed category:N",
                     color=alt.Color("Count:Q",scale=alt.Scale(scheme="tealblues")),tooltip=list(c.columns))
    labels=alt.Chart(c).mark_text(color="white",fontWeight="bold",size=18).encode(
        x="Model category:N",y="Observed category:N",text="Count:Q")
    st.altair_chart((heat+labels).properties(height=240),width="stretch")
with info:
    st.markdown(f"""
### Transparent methods
- Original [project repository](https://github.com/hamedxx420-rgb/smart), Public edition runs against an independently generated fictional fixture; the original dataset is not shipped because reuse rights have not been verified.
- Source contains **{s['source_rows']:,} rows**; excluded **{s['invalid_target_rows']}** exam score outside [0,100] or invalid, plus **{s['duplicate_rows']}** duplicate modeled rows.
- A fixed seed (42) and first fold of a stratified grouped 5-fold split produced **{s['train_rows']:,} training rows** and **{s['test_rows']:,} test rows**.
- Identical modeled input vectors stay in the same partition. Fixed features; imputation, one-hot encoding and scaling fit only on training.
- Original model families retained: Linear Regression and K-Nearest Neighbors (k=5). No test-set tuning.
- Threshold of 67 matches original project convention; it is explicitly not a school rule.
### Limits
- The public dataset is fully synthetic and does not establish performance on actual learners. Evaluation is an in-fixture split, not independent school or time validation.
- Prediction is an association. It cannot justify admissions, grading, triage, or intervention decisions; sensitive fields are excluded but proxy bias may remain.
- No real student information, no uploads, no persistence. Educational fictional scenarios only.
""")
    st.caption("AI-assisted revision of Ahmed Khater's existing course project; original notebook and dataset are not bundled.")
st.divider()
st.caption("STUDENT PERFORMANCE STUDIO  •  Ahmed Khater  •  Portfolio edition")
