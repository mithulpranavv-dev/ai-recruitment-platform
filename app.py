import pandas as pd
import streamlit as st

from recruitment.model import explain, load_or_train
from recruitment.recommend import rank_candidates, validate_candidates
from recruitment.skills import EDUCATION_LEVELS, SKILL_POOL
from recruitment.synthetic import make_candidates

st.set_page_config(page_title="AI Recruitment Platform", layout="wide")


@st.cache_resource
def get_model():
    return load_or_train()


@st.cache_data
def sample_candidates():
    return make_candidates(120, seed=21)


st.title("AI-Driven Recruitment and Candidate Recommendation")
st.caption("A logistic regression model scores each candidate against the role and ranks the best matches.")

with st.sidebar:
    st.header("Job requirements")
    skills = st.multiselect("Required skills", SKILL_POOL, default=["python", "sql", "machine learning"])
    min_experience = st.slider("Minimum experience (years)", 0.0, 10.0, 2.0, 0.5)
    min_education = st.selectbox("Minimum education", list(EDUCATION_LEVELS), index=1)
    top_n = st.slider("Candidates to show", 3, 30, 10)
    st.header("Candidates")
    upload = st.file_uploader("Upload a CSV", type="csv")

if upload is not None:
    try:
        candidates = validate_candidates(pd.read_csv(upload))
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
else:
    candidates = sample_candidates()
    st.info("Showing the built-in sample candidates. Upload your own CSV from the sidebar.")

if not skills:
    st.warning("Pick at least one required skill.")
    st.stop()

job = {
    "required_skills": ";".join(skills),
    "min_experience": min_experience,
    "min_education": min_education,
}

model = get_model()
ranked = rank_candidates(model, candidates, job, top_n=top_n)

left, right = st.columns([3, 1])
with left:
    st.subheader("Top matches")
    view = ranked[["rank", "candidate_id", "name", "score", "matched_skills", "missing_skills", "experience_years", "education"]]
    st.dataframe(
        view,
        hide_index=True,
        use_container_width=True,
        column_config={"score": st.column_config.ProgressColumn("Fit score", min_value=0.0, max_value=1.0, format="%.2f")},
    )
    st.download_button("Download shortlist", ranked.to_csv(index=False), "shortlist.csv", "text/csv")
with right:
    st.subheader("What the model values")
    st.bar_chart(explain(model))
