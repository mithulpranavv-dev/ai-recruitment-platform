import pandas as pd

from .features import feature_matrix
from .skills import parse_skills


def rank_candidates(model, candidates, job, top_n=10, min_probability=0.0):
    features = feature_matrix(candidates, job)
    probability = model.predict_proba(features)[:, 1]
    need = parse_skills(job["required_skills"])
    result = candidates.copy()
    result["score"] = probability
    result["matched_skills"] = [
        ", ".join(sorted(parse_skills(s) & need)) for s in candidates["skills"]
    ]
    result["missing_skills"] = [
        ", ".join(sorted(need - parse_skills(s))) for s in candidates["skills"]
    ]
    result = result[result["score"] >= min_probability]
    result = result.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)
    result.insert(0, "rank", result.index + 1)
    return result


def required_columns():
    return ["candidate_id", "name", "skills", "experience_years", "education", "projects", "certifications", "assessment_score"]


def validate_candidates(frame):
    missing = [c for c in required_columns() if c not in frame.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    return frame


def load_candidates(path):
    return validate_candidates(pd.read_csv(path))
