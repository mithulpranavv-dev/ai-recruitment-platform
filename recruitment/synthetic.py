import numpy as np
import pandas as pd

from .skills import EDUCATION_LEVELS, SKILL_POOL


def make_candidates(n, seed=0):
    rng = np.random.default_rng(seed)
    levels = list(EDUCATION_LEVELS)
    rows = []
    for i in range(n):
        k = int(rng.integers(3, 10))
        skills = rng.choice(SKILL_POOL, size=k, replace=False)
        rows.append({
            "candidate_id": f"C{i + 1:04d}",
            "name": f"Candidate {i + 1}",
            "skills": ";".join(skills),
            "experience_years": round(float(rng.gamma(2.0, 2.0)), 1),
            "education": rng.choice(levels, p=[0.1, 0.55, 0.28, 0.07]),
            "projects": int(rng.integers(0, 9)),
            "certifications": int(rng.integers(0, 6)),
            "assessment_score": int(np.clip(rng.normal(65, 16), 5, 100)),
        })
    return pd.DataFrame(rows)


def make_jobs(n, seed=1):
    rng = np.random.default_rng(seed)
    levels = list(EDUCATION_LEVELS)
    rows = []
    for i in range(n):
        k = int(rng.integers(3, 7))
        rows.append({
            "job_id": f"J{i + 1:03d}",
            "required_skills": ";".join(rng.choice(SKILL_POOL, size=k, replace=False)),
            "min_experience": float(rng.integers(0, 6)),
            "min_education": rng.choice(levels, p=[0.1, 0.65, 0.22, 0.03]),
        })
    return pd.DataFrame(rows)
