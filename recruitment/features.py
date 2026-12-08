import numpy as np
import pandas as pd

from .skills import education_score, parse_skills

FEATURE_NAMES = [
    "skill_match",
    "missing_skills",
    "extra_skills",
    "experience_gap",
    "education_gap",
    "projects",
    "certifications",
    "assessment",
]


def pair_features(candidate, job):
    have = parse_skills(candidate["skills"])
    need = parse_skills(job["required_skills"])
    matched = have & need
    skill_match = len(matched) / len(need) if need else 0.0
    return [
        skill_match,
        len(need - have),
        len(have - need) / max(len(have), 1),
        float(candidate["experience_years"]) - float(job["min_experience"]),
        education_score(candidate["education"]) - education_score(job["min_education"]),
        float(candidate["projects"]),
        float(candidate["certifications"]),
        float(candidate["assessment_score"]) / 100.0,
    ]


def feature_matrix(candidates, job):
    rows = [pair_features(row, job) for _, row in candidates.iterrows()]
    return pd.DataFrame(np.array(rows, dtype=float), columns=FEATURE_NAMES, index=candidates.index)
