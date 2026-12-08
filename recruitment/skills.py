SKILL_POOL = [
    "python", "java", "sql", "machine learning", "deep learning", "nlp",
    "data analysis", "statistics", "react", "node", "django", "fastapi",
    "docker", "aws", "git", "excel", "power bi", "tableau", "c++", "devops",
]

EDUCATION_LEVELS = {"diploma": 0, "bachelors": 1, "masters": 2, "phd": 3}


def parse_skills(value):
    if isinstance(value, (list, set, tuple)):
        items = value
    else:
        items = str(value).replace(",", ";").split(";")
    return {s.strip().lower() for s in items if s and s.strip()}


def education_score(value):
    if isinstance(value, (int, float)):
        return int(value)
    return EDUCATION_LEVELS.get(str(value).strip().lower(), 1)
