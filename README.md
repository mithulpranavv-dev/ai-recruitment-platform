**AI-Driven Recruitment and Candidate Recommendation Platform**

Built around the CodeBind internship project (June 2026).

The platform scores candidates against a job with logistic classification and recommends the best matches for the role.

Note: this repository is a clean rebuild made after the original files were lost. The candidates and the training labels are generated sample data, so the scores demonstrate the method and are not real hiring decisions.

**Stack**

- Python
- scikit-learn (logistic regression)
- pandas and numpy
- Streamlit

**How it works**

1. For every candidate and job pair, features are computed: skill match, missing skills, experience gap, education gap, projects, certifications and assessment score.
2. A logistic regression model, trained on sample hiring outcomes, gives each pair a probability of being a good hire.
3. Candidates are ranked by that probability and shown with their matched and missing skills.

**Setup**

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

**Command line**

```
python make_sample_data.py
python recommend_cli.py --skills "python;sql;machine learning" --min-experience 2
```

**Using your own candidates**

Upload a CSV with these columns: `candidate_id, name, skills, experience_years, education, projects, certifications, assessment_score`. Skills are separated by semicolons and education is one of diploma, bachelors, masters or phd.
