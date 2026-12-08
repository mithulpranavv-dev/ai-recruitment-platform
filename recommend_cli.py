import argparse

import pandas as pd

from recruitment.model import load_or_train
from recruitment.recommend import load_candidates, rank_candidates


def main():
    parser = argparse.ArgumentParser(description="Rank candidates for a role")
    parser.add_argument("--candidates", default="data/sample_candidates.csv")
    parser.add_argument("--skills", required=True, help="Required skills separated by semicolons")
    parser.add_argument("--min-experience", type=float, default=1)
    parser.add_argument("--min-education", default="bachelors")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    job = {
        "required_skills": args.skills,
        "min_experience": args.min_experience,
        "min_education": args.min_education,
    }
    candidates = load_candidates(args.candidates)
    model = load_or_train()
    ranked = rank_candidates(model, candidates, job, top_n=args.top)
    columns = ["rank", "candidate_id", "name", "score", "matched_skills", "missing_skills"]
    with pd.option_context("display.max_colwidth", 60, "display.width", 160):
        print(ranked[columns].round({"score": 3}).to_string(index=False))


if __name__ == "__main__":
    main()
