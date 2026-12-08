from pathlib import Path

from recruitment.synthetic import make_candidates


def main():
    out = Path(__file__).parent / "data" / "sample_candidates.csv"
    out.parent.mkdir(exist_ok=True)
    make_candidates(120, seed=21).to_csv(out, index=False)
    print("Wrote", out)


if __name__ == "__main__":
    main()
