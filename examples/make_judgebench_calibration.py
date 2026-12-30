"""Build a real-label calibration set from JudgeBench (ICLR 2025).

JudgeBench pairs one objectively correct response with one subtly wrong
response (labels from ground-truth verification, not vibes):
https://github.com/ScalerLab/JudgeBench

Usage:
  git clone https://github.com/ScalerLab/JudgeBench
  python examples/make_judgebench_calibration.py \
      JudgeBench/data/'dataset=judgebench,response_model=gpt-4o-2024-05-13.jsonl'
Writes examples/calibration_judgebench.json (20 pairs -> 40 cases).
"""
import json
import random
import sys
from pathlib import Path

def main(path: str, pairs: int = 20) -> None:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    random.Random(42).shuffle(rows)
    cases = []
    for i, row in enumerate(rows[:pairs], 1):
        correct = row["response_A"] if row["label"] == "A>B" else row["response_B"]
        wrong = row["response_B"] if row["label"] == "A>B" else row["response_A"]
        for suffix, output, passed in (("pass", correct, True),
                                       ("fail", wrong, False)):
            cases.append({
                "id": f"jb-{i:02d}-{suffix}",
                "input": row["question"][:4000],
                "category": row["source"],
                "source": "judgebench",
                "checks": [],
                "rubric": {"must_include": [], "must_not_include": []},
                "output": output[:4000],
                "human_pass": passed,
                "human_note": "JudgeBench objective-correctness label "
                              "(ScalerLab/JudgeBench, ICLR 2025)",
            })
    out = {"_note": "Real objective labels from JudgeBench "
                    "(https://github.com/ScalerLab/JudgeBench); "
                    "20 pairs sampled seed=42 from gpt-4o responses",
           "cases": cases}
    Path("examples/calibration_judgebench.json").write_text(
        json.dumps(out, indent=2))
    print(f"wrote {len(cases)} cases")

if __name__ == "__main__":
    main(sys.argv[1])
