"""Build a REAL human-label calibration set from MT-Bench human judgments.

Source: lmsys/mt_bench_human_judgments (CC-BY-4.0) — 3.3K expert human
votes on model answers to 80 MT-Bench questions (Zheng et al. 2023).
Each pair becomes two calibration cases: human winner = pass,
human loser = fail. Note: this is human *preference*, relative quality,
not objective correctness — a loser can still be decent.

Usage: python examples/make_mtbench_calibration.py [pairs]
"""
import json
import random
import sys
import urllib.request
from pathlib import Path

API = ("https://datasets-server.huggingface.co/rows"
       "?dataset=lmsys%2Fmt_bench_human_judgments&config=default"
       "&split=human&offset={offset}&length=100")

def fetch_rows(total: int = 200) -> list[dict]:
    rows = []
    for offset in range(0, total, 100):
        req = urllib.request.Request(API.format(offset=offset),
                                     headers={"User-Agent": "evalforge"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            rows += [r["row"] for r in json.loads(resp.read())["rows"]]
    return rows

def main(pairs: int = 20) -> None:
    rows = [r for r in fetch_rows()
            if r["turn"] == 1 and r["winner"] in ("model_a", "model_b")]
    random.Random(42).shuffle(rows)
    cases = []
    for i, row in enumerate(rows[:pairs], 1):
        question = row["conversation_a"][0]["content"]
        answer_a = row["conversation_a"][1]["content"]
        answer_b = row["conversation_b"][1]["content"]
        winner, loser = ((answer_a, answer_b) if row["winner"] == "model_a"
                         else (answer_b, answer_a))
        for suffix, output, passed in (("pass", winner, True),
                                       ("fail", loser, False)):
            cases.append({
                "id": f"mt-{i:02d}-{suffix}",
                "input": question[:4000],
                "category": "mt-bench-human",
                "source": "mt-bench-human-judgments",
                "checks": [],
                "rubric": {"must_include": [], "must_not_include": []},
                "output": output[:4000],
                "human_pass": passed,
                "human_note": f"Real human expert vote ({row['judge']}), "
                              f"lmsys/mt_bench_human_judgments CC-BY-4.0; "
                              f"preference label, winner={row['winner']}",
            })
    out = {"_note": "REAL human labels: MT-Bench human judgments "
                    "(lmsys/mt_bench_human_judgments, CC-BY-4.0, "
                    "Zheng et al. 2023). Winner=pass, loser=fail "
                    "(relative preference). 20 pairs, seed=42.",
           "cases": cases}
    Path("examples/calibration_mtbench_human.json").write_text(
        json.dumps(out, indent=2))
    print(f"wrote {len(cases)} cases from {pairs} human-judged pairs")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
