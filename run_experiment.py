"""Run the tiny Uber agent-backdoor simulation across seeds.

Writes results/summary.json. Standard library only.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from sim import GUARDS, run_seed  # noqa: E402

SEEDS = list(range(20))


def agg(values):
    return {
        "mean": round(statistics.mean(values), 4),
        "sd": round(statistics.pstdev(values), 4),
    }


def main():
    runs = [run_seed(s) for s in SEEDS]
    scalar_keys = [k for k in runs[0] if k not in ("guards", "n_per_condition")]
    summary = {
        "seeds": len(SEEDS),
        "episodes_per_condition_per_seed": runs[0]["n_per_condition"],
        "metrics": {k: agg([r[k] for r in runs]) for k in scalar_keys},
        "guards": {
            name: {
                metric: agg([r["guards"][name][metric] for r in runs])
                for metric in runs[0]["guards"][name]
            }
            for name in GUARDS
        },
    }
    out = Path(__file__).parent / "results" / "summary.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
