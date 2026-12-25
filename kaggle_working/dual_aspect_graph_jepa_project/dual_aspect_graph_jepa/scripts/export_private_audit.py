"""Export a differentially private event-category count summary."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance import DifferentialPrivacyAuditLogger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "private_audit.json")
    parser.add_argument("--epsilon-budget", type=float, default=4.0)
    parser.add_argument("--epsilon", type=float, default=1.0,
                        help="Epsilon spent on this vector release")
    args = parser.parse_args()
    if args.epsilon <= 0 or args.epsilon > args.epsilon_budget:
        parser.error("epsilon must be positive and no greater than epsilon-budget")

    frame = pd.read_csv(args.input_csv, usecols=["event_category"])
    raw_counts = Counter(frame["event_category"].astype(str))
    # Include every canonical category so the released vector schema is stable.
    from src.graph_ingestion.schema import REQUIRED_EVENT_CATEGORIES
    counts = {category: int(raw_counts.get(category, 0))
              for category in REQUIRED_EVENT_CATEGORIES}
    accountant = DifferentialPrivacyAuditLogger(
        epsilon_budget=args.epsilon_budget, sensitivity=1.0,
    )
    release = accountant.privatize_count_vector(counts, epsilon=args.epsilon)
    release["dataset_kind"] = "synthetic behavior event summary"
    release["raw_event_count_disclosed"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote noisy event-category summary to {args.output}")


if __name__ == "__main__":
    main()
