from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize GraphTest-RL experiment results.")
    parser.add_argument("csv_path", nargs="?", default="results/latest_sessions.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(Path(args.csv_path))
    if not rows:
        print("No rows found.")
        return
    print("GraphTest-RL Result Summary")
    print("=" * 27)
    print(f"Sessions: {len(rows)}")
    summarize_by_agent(rows)
    summarize_mutation_score(rows)
    summarize_by_game(rows)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize_by_agent(rows: list[dict[str, str]]) -> None:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["agent"]].append(row)
    print("\nAgent means")
    print("agent, mutation_score, state_cov, transition_cov, invalid_rate, js_cov")
    for agent, items in sorted(grouped.items()):
        faulty = [row for row in items if row["mutant"] != "none"]
        detected = sum(int(row["detected"]) for row in faulty)
        mutation_score = detected / len(faulty) if faulty else 0.0
        invalid_rate = (
            sum(int(row["invalid_actions"]) for row in items)
            / max(1, sum(int(row["actions_executed"]) for row in items))
        )
        print(
            f"{agent}, "
            f"{mutation_score:.3f}, "
            f"{mean_int(items, 'state_coverage'):.2f}, "
            f"{mean_int(items, 'transition_coverage'):.2f}, "
            f"{invalid_rate:.3f}, "
            f"{mean_int(items, 'js_coverage'):.2f}"
        )


def summarize_mutation_score(rows: list[dict[str, str]]) -> None:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["mutant"] == "none":
            continue
        grouped[(row["agent"], row["game"])].append(row)
    print("\nMutation score by agent/game")
    print("agent, game, mutation_score")
    for (agent, game), items in sorted(grouped.items()):
        score = sum(int(row["detected"]) for row in items) / len(items)
        print(f"{agent}, {game}, {score:.3f}")


def summarize_by_game(rows: list[dict[str, str]]) -> None:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["game"]].append(row)
    print("\nGame coverage means")
    print("game, state_cov, transition_cov, js_cov")
    for game, items in sorted(grouped.items()):
        print(
            f"{game}, "
            f"{mean_int(items, 'state_coverage'):.2f}, "
            f"{mean_int(items, 'transition_coverage'):.2f}, "
            f"{mean_int(items, 'js_coverage'):.2f}"
        )


def mean_int(rows: list[dict[str, str]], key: str) -> float:
    return mean(int(row[key]) for row in rows)


if __name__ == "__main__":
    main()
