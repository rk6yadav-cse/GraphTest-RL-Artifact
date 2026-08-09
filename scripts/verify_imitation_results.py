from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


EXPECTED_AGENT_NAMES = {
    "random",
    "scripted",
    "structured",
    "lap_matrix",
    "graph",
    "flat_rl",
    "graph_rl",
    "graph_masked_rl",
    "graph_temporal_rl",
    "graph_imitation_rl",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the final GraphTest-RL imitation-enhanced result directory.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=Path("mutants/manifest.csv"))
    parser.add_argument("--expected-agents", type=int, default=10)
    parser.add_argument("--expected-mutants", type=int, default=300)
    parser.add_argument("--expected-repetitions", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir
    sessions_path = results_dir / "latest_sessions.csv"
    qtable_path = results_dir / "rl_qtables.json"
    analysis_path = results_dir / "reviewer_grade_analysis_graph_imitation_rl.md"

    problems: list[str] = []
    if not sessions_path.exists():
        problems.append(f"Missing {sessions_path}")
    if not args.manifest.exists():
        problems.append(f"Missing {args.manifest}")
    if not qtable_path.exists():
        problems.append(f"Missing {qtable_path}")
    if not analysis_path.exists():
        problems.append(f"Missing {analysis_path}")

    session_rows = []
    manifest_rows = []
    qtable_agents: list[str] = []

    if sessions_path.exists():
        with sessions_path.open(newline="", encoding="utf-8") as handle:
            session_rows = list(csv.DictReader(handle))
    if args.manifest.exists():
        with args.manifest.open(newline="", encoding="utf-8") as handle:
            manifest_rows = list(csv.DictReader(handle))
    if qtable_path.exists():
        with qtable_path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        qtable_agents = sorted(agent for agent, value in payload.items() if isinstance(value, dict) and not agent.startswith("_"))

    agents = Counter(row["agent"] for row in session_rows)
    games = Counter(row["game"] for row in session_rows)
    manifest_games = Counter(row["game"] for row in manifest_rows)
    equivalent_status = Counter(row.get("equivalent_status", "") for row in manifest_rows)
    faulty_pairs = {(row["game"], row["mutant"]) for row in session_rows if row.get("mutant") != "none"}
    repetitions = sorted({int(row["repetition"]) for row in session_rows if row.get("repetition", "").isdigit()})
    false_positives = sum(
        1
        for row in session_rows
        if row.get("mutant") == "none" and row.get("detected") == "1"
    )

    expected_rows = 3 * (args.expected_mutants // 3 + 1) * args.expected_agents * args.expected_repetitions
    if len(session_rows) != expected_rows:
        problems.append(f"Expected {expected_rows} session rows, found {len(session_rows)}")
    if len(agents) != args.expected_agents:
        problems.append(f"Expected {args.expected_agents} agents, found {len(agents)}")
    if set(agents) != EXPECTED_AGENT_NAMES:
        problems.append(f"Unexpected agent set: {sorted(agents)}")
    if len(manifest_rows) != args.expected_mutants:
        problems.append(f"Expected {args.expected_mutants} manifest rows, found {len(manifest_rows)}")
    if len(faulty_pairs) != args.expected_mutants:
        problems.append(f"Expected {args.expected_mutants} faulty game-mutant pairs, found {len(faulty_pairs)}")
    if repetitions != list(range(args.expected_repetitions)):
        problems.append(f"Unexpected repetitions: {repetitions}")
    if false_positives:
        problems.append(f"Found {false_positives} false-positive rows on original games")
    if "graph_imitation_rl" not in qtable_agents:
        problems.append("Q-table is missing graph_imitation_rl")

    report = {
        "status": "ok" if not problems else "problem",
        "problems": problems,
        "session_rows": len(session_rows),
        "expected_session_rows": expected_rows,
        "agents": dict(sorted(agents.items())),
        "games": dict(sorted(games.items())),
        "manifest_rows": len(manifest_rows),
        "manifest_by_game": dict(sorted(manifest_games.items())),
        "equivalent_status": dict(sorted(equivalent_status.items())),
        "faulty_pairs": len(faulty_pairs),
        "repetitions": repetitions,
        "false_positive_rows": false_positives,
        "qtable_agents": qtable_agents,
        "analysis_exists": analysis_path.exists(),
    }
    print(json.dumps(report, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
