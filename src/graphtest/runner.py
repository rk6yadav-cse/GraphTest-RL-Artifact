from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from .browser import run_session
from .config import AGENTS, GAMES
from .models import SessionResult
from .mutations import mutants_for_game
from .server import StaticServer


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GraphTest-Agent / GraphTest-RL browser testing experiments.")
    parser.add_argument("--quick", action="store_true", help="Run a small smoke test.")
    parser.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    parser.add_argument("--games", nargs="+", default=[game.name for game in GAMES])
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--max-actions", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=None)
    parser.add_argument("--corpus", choices=("legacy", "generated", "all"), default="legacy")
    parser.add_argument("--mutants", nargs="+", default=None, help="Explicit mutant IDs to run for each selected game.")
    parser.add_argument("--mutant-limit", type=int, default=None, help="Limit mutants per game for smoke tests.")
    parser.add_argument("--label", default="sessions", help="Prefix for timestamped result files.")
    parser.add_argument("--no-latest", action="store_true", help="Do not overwrite latest_sessions.* in the selected results directory.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repetitions = args.repetitions if args.repetitions is not None else (1 if args.quick else 3)
    max_actions = args.max_actions if args.max_actions is not None else (18 if args.quick else 40)
    timeout_seconds = args.timeout_seconds if args.timeout_seconds is not None else (45 if args.quick else 90)
    selected_games = [game for game in GAMES if game.name in set(args.games)]
    results_dir = args.results_dir if args.results_dir.is_absolute() else ROOT / args.results_dir
    results_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = results_dir / f"{args.label}_{stamp}.csv"
    json_path = results_dir / f"{args.label}_{stamp}.json"
    latest_csv = results_dir / "latest_sessions.csv"
    latest_json = results_dir / "latest_sessions.json"

    results: list[SessionResult] = []
    with StaticServer(ROOT) as server:
        print(f"Serving games at {server.base_url}")
        game_mutants = {game.name: select_mutants(game.name, args.corpus, args.mutants, args.mutant_limit) for game in selected_games}
        total = sum((len(game_mutants[game.name]) + 1) * len(args.agents) * repetitions for game in selected_games)
        index = 0
        for game in selected_games:
            versions = ("none",) + game_mutants[game.name]
            for mutant in versions:
                for agent_name in args.agents:
                    for repetition in range(repetitions):
                        index += 1
                        seed = 1000 + repetition
                        print(f"[{index}/{total}] {game.name} mutant={mutant} agent={agent_name} rep={repetition}")
                        result = run_session(
                            base_url=server.base_url,
                            game=game.name,
                            mutant=mutant,
                            agent_name=agent_name,
                            repetition=repetition,
                            seed=seed,
                            max_actions=max_actions,
                            timeout_seconds=timeout_seconds,
                        )
                        results.append(result)

    write_outputs(results, csv_path, json_path)
    if not args.no_latest:
        write_outputs(results, latest_csv, latest_json)
    print(f"Wrote {csv_path}")
    if not args.no_latest:
        print(f"Wrote {latest_csv}")


def write_outputs(results: list[SessionResult], csv_path: Path, json_path: Path) -> None:
    rows = [result.to_row() for result in results]
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


def select_mutants(game: str, corpus: str, explicit: list[str] | None, limit: int | None) -> tuple[str, ...]:
    mutants = tuple(explicit) if explicit is not None else mutants_for_game(game, corpus)
    if limit is not None:
        mutants = mutants[:limit]
    return mutants


if __name__ == "__main__":
    main()
