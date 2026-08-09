from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge an existing reviewer-scale baseline CSV with a primary-agent-only imitation CSV."
    )
    parser.add_argument("--baseline-csv", type=Path, required=True, help="Full prior CSV without the new imitation agent.")
    parser.add_argument("--imitation-csv", type=Path, required=True, help="CSV containing graph_imitation_rl evaluation rows.")
    parser.add_argument("--output-dir", type=Path, default=Path("results_imitation_merged"))
    parser.add_argument("--output-name", default="latest_sessions.csv")
    parser.add_argument("--primary-agent", default="graph_imitation_rl")
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Write the merged file even if game/mutant/repetition coverage differs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_rows = read_rows(args.baseline_csv)
    imitation_rows_all = read_rows(args.imitation_csv)
    imitation_rows = [row for row in imitation_rows_all if row.get("agent") == args.primary_agent]

    errors, warnings = validate_rows(baseline_rows, imitation_rows, args.primary_agent)
    if errors and not args.allow_mismatch:
        for problem in errors:
            print(f"ERROR: {problem}")
        raise SystemExit(1)
    for problem in errors:
        print(f"WARNING: {problem}")
    for problem in warnings:
        print(f"WARNING: {problem}")

    fieldnames = list(dict.fromkeys(list(baseline_rows[0].keys()) + list(imitation_rows[0].keys())))
    merged_rows = [row for row in baseline_rows if row.get("agent") != args.primary_agent] + imitation_rows
    merged_rows.sort(key=sort_key)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / args.output_name
    json_path = csv_path.with_suffix(".json")
    write_csv(csv_path, fieldnames, merged_rows)
    write_json(json_path, merged_rows)
    print(json.dumps(summary(merged_rows, args.primary_agent, csv_path, json_path), indent=2))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def validate_rows(
    baseline_rows: list[dict[str, str]],
    imitation_rows: list[dict[str, str]],
    primary_agent: str,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not baseline_rows:
        errors.append("baseline CSV is empty")
    if not imitation_rows:
        errors.append(f"imitation CSV has no rows for `{primary_agent}`")
    if not baseline_rows or not imitation_rows:
        return errors, warnings

    baseline_agents = {row.get("agent", "") for row in baseline_rows}
    if primary_agent in baseline_agents:
        warnings.append(f"baseline CSV already contains `{primary_agent}`; those rows will be replaced")

    baseline_slots = slots_without_agent(baseline_rows)
    imitation_slots = slots_without_agent(imitation_rows)
    missing = sorted(baseline_slots - imitation_slots)[:10]
    extra = sorted(imitation_slots - baseline_slots)[:10]
    if missing:
        errors.append(f"imitation CSV is missing {len(baseline_slots - imitation_slots)} baseline slots; sample={missing}")
    if extra:
        errors.append(f"imitation CSV has {len(imitation_slots - baseline_slots)} extra slots; sample={extra}")

    baseline_reps = sorted({row.get("repetition", "") for row in baseline_rows})
    imitation_reps = sorted({row.get("repetition", "") for row in imitation_rows})
    if baseline_reps != imitation_reps:
        errors.append(f"repetition sets differ: baseline={baseline_reps}, imitation={imitation_reps}")

    baseline_versions = versions_by_game(baseline_rows)
    imitation_versions = versions_by_game(imitation_rows)
    if baseline_versions != imitation_versions:
        errors.append("game/mutant version sets differ between baseline and imitation CSVs")
    return errors, warnings


def slots_without_agent(rows: list[dict[str, str]]) -> set[tuple[str, str, str]]:
    return {(row.get("game", ""), row.get("mutant", ""), row.get("repetition", "")) for row in rows}


def versions_by_game(rows: list[dict[str, str]]) -> dict[str, set[str]]:
    output: dict[str, set[str]] = {}
    for row in rows:
        output.setdefault(row.get("game", ""), set()).add(row.get("mutant", ""))
    return output


def sort_key(row: dict[str, str]) -> tuple[str, str, str, int, str]:
    repetition = row.get("repetition", "")
    rep_number = int(repetition) if repetition.isdigit() else -1
    return (row.get("game", ""), row.get("mutant", ""), row.get("agent", ""), rep_number, row.get("session_id", ""))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


def summary(rows: list[dict[str, str]], primary_agent: str, csv_path: Path, json_path: Path) -> dict[str, object]:
    agents = Counter(row.get("agent", "") for row in rows)
    games = Counter(row.get("game", "") for row in rows)
    mutants = {(row.get("game", ""), row.get("mutant", "")) for row in rows if row.get("mutant") != "none"}
    false_positives = sum(
        1
        for row in rows
        if row.get("mutant") == "none" and (row.get("detected") == "1" or bool(row.get("oracle_failures")))
    )
    return {
        "status": "ok",
        "csv": str(csv_path),
        "json": str(json_path),
        "rows": len(rows),
        "agents": dict(sorted(agents.items())),
        "games": dict(sorted(games.items())),
        "faulty_game_mutant_pairs": len(mutants),
        "repetitions": sorted({row.get("repetition", "") for row in rows}),
        "primary_agent_rows": agents.get(primary_agent, 0),
        "false_positive_rows": false_positives,
    }


if __name__ == "__main__":
    main()
