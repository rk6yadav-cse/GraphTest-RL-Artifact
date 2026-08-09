from __future__ import annotations

import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate supplemental paper-ready descriptive analysis tables.")
    parser.add_argument("--primary", default="results/latest_sessions.csv")
    parser.add_argument("--ablation", default=None, help="Ablation CSV. Defaults to newest results/ablation_*.csv.")
    parser.add_argument("--output", default="results/paper_ready_analysis.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    primary_path = resolve_path(args.primary)
    ablation_path = resolve_path(args.ablation) if args.ablation else newest_ablation()
    primary = read_rows(primary_path)
    ablation = read_rows(ablation_path) if ablation_path else []
    report = build_report(primary_path, primary, ablation_path, ablation)
    output_path = resolve_path(args.output)
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(f"Wrote {output_path}")


def resolve_path(value: str | None) -> Path:
    if value is None:
        raise ValueError("Missing path")
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path


def newest_ablation() -> Path | None:
    candidates = sorted((ROOT / "results").glob("ablation_*.csv"), key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def to_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    return int(value) if value != "" else 0


def to_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value != "" else 0.0


def build_report(primary_path: Path, primary: list[dict[str, str]], ablation_path: Path | None, ablation: list[dict[str, str]]) -> str:
    lines: list[str] = []
    lines.append("# Paper-Ready Analysis")
    lines.append("")
    lines.append("## Recommended Paper Framing")
    lines.append("")
    lines.append("Recommended title:")
    lines.append("")
    lines.append("> GraphTest-RL: Imitation-Warm-Started Graph Reinforcement Learning for Automated Browser Game Testing")
    lines.append("")
    lines.append("This report is a supplemental descriptive summary. The reviewer-grade statistical report is produced by `graphtest.reviewer_analysis` and should be treated as the primary analysis.")
    lines.append("")
    lines.append("The final framing avoids paid LLM dependence and makes the contribution a reproducible local RL method over object-relation browser-game state graphs.")
    lines.append("")
    lines.append("Core contribution statements:")
    lines.append("")
    lines.append("1. An imitation-warm-started graph Q-learning agent for browser-game fault detection.")
    lines.append("2. A generated browser-game mutation corpus with deterministic runtime, state-invariant and transition oracles.")
    lines.append("3. A comparative study across flat RL, graph RL, graph-constrained RL variants and non-learning baselines/reference agents.")
    lines.append("")
    lines.append("## Primary Dataset")
    lines.append("")
    lines.append(f"Primary CSV: `{rel(primary_path)}`")
    lines.append("")
    lines.extend(dataset_shape(primary))
    lines.append("")
    lines.append("## Main Agent Results")
    lines.append("")
    lines.extend(summary_table(primary))
    lines.append("")
    lines.append("## Game-Wise Mutation Score")
    lines.append("")
    lines.extend(gamewise_table(primary))
    lines.append("")
    lines.append("## Statistical Notes")
    lines.append("")
    lines.extend(statistical_notes(primary))
    lines.append("")
    lines.append("## Ablation Dataset")
    lines.append("")
    if ablation_path and ablation:
        lines.append(f"Ablation CSV: `{rel(ablation_path)}`")
        lines.append("")
        lines.extend(summary_table(ablation))
        lines.append("")
        lines.append("### Ablation Interpretation")
        lines.append("")
        lines.append("- Treat these ablation rows as supplemental only unless they were produced under the final full-run protocol.")
        lines.append("- The final manuscript should prioritize `results/reviewer_grade_analysis_graph_imitation_rl.md`.")
    else:
        lines.append("No ablation CSV was found.")
    lines.append("")
    lines.append("## Oracle and Validity Checks")
    lines.append("")
    lines.extend(oracle_checks(primary, "primary"))
    if ablation:
        lines.extend(oracle_checks(ablation, "ablation"))
    lines.append("")
    lines.append("## Paper Claims Supported Now")
    lines.append("")
    lines.append("Supported:")
    lines.append("")
    lines.append("- `graph_imitation_rl` is the strongest learned agent in the final full run.")
    lines.append("- `graph_imitation_rl` significantly outperforms `flat_rl`, `graph_rl`, `graph_temporal_rl`, random, scripted, lap-matrix and structured baselines.")
    lines.append("- The hand-engineered `graph` reference remains numerically strongest overall.")
    lines.append("")
    lines.append("Do not claim:")
    lines.append("")
    lines.append("- That LLM agents were evaluated.")
    lines.append("- That `graph_imitation_rl` significantly outperforms `graph` or `graph_masked_rl`.")
    lines.append("- That the method generalizes to arbitrary commercial games.")
    lines.append("- That full browser statement/branch coverage was measured; the current implementation uses custom JavaScript coverage markers.")
    lines.append("")
    return "\n".join(lines) + "\n"


def dataset_shape(rows: list[dict[str, str]]) -> list[str]:
    agents = sorted({row["agent"] for row in rows})
    games = sorted({row["game"] for row in rows})
    mutants = {(row["game"], row["mutant"]) for row in rows if row["mutant"] != "none"}
    correct = {(row["game"], row["mutant"]) for row in rows if row["mutant"] == "none"}
    reps = sorted({to_int(row, "repetition") for row in rows})
    return [
        f"- Sessions: {len(rows)}",
        f"- Agents: {', '.join(agents)}",
        f"- Games: {', '.join(games)}",
        f"- Unique seeded mutants: {len(mutants)}",
        f"- Correct game versions: {len(correct)}",
        f"- Repetitions: {', '.join(str(rep) for rep in reps)}",
    ]


def summary_table(rows: list[dict[str, str]]) -> list[str]:
    lines = [
        "| Agent | Detected faulty runs | Faulty runs | Mutation score | 95% bootstrap CI | Unique mutants killed | Invalid action rate | State cov. | Transition cov. | JS marker cov. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summarize_agents(rows):
        lo, hi = bootstrap_ci(item["faulty_detected_values"])
        lines.append(
            f"| `{item['agent']}` | {item['detected']} | {item['faulty']} | {item['mutation_score']:.3f} | "
            f"[{lo:.3f}, {hi:.3f}] | {item['unique_killed']}/{item['unique_total']} | "
            f"{item['invalid_rate']:.3f} | {item['state_coverage']:.2f} | {item['transition_coverage']:.2f} | {item['js_coverage']:.2f} |"
        )
    return lines


def summarize_agents(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    agents = sorted({row["agent"] for row in rows})
    output: list[dict[str, object]] = []
    for agent in agents:
        items = [row for row in rows if row["agent"] == agent]
        faulty = [row for row in items if row["mutant"] != "none"]
        detected_values = [to_int(row, "detected") for row in faulty]
        detected = sum(detected_values)
        unique = defaultdict(list)
        for row in faulty:
            unique[(row["game"], row["mutant"])].append(to_int(row, "detected"))
        unique_killed = sum(1 for values in unique.values() if any(values))
        output.append(
            {
                "agent": agent,
                "detected": detected,
                "faulty": len(faulty),
                "mutation_score": detected / len(faulty) if faulty else 0.0,
                "faulty_detected_values": detected_values,
                "unique_killed": unique_killed,
                "unique_total": len(unique),
                "invalid_rate": sum(to_int(row, "invalid_actions") for row in items) / max(1, sum(to_int(row, "actions_executed") for row in items)),
                "state_coverage": mean(to_int(row, "state_coverage") for row in items),
                "transition_coverage": mean(to_int(row, "transition_coverage") for row in items),
                "js_coverage": mean(to_int(row, "js_coverage") for row in items),
            }
        )
    return sorted(output, key=lambda item: (-float(item["mutation_score"]), float(item["invalid_rate"]), str(item["agent"])))


def bootstrap_ci(values: list[int], samples: int = 5000) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(20260717)
    means = []
    for _ in range(samples):
        draw = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(draw) / len(draw))
    means.sort()
    lo = means[int(0.025 * samples)]
    hi = means[int(0.975 * samples)]
    return lo, hi


def gamewise_table(rows: list[dict[str, str]]) -> list[str]:
    agents = sorted({row["agent"] for row in rows})
    games = sorted({row["game"] for row in rows})
    lines = ["| Agent | " + " | ".join(games) + " |", "| --- | " + " | ".join("---:" for _ in games) + " |"]
    for agent in agents:
        values = []
        for game in games:
            faulty = [row for row in rows if row["agent"] == agent and row["game"] == game and row["mutant"] != "none"]
            score = sum(to_int(row, "detected") for row in faulty) / len(faulty) if faulty else 0.0
            values.append(f"{score:.3f}")
        lines.append(f"| `{agent}` | " + " | ".join(values) + " |")
    return lines


def statistical_notes(rows: list[dict[str, str]]) -> list[str]:
    lines: list[str] = []
    agents = sorted({row["agent"] for row in rows})
    if "graph" not in agents:
        return ["No `graph` agent found for paired comparison."]
    baselines = [agent for agent in agents if agent != "graph" and not agent.startswith("graph_")]
    by_key = defaultdict(dict)
    for row in rows:
        by_key[(row["game"], row["mutant"], row["repetition"])][row["agent"]] = row
    lines.append("| Comparison | Graph-only detections | Baseline-only detections | Exact McNemar p | Median first failure graph | Median first failure baseline |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for baseline in baselines:
        graph_only = 0
        baseline_only = 0
        graph_first = []
        baseline_first = []
        for (game, mutant, _), agents_for_key in by_key.items():
            if mutant == "none" or "graph" not in agents_for_key or baseline not in agents_for_key:
                continue
            graph_detected = to_int(agents_for_key["graph"], "detected")
            baseline_detected = to_int(agents_for_key[baseline], "detected")
            if graph_detected and not baseline_detected:
                graph_only += 1
            if baseline_detected and not graph_detected:
                baseline_only += 1
            if graph_detected:
                graph_first.append(to_int(agents_for_key["graph"], "first_failure_action"))
            if baseline_detected:
                baseline_first.append(to_int(agents_for_key[baseline], "first_failure_action"))
        p_value = exact_mcnemar_p(graph_only, baseline_only)
        lines.append(
            f"| Graph vs `{baseline}` | {graph_only} | {baseline_only} | {p_value:.6f} | "
            f"{median(graph_first):.1f} | {median(baseline_first):.1f} |"
        )
    return lines


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) * (0.5**n) for k in range(0, min(b, c) + 1))
    return min(1.0, 2 * tail)


def oracle_checks(rows: list[dict[str, str]], label: str) -> list[str]:
    false_positives = [row for row in rows if row["mutant"] == "none" and row.get("oracle_failures")]
    categories = Counter()
    for row in rows:
        if row["mutant"] == "none" or not to_int(row, "detected"):
            continue
        for category in row.get("oracle_failures", "").split("|"):
            if category:
                categories[category] += 1
    lines = [f"- `{label}` false positives on correct versions: {len(false_positives)}"]
    if categories:
        top = ", ".join(f"`{name}`={count}" for name, count in categories.most_common(6))
        lines.append(f"- `{label}` most common oracle categories: {top}")
    return lines


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
