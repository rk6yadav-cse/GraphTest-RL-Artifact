from __future__ import annotations

import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from .mutations import MANIFEST, ROOT, read_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate reviewer-grade analysis report.")
    parser.add_argument("csv_path", nargs="?", default="results/latest_sessions.csv")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=Path("results/reviewer_grade_analysis_graph_imitation_rl.md"))
    parser.add_argument("--primary-agent", default="graph_imitation_rl")
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = resolve(args.csv_path)
    output_path = resolve_path(args.output)
    manifest_path = resolve_path(args.manifest)
    rows = read_rows(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(rows, csv_path, manifest_path, args.primary_agent, args.alpha)
    output_path.write_text(report, encoding="utf-8")
    print(f"Wrote {output_path}")


def resolve(value: str) -> Path:
    return resolve_path(Path(value))


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return ROOT / path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_report(rows: list[dict[str, str]], csv_path: Path, manifest_path: Path, primary_agent: str, alpha: float) -> str:
    lines: list[str] = []
    lines.append("# Reviewer-Grade Analysis")
    lines.append("")
    lines.append(f"Source CSV: `{rel(csv_path)}`")
    lines.append(f"Mutant manifest: `{rel(manifest_path)}`")
    lines.append("")
    lines.extend(dataset_summary(rows))
    lines.append("")
    lines.append("## Mutation Corpus Summary")
    lines.append("")
    lines.extend(manifest_summary(manifest_path))
    lines.append("")
    lines.append("## Agent Metrics")
    lines.append("")
    lines.extend(agent_table(rows))
    lines.append("")
    lines.append("## Game-Wise Session Kill Rate")
    lines.append("")
    lines.extend(gamewise_table(rows))
    lines.append("")
    lines.append("## Statistical Tests")
    lines.append("")
    lines.extend(statistical_tests(rows, primary_agent, alpha))
    lines.append("")
    lines.append("## Power Analysis Approximation")
    lines.append("")
    lines.extend(power_notes(rows, primary_agent, alpha))
    lines.append("")
    lines.append("## Reviewer Notes")
    lines.append("")
    lines.append("- Session kill rate is computed over all faulty sessions.")
    lines.append("- Unique mutation score is computed over game-mutant pairs killed at least once.")
    lines.append("- Equivalent-mutant status is read from the manifest. Values marked `not_assessed` must be manually assessed before final submission.")
    lines.append("- For binary kill outcomes, McNemar/Wilcoxon or mixed-effects logistic models should be preferred in the final paper when paired designs are emphasized.")
    return "\n".join(lines) + "\n"


def dataset_summary(rows: list[dict[str, str]]) -> list[str]:
    agents = sorted({row["agent"] for row in rows})
    games = sorted({row["game"] for row in rows})
    mutants = sorted({(row["game"], row["mutant"]) for row in rows if row["mutant"] != "none"})
    reps = sorted({row["repetition"] for row in rows})
    false_positives = [row for row in rows if row["mutant"] == "none" and row.get("oracle_failures")]
    return [
        "## Dataset Summary",
        "",
        f"- Sessions: {len(rows)}",
        f"- Agents: {', '.join(agents)}",
        f"- Games: {', '.join(games)}",
        f"- Unique faulty game-mutant pairs: {len(mutants)}",
        f"- Repetitions: {', '.join(reps)}",
        f"- False-positive sessions on correct games: {len(false_positives)}",
    ]


def manifest_summary(manifest_path: Path) -> list[str]:
    records = read_manifest(manifest_path)
    if not records:
        return ["No generated mutation manifest found."]
    by_game = Counter(record.game for record in records)
    by_operator = Counter(record.operator for record in records)
    by_equiv = Counter(record.equivalent_status for record in records)
    lines = [
        f"- Manifest records: {len(records)}",
        "- By game: " + ", ".join(f"`{game}`={count}" for game, count in sorted(by_game.items())),
        "- Equivalent status: " + ", ".join(f"`{status}`={count}" for status, count in sorted(by_equiv.items())),
        "",
        "| Operator | Count |",
        "| --- | ---: |",
    ]
    for operator, count in sorted(by_operator.items()):
        lines.append(f"| `{operator}` | {count} |")
    return lines


def agent_table(rows: list[dict[str, str]]) -> list[str]:
    lines = [
        "| Agent | Faulty Sessions | Detected | Session Kill Rate | 95% Bootstrap CI | Unique Mutants Killed | Invalid Action Rate | Median First Failure | State Cov. | Transition Cov. | JS Cov. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summarize_agents(rows):
        lo, hi = bootstrap_ci(item["detected_values"])
        median_first = "" if not item["first_failures"] else f"{median(item['first_failures']):.1f}"
        lines.append(
            f"| `{item['agent']}` | {item['faulty_sessions']} | {item['detected']} | {item['session_kill_rate']:.3f} | "
            f"[{lo:.3f}, {hi:.3f}] | {item['unique_killed']}/{item['unique_total']} | {item['invalid_rate']:.3f} | "
            f"{median_first} | {item['state_cov']:.2f} | {item['transition_cov']:.2f} | {item['js_cov']:.2f} |"
        )
    return lines


def summarize_agents(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    output = []
    for agent in sorted({row["agent"] for row in rows}):
        items = [row for row in rows if row["agent"] == agent]
        faulty = [row for row in items if row["mutant"] != "none"]
        values = [to_int(row, "detected") for row in faulty]
        unique = defaultdict(list)
        for row in faulty:
            unique[(row["game"], row["mutant"])].append(to_int(row, "detected"))
        first_failures = [to_int(row, "first_failure_action") for row in faulty if row.get("first_failure_action")]
        output.append(
            {
                "agent": agent,
                "faulty_sessions": len(faulty),
                "detected": sum(values),
                "detected_values": values,
                "session_kill_rate": sum(values) / len(values) if values else 0.0,
                "unique_killed": sum(1 for observed in unique.values() if any(observed)),
                "unique_total": len(unique),
                "invalid_rate": sum(to_int(row, "invalid_actions") for row in items) / max(1, sum(to_int(row, "actions_executed") for row in items)),
                "first_failures": first_failures,
                "state_cov": mean(to_int(row, "state_coverage") for row in items),
                "transition_cov": mean(to_int(row, "transition_coverage") for row in items),
                "js_cov": mean(to_int(row, "js_coverage") for row in items),
            }
        )
    return sorted(output, key=lambda item: (-float(item["session_kill_rate"]), str(item["agent"])))


def gamewise_table(rows: list[dict[str, str]]) -> list[str]:
    agents = sorted({row["agent"] for row in rows})
    games = sorted({row["game"] for row in rows})
    lines = ["| Agent | " + " | ".join(games) + " |", "| --- | " + " | ".join("---:" for _ in games) + " |"]
    for agent in agents:
        values = []
        for game in games:
            items = [row for row in rows if row["agent"] == agent and row["game"] == game and row["mutant"] != "none"]
            detected = sum(to_int(row, "detected") for row in items)
            values.append(f"{detected / len(items):.3f}" if items else "")
        lines.append(f"| `{agent}` | " + " | ".join(values) + " |")
    return lines


def statistical_tests(rows: list[dict[str, str]], primary_agent: str, alpha: float) -> list[str]:
    faulty = [row for row in rows if row["mutant"] != "none"]
    grouped = {agent: [to_int(row, "detected") for row in faulty if row["agent"] == agent] for agent in sorted({row["agent"] for row in faulty})}
    lines = []
    if len(grouped) >= 2:
        h, p = kruskal_wallis(list(grouped.values()))
        lines.append(f"- Kruskal-Wallis omnibus test over session kill outcomes: H={h:.4f}, approximate p={p:.6f}.")
    if primary_agent not in grouped:
        lines.append(f"- Primary agent `{primary_agent}` not found; pairwise tests skipped.")
        return lines
    pairwise = []
    for agent, values in grouped.items():
        if agent == primary_agent:
            continue
        u, p = mann_whitney_u(grouped[primary_agent], values)
        delta = cliffs_delta(grouped[primary_agent], values)
        pairwise.append({"agent": agent, "u": u, "p": p, "delta": delta})
    adjusted = benjamini_hochberg([item["p"] for item in pairwise], alpha)
    lines.extend(
        [
            "",
            "| Comparison | Mann-Whitney U | Raw p | BH-adjusted p | Reject at alpha | Cliff's delta |",
            "| --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for item, adj in zip(pairwise, adjusted):
        lines.append(
            f"| `{primary_agent}` vs `{item['agent']}` | {item['u']:.2f} | {item['p']:.6f} | "
            f"{adj['adjusted_p']:.6f} | {'yes' if adj['reject'] else 'no'} | {item['delta']:.3f} |"
        )
    return lines


def power_notes(rows: list[dict[str, str]], primary_agent: str, alpha: float) -> list[str]:
    summaries = summarize_agents(rows)
    by_agent = {str(item["agent"]): item for item in summaries}
    if primary_agent not in by_agent:
        return [f"`{primary_agent}` not found."]
    primary_rate = float(by_agent[primary_agent]["session_kill_rate"])
    lines = [
        "| Baseline | Primary Rate | Baseline Rate | Approx. Sessions/Group for 80% Power |",
        "| --- | ---: | ---: | ---: |",
    ]
    for agent, item in by_agent.items():
        if agent == primary_agent:
            continue
        baseline_rate = float(item["session_kill_rate"])
        n = two_proportion_sample_size(primary_rate, baseline_rate, alpha=alpha, power=0.80)
        lines.append(f"| `{agent}` | {primary_rate:.3f} | {baseline_rate:.3f} | {n} |")
    return lines


def bootstrap_ci(values: list[int], samples: int = 3000) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(20260725)
    means = []
    for _ in range(samples):
        draw = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(draw) / len(draw))
    means.sort()
    return means[int(0.025 * samples)], means[int(0.975 * samples)]


def kruskal_wallis(groups: list[list[int]]) -> tuple[float, float]:
    values = [(value, index) for index, group in enumerate(groups) for value in group]
    ranks = rank_values([value for value, _ in values])
    rank_sums = [0.0 for _ in groups]
    counts = [len(group) for group in groups]
    for (_, group_index), rank in zip(values, ranks):
        rank_sums[group_index] += rank
    n = sum(counts)
    h = (12 / (n * (n + 1))) * sum((rank_sums[i] ** 2) / counts[i] for i in range(len(groups)) if counts[i]) - 3 * (n + 1)
    df = max(len(groups) - 1, 1)
    return h, chi_square_sf_approx(h, df)


def mann_whitney_u(x: list[int], y: list[int]) -> tuple[float, float]:
    combined = x + y
    ranks = rank_values(combined)
    rank_x = sum(ranks[: len(x)])
    n1 = len(x)
    n2 = len(y)
    u1 = rank_x - n1 * (n1 + 1) / 2
    mean_u = n1 * n2 / 2
    sd_u = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    if sd_u == 0:
        return u1, 1.0
    z = (u1 - mean_u) / sd_u
    p = 2 * normal_sf(abs(z))
    return u1, min(max(p, 0.0), 1.0)


def cliffs_delta(x: list[int], y: list[int]) -> float:
    if not x or not y:
        return 0.0
    greater = 0
    lesser = 0
    for a in x:
        for b in y:
            if a > b:
                greater += 1
            elif a < b:
                lesser += 1
    return (greater - lesser) / (len(x) * len(y))


def benjamini_hochberg(p_values: list[float], alpha: float) -> list[dict[str, float | bool]]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    m = len(p_values)
    adjusted = [1.0] * m
    min_seen = 1.0
    for rank, (index, p_value) in reversed(list(enumerate(indexed, start=1))):
        value = min(min_seen, p_value * m / rank)
        adjusted[index] = value
        min_seen = value
    return [{"adjusted_p": adjusted[i], "reject": adjusted[i] <= alpha} for i in range(m)]


def rank_values(values: list[int]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        avg_rank = (cursor + 1 + end) / 2
        for i in range(cursor, end):
            ranks[indexed[i][0]] = avg_rank
        cursor = end
    return ranks


def normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def chi_square_sf_approx(x: float, df: int) -> float:
    if x <= 0:
        return 1.0
    # Wilson-Hilferty transform approximation.
    z = ((x / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return normal_sf(z)


def two_proportion_sample_size(p1: float, p2: float, alpha: float, power: float) -> int | str:
    effect = abs(p1 - p2)
    if effect < 1e-9:
        return "no observed effect"
    z_alpha = 1.96 if alpha == 0.05 else 1.96
    z_power = 0.84 if abs(power - 0.80) < 1e-9 else 0.84
    pooled = (p1 + p2) / 2
    numerator = (z_alpha * math.sqrt(2 * pooled * (1 - pooled)) + z_power * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return max(2, math.ceil(numerator / (effect**2)))


def to_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    return int(value) if value else 0


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


if __name__ == "__main__":
    main()
