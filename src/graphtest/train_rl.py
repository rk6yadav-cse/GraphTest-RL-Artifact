from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from .browser import execute_action, find_browser_executable, get_state
from .config import GAMES
from .rl import (
    DEFAULT_QTABLE_PATH,
    abstract_training_state,
    action_key,
    candidate_actions,
    empty_qtables,
    flat_state_key,
    graph_action_prior,
    graph_imitation_action_prior,
    graph_imitation_actions,
    graph_imitation_probe_marker,
    graph_imitation_ranked_actions,
    graph_masked_actions,
    graph_probe_marker,
    graph_temporal_action_prior,
    graph_temporal_actions,
    graph_temporal_probe_marker,
    graph_state_key,
    qtable_stats,
    reward_signal,
    save_qtables,
)
from .server import StaticServer


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train local RL policies for GraphTest-Agent.")
    parser.add_argument(
        "--agents",
        nargs="+",
        choices=("flat_rl", "graph_rl", "graph_masked_rl", "graph_temporal_rl", "graph_imitation_rl"),
        default=["flat_rl", "graph_rl", "graph_masked_rl", "graph_temporal_rl", "graph_imitation_rl"],
    )
    parser.add_argument("--games", nargs="+", default=[game.name for game in GAMES])
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--max-actions", type=int, default=40)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--gamma", type=float, default=0.90)
    parser.add_argument("--epsilon-start", type=float, default=0.45)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--imitation-episodes", type=int, default=30)
    parser.add_argument("--imitation-weight", type=float, default=6.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_QTABLE_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--label", default="rl_training_summary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_games = [game for game in GAMES if game.name in set(args.games)]
    results_dir = args.results_dir if args.results_dir.is_absolute() else ROOT / args.results_dir
    results_dir.mkdir(exist_ok=True)
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    qtables = empty_qtables()
    episode_rows: list[dict[str, object]] = []
    rng = random.Random(args.seed)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = results_dir / f"{args.label}_{stamp}.csv"
    latest_summary_path = results_dir / "latest_rl_training_summary.csv"

    with StaticServer(ROOT) as server:
        print(f"Serving games at {server.base_url}")
        with sync_playwright() as p:
            executable_path = find_browser_executable()
            browser = p.chromium.launch(headless=True, executable_path=executable_path)
            page = browser.new_page(viewport={"width": 900, "height": 700})
            total = len(args.agents) * len(selected_games) * args.episodes
            index = 0
            for agent_name in args.agents:
                for game in selected_games:
                    table = qtables[agent_name].setdefault(game.name, defaultdict(dict))
                    if agent_name == "graph_imitation_rl" and args.imitation_episodes > 0:
                        demo_count = warm_start_imitation_table(
                            page=page,
                            base_url=server.base_url,
                            game=game.name,
                            table=table,
                            episodes=args.imitation_episodes,
                            seed=args.seed,
                            max_actions=args.max_actions,
                            imitation_weight=args.imitation_weight,
                            alpha=args.alpha,
                            gamma=args.gamma,
                        )
                        print(
                            f"Warm-started graph_imitation_rl game={game.name} "
                            f"with {demo_count} expert state-action updates"
                        )
                    for episode in range(args.episodes):
                        index += 1
                        epsilon = interpolate(
                            args.epsilon_start,
                            args.epsilon_end,
                            episode,
                            max(args.episodes - 1, 1),
                        )
                        train_seed = args.seed + episode
                        print(
                            f"[{index}/{total}] train agent={agent_name} "
                            f"game={game.name} episode={episode} epsilon={epsilon:.3f}"
                        )
                        row = train_episode(
                            page=page,
                            base_url=server.base_url,
                            game=game.name,
                            agent_name=agent_name,
                            table=table,
                            episode=episode,
                            seed=train_seed,
                            rng=rng,
                            max_actions=args.max_actions,
                            alpha=args.alpha,
                            gamma=args.gamma,
                            epsilon=epsilon,
                        )
                        episode_rows.append(row)
            browser.close()

    metadata = {
        "algorithm": "tabular_q_learning",
        "training_mutant": "none",
        "episodes_per_agent_game": args.episodes,
        "max_actions": args.max_actions,
        "alpha": args.alpha,
        "gamma": args.gamma,
        "epsilon_start": args.epsilon_start,
        "epsilon_end": args.epsilon_end,
        "imitation_episodes": args.imitation_episodes,
        "imitation_weight": args.imitation_weight,
        "seed": args.seed,
        "games": [game.name for game in selected_games],
        "agents": args.agents,
    }
    save_qtables(qtables, output_path, metadata=metadata)
    write_csv(episode_rows, summary_path)
    write_csv(episode_rows, latest_summary_path)
    print(f"Wrote {output_path}")
    print(f"Wrote {summary_path}")
    print("Q-table summary")
    for row in qtable_stats(qtables):
        print(
            f"{row['agent']}, {row['game']}: "
            f"{row['states']} states, {row['state_action_values']} state-action values"
        )


def train_episode(
    page,
    base_url: str,
    game: str,
    agent_name: str,
    table: dict[str, dict[str, float]],
    episode: int,
    seed: int,
    rng: random.Random,
    max_actions: int,
    alpha: float,
    gamma: float,
    epsilon: float,
) -> dict[str, object]:
    page.goto(f"{base_url}/games/{game}/index.html?mutant=none&seed={seed}", wait_until="domcontentloaded")
    state_key_fn = state_key_for_agent(agent_name)
    tested_probes: set[str] = set()
    action_candidate_fn, action_prior_fn, probe_marker_fn, prior_weight = training_policy(agent_name, tested_probes)
    seen_states: set[str] = set()
    seen_transitions: set[str] = set()
    seen_coverage: set[str] = set()
    total_reward = 0.0
    steps = 0
    invalid_actions = 0

    state = get_state(page)
    seen_states.add(abstract_training_state(state))
    seen_transitions.add(str(state.get("lastEvent", "")))
    seen_coverage.update(str(item) for item in state.get("coverage", []))

    for step in range(max_actions):
        state_key = state_key_fn(state)
        actions = candidate_actions(state, action_candidate_fn)
        action = select_training_action(table, state_key, state, actions, rng, epsilon, action_prior_fn, prior_weight)
        action_id = action_key(action)
        before = state
        try:
            execute_action(page, action)
            after = get_state(page)
        except (PlaywrightError, RuntimeError) as exc:
            invalid_actions += 1
            print(f"Training action failed agent={agent_name} game={game} episode={episode}: {short_error(exc)}")
            break
        marker = probe_marker_fn(before, action) if probe_marker_fn else None
        if marker:
            tested_probes.add(marker)
        if not after.get("lastActionValid", True):
            invalid_actions += 1
        reward = reward_signal(before, after, action, seen_states, seen_transitions, seen_coverage)
        total_reward += reward
        next_state_key = state_key_fn(after)
        next_actions = candidate_actions(after, action_candidate_fn)
        update_q_value(table, state_key, action_id, reward, next_state_key, next_actions, alpha, gamma)

        seen_states.add(abstract_training_state(after))
        if after.get("lastEvent"):
            seen_transitions.add(str(after.get("lastEvent")))
        seen_coverage.update(str(item) for item in after.get("coverage", []))
        state = after
        steps = step + 1

        if after.get("status") in {"won", "lost"}:
            break

    return {
        "agent": agent_name,
        "game": game,
        "episode": episode,
        "seed": seed,
        "steps": steps,
        "total_reward": f"{total_reward:.4f}",
        "invalid_actions": invalid_actions,
        "states": len(seen_states),
        "transitions": len(seen_transitions),
        "coverage": len(seen_coverage),
        "epsilon": f"{epsilon:.4f}",
    }


def warm_start_imitation_table(
    page,
    base_url: str,
    game: str,
    table: dict[str, dict[str, float]],
    episodes: int,
    seed: int,
    max_actions: int,
    imitation_weight: float,
    alpha: float,
    gamma: float,
) -> int:
    updates = 0
    for episode in range(episodes):
        page.goto(f"{base_url}/games/{game}/index.html?mutant=none&seed={seed + episode}", wait_until="domcontentloaded")
        tested_probes: set[str] = set()
        seen_states: set[str] = set()
        seen_transitions: set[str] = set()
        seen_coverage: set[str] = set()
        state = get_state(page)
        seen_states.add(abstract_training_state(state))
        seen_transitions.add(str(state.get("lastEvent", "")))
        seen_coverage.update(str(item) for item in state.get("coverage", []))

        for _ in range(max_actions):
            ranked = graph_imitation_ranked_actions(state, tested_probes)
            actions = [action for action, _ in ranked] or graph_imitation_actions(state, tested_probes)
            if not actions:
                break
            action = actions[0]
            state_key = graph_state_key(state)
            action_id = action_key(action)
            state_row = table.setdefault(state_key, {})
            prior = graph_imitation_action_prior(state, action)
            state_row[action_id] = max(state_row.get(action_id, 0.0), imitation_weight + prior)

            before = state
            try:
                execute_action(page, action)
                after = get_state(page)
            except (PlaywrightError, RuntimeError) as exc:
                print(f"Imitation warm-start action failed game={game} episode={episode}: {short_error(exc)}")
                break
            marker = graph_imitation_probe_marker(before, action)
            if marker:
                tested_probes.add(marker)
            reward = reward_signal(before, after, action, seen_states, seen_transitions, seen_coverage)
            next_state_key = graph_state_key(after)
            next_actions = graph_imitation_actions(after, tested_probes)
            update_q_value(
                table,
                state_key,
                action_id,
                reward + imitation_weight,
                next_state_key,
                next_actions,
                min(max(alpha, 0.55), 0.75),
                gamma,
            )
            updates += 1

            seen_states.add(abstract_training_state(after))
            if after.get("lastEvent"):
                seen_transitions.add(str(after.get("lastEvent")))
            seen_coverage.update(str(item) for item in after.get("coverage", []))
            state = after
            if after.get("status") in {"won", "lost"}:
                break
    return updates


def select_training_action(
    table: dict[str, dict[str, float]],
    state_key: str,
    state: dict[str, object],
    actions: list[dict[str, object]],
    rng: random.Random,
    epsilon: float,
    action_prior_fn,
    prior_weight: float,
) -> dict[str, object]:
    if not actions:
        return {"action": "noop"}
    if rng.random() < epsilon:
        return rng.choice(actions)
    state_row = table.setdefault(state_key, {})
    best_value = max((action_value(state_row, state, action, action_prior_fn, prior_weight) for action in actions), default=0.0)
    best_actions = [action for action in actions if action_value(state_row, state, action, action_prior_fn, prior_weight) == best_value]
    return rng.choice(best_actions or actions)


def update_q_value(
    table: dict[str, dict[str, float]],
    state_key: str,
    action_id: str,
    reward: float,
    next_state_key: str,
    next_actions: list[dict[str, object]],
    alpha: float,
    gamma: float,
) -> None:
    state_row = table.setdefault(state_key, {})
    next_row = table.setdefault(next_state_key, {})
    future = max((next_row.get(action_key(action), 0.0) for action in next_actions), default=0.0)
    old_value = state_row.get(action_id, 0.0)
    state_row[action_id] = old_value + alpha * (reward + gamma * future - old_value)


def interpolate(start: float, end: float, index: int, denominator: int) -> float:
    fraction = min(max(index / denominator, 0.0), 1.0)
    return start + (end - start) * fraction


def state_key_for_agent(agent_name: str):
    return graph_state_key if agent_name in {"graph_rl", "graph_masked_rl", "graph_temporal_rl", "graph_imitation_rl"} else flat_state_key


def training_policy(agent_name: str, tested_probes: set[str]):
    if agent_name == "graph_masked_rl":
        return (
            lambda item: graph_masked_actions(item, tested_probes),
            graph_action_prior,
            graph_probe_marker,
            0.35,
        )
    if agent_name == "graph_temporal_rl":
        return (
            lambda item: graph_temporal_actions(item, tested_probes),
            graph_temporal_action_prior,
            graph_temporal_probe_marker,
            0.35,
        )
    if agent_name == "graph_imitation_rl":
        return (
            lambda item: graph_imitation_actions(item, tested_probes),
            graph_imitation_action_prior,
            graph_imitation_probe_marker,
            0.45,
        )
    return None, None, None, 0.0


def action_value(
    state_row: dict[str, float],
    state: dict[str, object],
    action: dict[str, object],
    action_prior_fn,
    prior_weight: float,
) -> float:
    prior = action_prior_fn(state, action) if action_prior_fn else 0.0
    return state_row.get(action_key(action), 0.0) + prior_weight * prior


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def short_error(exc: Exception) -> str:
    return str(exc).splitlines()[0]


if __name__ == "__main__":
    main()
