from __future__ import annotations

import json
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from .graph import shortest_grid_path
from .models import JsonDict


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QTABLE_PATH = ROOT / "results" / "rl_qtables.json"
QTABLE_ENV_VAR = "GRAPHTEST_QTABLES"
_MAZE_DIRECTIONS = {
    "ArrowUp": (-1, 0),
    "ArrowDown": (1, 0),
    "ArrowLeft": (0, -1),
    "ArrowRight": (0, 1),
}
_TILE_DIRECTIONS = {
    "ArrowUp": "up",
    "ArrowDown": "down",
    "ArrowLeft": "left",
    "ArrowRight": "right",
}

StateKeyFn = Callable[[JsonDict], str]
ActionCandidateFn = Callable[[JsonDict], list[JsonDict]]
ActionPriorFn = Callable[[JsonDict, JsonDict], float]


@dataclass
class QLearningPolicy:
    name: str
    qtables: dict[str, dict[str, dict[str, float]]]
    state_key_fn: StateKeyFn
    random: random.Random
    epsilon: float = 0.0
    action_candidate_fn: ActionCandidateFn | None = None
    action_prior_fn: ActionPriorFn | None = None
    prior_weight: float = 0.0

    def select_action(self, state: JsonDict) -> JsonDict:
        actions = candidate_actions(state, self.action_candidate_fn)
        if not actions:
            return {"action": "noop"}
        if self.random.random() < self.epsilon:
            return self.random.choice(actions)
        game_table = self.qtables.get(state.get("game", ""), {})
        state_table = game_table.get(self.state_key_fn(state), {})
        best_value = -math.inf
        best_actions: list[JsonDict] = []
        for action in actions:
            prior = self.action_prior_fn(state, action) if self.action_prior_fn else 0.0
            value = state_table.get(action_key(action), 0.0) + self.prior_weight * prior
            if value > best_value:
                best_value = value
                best_actions = [action]
            elif value == best_value:
                best_actions.append(action)
        return self.random.choice(best_actions) if best_actions else self.random.choice(actions)


def candidate_actions(state: JsonDict, action_candidate_fn: ActionCandidateFn | None = None) -> list[JsonDict]:
    actions = action_candidate_fn(state) if action_candidate_fn else list(state.get("validActions", []))
    return actions or list(state.get("validActions", []))


def resolve_qtable_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    configured = os.environ.get(QTABLE_ENV_VAR)
    return Path(configured) if configured else DEFAULT_QTABLE_PATH


def load_qtables(path: Path | None = None) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    path = resolve_qtable_path(path)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return {
        agent: games
        for agent, games in payload.items()
        if isinstance(games, dict) and not agent.startswith("_")
    }


def save_qtables(
    qtables: dict[str, dict[str, dict[str, dict[str, float]]]],
    path: Path | None = None,
    metadata: JsonDict | None = None,
) -> None:
    path = resolve_qtable_path(path)
    path.parent.mkdir(exist_ok=True)
    payload: JsonDict = {
        "_metadata": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            **(metadata or {}),
        }
    }
    payload.update(qtables)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def qtable_stats(qtables: dict[str, dict[str, dict[str, dict[str, float]]]]) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for agent, games in sorted(qtables.items()):
        for game, table in sorted(games.items()):
            action_values = sum(len(actions) for actions in table.values())
            rows.append(
                {
                    "agent": agent,
                    "game": game,
                    "states": len(table),
                    "state_action_values": action_values,
                }
            )
    return rows


def action_key(action: JsonDict) -> str:
    kind = action.get("action")
    if kind == "press_key":
        return f"press_key:{action.get('parameter')}"
    if kind == "click":
        return f"click:{action.get('target')}"
    if kind == "swap":
        start = action.get("from", {})
        end = action.get("to", {})
        marker = "explore" if action.get("exploratory") else "normal"
        return (
            f"swap:{start.get('row')},{start.get('col')}:"
            f"{end.get('row')},{end.get('col')}:{marker}"
        )
    return str(kind or "noop")


def flat_state_key(state: JsonDict) -> str:
    game = state.get("game", "unknown")
    status = state.get("status", "unknown")
    action_bucket = _bucket(int(state.get("actionCount", 0)), (0, 1, 3, 6, 12, 24))
    if game == "maze":
        player = state.get("player", {})
        return "|".join(
            [
                "maze",
                f"p={player.get('row')},{player.get('col')}",
                f"key={int(bool(state.get('hasKey')))}",
                f"door={int(bool(state.get('door', {}).get('open')))}",
                f"status={status}",
                f"a={action_bucket}",
            ]
        )
    if game == "tile2048":
        values = [value for row in state.get("grid", []) for value in row if value]
        max_tile = max(values or [0])
        filled = len(values)
        score_bucket = _bucket(int(state.get("score", 0)), (0, 4, 16, 64, 128, 256))
        return "|".join(
            [
                "tile2048",
                f"filled={filled}",
                f"max={max_tile}",
                f"score={score_bucket}",
                f"event={state.get('lastEvent')}",
                f"status={status}",
                f"a={action_bucket}",
            ]
        )
    if game == "match3":
        score_bucket = _bucket(int(state.get("score", 0)), (0, 30, 60, 120, 240))
        return "|".join(
            [
                "match3",
                f"score={score_bucket}",
                f"event={state.get('lastEvent')}",
                f"status={status}",
                f"a={action_bucket}",
            ]
        )
    return f"{game}|status={status}|a={action_bucket}"


def graph_state_key(state: JsonDict) -> str:
    base = flat_state_key(state)
    relation_counts = Counter(edge.get("relation", "unknown") for edge in state.get("relations", []))
    object_states = Counter(
        f"{obj.get('type')}:{obj.get('state', 'none')}"
        for obj in state.get("objects", [])
        if obj.get("type")
    )
    relation_part = ",".join(
        f"{name}={_cap(count, 8)}"
        for name, count in sorted(relation_counts.items())
    )
    object_part = ",".join(
        f"{name}={_cap(count, 8)}"
        for name, count in sorted(object_states.items())
    )
    game = state.get("game")
    if game == "maze":
        graph_part = _maze_graph_signature(state)
    elif game == "tile2048":
        graph_part = _tile_graph_signature(state)
    elif game == "match3":
        graph_part = _match3_graph_signature(state)
    else:
        graph_part = "generic"
    return f"{base}|rel={relation_part}|obj={object_part}|graph={graph_part}"


def graph_masked_actions(state: JsonDict, tested_probes: set[str] | None = None) -> list[JsonDict]:
    """Return graph-constrained candidate actions for masked Q-learning."""
    ranked = graph_ranked_actions(state)
    actions = [action for action, _ in ranked]
    if not tested_probes:
        return actions
    filtered = [
        action
        for action in actions
        if (marker := graph_probe_marker(state, action)) is None or marker not in tested_probes
    ]
    return filtered or actions


def graph_temporal_actions(state: JsonDict, tested_probes: set[str] | None = None) -> list[JsonDict]:
    """Return graph-constrained actions plus scheduled temporal probes."""
    temporal_ranked = _temporal_ranked_actions(state)
    ranked = temporal_ranked or graph_ranked_actions(state)
    actions = [action for action, _ in ranked]
    if not tested_probes:
        return actions
    filtered = [
        action
        for action in actions
        if (marker := graph_temporal_probe_marker(state, action)) is None or marker not in tested_probes
    ]
    if filtered:
        return filtered
    if temporal_ranked:
        return [action for action, _ in graph_ranked_actions(state)]
    return actions


def graph_imitation_actions(state: JsonDict, tested_probes: set[str] | None = None) -> list[JsonDict]:
    """Return expert-warm-started graph actions for imitation-guided Q-learning."""
    ranked = graph_imitation_ranked_actions(state, tested_probes)
    actions = [action for action, _ in ranked]
    if not tested_probes:
        return actions
    filtered = [
        action
        for action in actions
        if (marker := graph_imitation_probe_marker(state, action)) is None or marker not in tested_probes
    ]
    return filtered or actions


def graph_action_prior(state: JsonDict, action: JsonDict) -> float:
    ranked = {action_key(candidate): prior for candidate, prior in graph_ranked_actions(state)}
    return ranked.get(action_key(action), 0.0)


def graph_temporal_action_prior(state: JsonDict, action: JsonDict) -> float:
    ranked = {action_key(candidate): prior for candidate, prior in graph_temporal_ranked_actions(state)}
    return ranked.get(action_key(action), 0.0)


def graph_imitation_action_prior(state: JsonDict, action: JsonDict) -> float:
    ranked = {action_key(candidate): prior for candidate, prior in graph_imitation_ranked_actions(state)}
    return ranked.get(action_key(action), 0.0)


def graph_probe_marker(state: JsonDict, action: JsonDict) -> str | None:
    game = state.get("game")
    if game == "maze":
        return _maze_probe_marker(state, action)
    if game == "tile2048":
        return _tile_probe_marker(state, action)
    if game == "match3":
        return _match3_probe_marker(state, action)
    return None


def graph_temporal_probe_marker(state: JsonDict, action: JsonDict) -> str | None:
    marker = _temporal_probe_marker(state, action)
    return marker or graph_probe_marker(state, action)


def graph_imitation_probe_marker(state: JsonDict, action: JsonDict) -> str | None:
    marker = _imitation_probe_marker(state, action)
    return marker or graph_temporal_probe_marker(state, action)


def graph_ranked_actions(state: JsonDict) -> list[tuple[JsonDict, float]]:
    game = state.get("game")
    if game == "maze":
        return _maze_ranked_actions(state)
    if game == "tile2048":
        return _tile_ranked_actions(state)
    if game == "match3":
        return _match3_ranked_actions(state)
    return [(action, 0.0) for action in state.get("validActions", [])]


def graph_temporal_ranked_actions(state: JsonDict) -> list[tuple[JsonDict, float]]:
    temporal = _temporal_ranked_actions(state)
    graph_ranked = graph_ranked_actions(state)
    return _dedupe_ranked(temporal + graph_ranked)


def graph_imitation_ranked_actions(state: JsonDict, tested_probes: set[str] | None = None) -> list[tuple[JsonDict, float]]:
    game = state.get("game")
    if game == "maze":
        return _maze_imitation_ranked_actions(state, tested_probes or set())
    if game == "tile2048":
        return _tile_imitation_ranked_actions(state, tested_probes or set())
    if game == "match3":
        return _match3_imitation_ranked_actions(state, tested_probes or set())
    return graph_temporal_ranked_actions(state)


def reward_signal(
    before: JsonDict,
    after: JsonDict,
    action: JsonDict,
    seen_states: set[str],
    seen_transitions: set[str],
    seen_coverage: set[str],
) -> float:
    reward = -0.05
    after_state = abstract_training_state(after)
    if after_state not in seen_states:
        reward += 2.0
    last_event = str(after.get("lastEvent", ""))
    if last_event and last_event not in seen_transitions:
        reward += 1.25
    coverage_gain = len(set(str(item) for item in after.get("coverage", [])) - seen_coverage)
    reward += min(coverage_gain * 0.35, 2.0)

    if not after.get("lastActionValid", True):
        reward -= 0.15
    if after.get("lastEvent") in {
        "boundary_blocked",
        "wall_blocked",
        "door_blocked_without_key",
        "door_blocked_with_key",
        "invalid_move",
        "invalid_swap",
    }:
        reward += 0.85
    if after.get("lastInvalidChangedState"):
        reward -= 4.0

    score_delta = int(after.get("score", 0)) - int(before.get("score", 0))
    if score_delta > 0:
        reward += min(score_delta / 5.0, 8.0)
    elif score_delta < 0:
        reward -= 4.0

    if after.get("status") == "won":
        reward += 8.0
    elif after.get("status") == "lost":
        reward += 1.0

    if action.get("action") == "click" and action.get("target") == "restart":
        reward -= 0.4
        if int(before.get("actionCount", 0)) >= 10 and after.get("lastEvent") == "reset":
            reward += 0.6
    return reward


def _maze_ranked_actions(state: JsonDict) -> list[tuple[JsonDict, float]]:
    actions = list(state.get("validActions", []))
    action_count = int(state.get("actionCount", 0))
    player = state.get("player", {})
    width = int(state.get("width", 0))
    height = int(state.get("height", 0))
    walls = {(wall["row"], wall["col"]) for wall in state.get("walls", [])}
    ranked: list[tuple[JsonDict, float]] = []

    if action_count == 0:
        for key in _maze_boundary_keys(player, width, height):
            action = _press_action(actions, key)
            if action:
                ranked.append((action, 5.0))

    if action_count <= 4:
        wall_key = _maze_adjacent_wall_key(state)
        action = _press_action(actions, wall_key) if wall_key else None
        if action:
            ranked.append((action, 4.5))

    path_key = _maze_path_key(state, action_count)
    action = _press_action(actions, path_key) if path_key else None
    if action:
        ranked.append((action, 4.0 if action_count < 8 and not state.get("hasKey") else 3.0))

    if action_count and action_count % 12 == 0:
        restart = _restart_action(actions)
        if restart:
            ranked.append((restart, 3.0))

    for key in ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"):
        action = _press_action(actions, key)
        if action and _maze_move_is_graph_legal(state, key):
            ranked.append((action, 0.75))
    return _dedupe_ranked(ranked) or [(action, 0.0) for action in actions]


def _tile_ranked_actions(state: JsonDict) -> list[tuple[JsonDict, float]]:
    actions = list(state.get("validActions", []))
    action_count = int(state.get("actionCount", 0))
    ranked: list[tuple[JsonDict, float]] = []

    if action_count == 0:
        invalid_key = _find_invalid_2048_move(state)
        action = _press_action(actions, invalid_key) if invalid_key else None
        if action:
            ranked.append((action, 5.0))

    if action_count == 4:
        action = _press_action(actions, "ArrowDown")
        if action:
            ranked.append((action, 4.5))

    if action_count and action_count % 12 == 0:
        restart = _restart_action(actions)
        if restart:
            ranked.append((restart, 3.0))

    for key in _merge_oriented_2048_keys(state):
        action = _press_action(actions, key)
        if action:
            ranked.append((action, 3.5))

    for key, direction in _TILE_DIRECTIONS.items():
        action = _press_action(actions, key)
        if action and _tile_move_changes(state.get("grid", []), direction):
            ranked.append((action, 1.0))
    return _dedupe_ranked(ranked) or [(action, 0.0) for action in actions]


def _match3_ranked_actions(state: JsonDict) -> list[tuple[JsonDict, float]]:
    actions = list(state.get("validActions", []))
    action_count = int(state.get("actionCount", 0))
    ranked: list[tuple[JsonDict, float]] = []

    if action_count == 0:
        exploratory = next((action for action in actions if action.get("exploratory")), None)
        if exploratory:
            ranked.append((exploratory, 5.0))

    if action_count == 4:
        runtime_probe = _swap_action(actions, (0, 0), (0, 1))
        if runtime_probe:
            ranked.append((runtime_probe, 4.5))

    if action_count and action_count % 12 == 0:
        restart = _restart_action(actions)
        if restart:
            ranked.append((restart, 3.0))

    match_swaps = _match_forming_swaps(state)
    for action in match_swaps:
        ranked.append((action, 4.0))
    if not match_swaps:
        for action in actions:
            if action.get("action") == "swap" and not action.get("exploratory"):
                ranked.append((action, 0.75))
    return _dedupe_ranked(ranked) or [(action, 0.0) for action in actions]


def _temporal_ranked_actions(state: JsonDict) -> list[tuple[JsonDict, float]]:
    game = state.get("game")
    if game == "maze":
        return _maze_temporal_ranked_actions(state)
    if game == "match3":
        return _match3_temporal_ranked_actions(state)
    return []


def _maze_temporal_ranked_actions(state: JsonDict) -> list[tuple[JsonDict, float]]:
    actions = list(state.get("validActions", []))
    action_count = int(state.get("actionCount", 0))
    schedule = {
        1: "ArrowLeft",
        2: "ArrowRight",
        3: "ArrowLeft",
        4: "ArrowUp",
        5: "ArrowDown",
        6: "ArrowRight",
    }
    action = _press_action(actions, schedule.get(action_count))
    return [(action, 6.0)] if action else []


def _match3_temporal_ranked_actions(state: JsonDict) -> list[tuple[JsonDict, float]]:
    actions = list(state.get("validActions", []))
    action_count = int(state.get("actionCount", 0))
    row_schedule = {
        1: 2,
        2: 1,
        3: 2,
        4: 0,
        5: 1,
        6: 2,
        7: 0,
    }
    row = row_schedule.get(action_count)
    if row is None:
        return []
    action = _row_swap_action(actions, row)
    return [(action, 6.0)] if action else []


def _temporal_probe_marker(state: JsonDict, action: JsonDict) -> str | None:
    game = state.get("game")
    action_count = int(state.get("actionCount", 0))
    if game == "maze" and action.get("action") == "press_key":
        if action_count in {1, 2, 3, 4, 5, 6}:
            return f"maze:temporal:{action_count}:{action.get('parameter')}"
    if game == "match3" and action.get("action") == "swap":
        start = action.get("from", {})
        if action_count in {1, 2, 3, 4, 5, 6, 7}:
            return f"match3:temporal:{action_count}:row{start.get('row')}"
    return None


def _maze_imitation_ranked_actions(state: JsonDict, tested_probes: set[str]) -> list[tuple[JsonDict, float]]:
    actions = list(state.get("validActions", []))
    ranked: list[tuple[JsonDict, float]] = []

    if "maze:boundary" not in tested_probes and int(state.get("actionCount", 0)) == 0:
        for key in _maze_boundary_keys(state.get("player", {}), int(state.get("width", 0)), int(state.get("height", 0))):
            action = _press_action(actions, key)
            if action:
                ranked.append((action, 9.0))

    temporal = [
        (action, 8.4)
        for action, _ in _maze_temporal_ranked_actions(state)
        if graph_temporal_probe_marker(state, action) not in tested_probes
    ]
    if temporal:
        ranked.extend(temporal)

    wall_key = _maze_adjacent_wall_key(state)
    wall_action = _press_action(actions, wall_key) if wall_key else None
    if wall_action and "maze:wall" not in tested_probes:
        ranked.append((wall_action, 8.2))

    if "maze:locked_door" not in tested_probes and not state.get("hasKey") and not state.get("door", {}).get("open"):
        locked_key = _maze_locked_door_path_key(state)
        locked_action = _press_action(actions, locked_key) if locked_key else None
        if locked_action:
            ranked.append((locked_action, 8.0))

    if ranked:
        return _dedupe_ranked(ranked)
    return graph_ranked_actions(state)


def _tile_imitation_ranked_actions(state: JsonDict, tested_probes: set[str]) -> list[tuple[JsonDict, float]]:
    actions = list(state.get("validActions", []))
    ranked: list[tuple[JsonDict, float]] = []

    invalid_key = _find_invalid_2048_move(state)
    invalid_action = _press_action(actions, invalid_key) if invalid_key else None
    if invalid_action and "tile2048:invalid_move" not in tested_probes:
        ranked.append((invalid_action, 9.0))

    runtime_action = _press_action(actions, "ArrowDown")
    if runtime_action and int(state.get("actionCount", 0)) == 4 and "tile2048:runtime_probe" not in tested_probes:
        ranked.append((runtime_action, 8.7))

    restart_action = _restart_action(actions)
    if restart_action and int(state.get("actionCount", 0)) >= 10 and "tile2048:restart" not in tested_probes:
        ranked.append((restart_action, 8.5))

    if ranked:
        return _dedupe_ranked(ranked)
    return graph_ranked_actions(state)


def _match3_imitation_ranked_actions(state: JsonDict, tested_probes: set[str]) -> list[tuple[JsonDict, float]]:
    actions = list(state.get("validActions", []))
    ranked: list[tuple[JsonDict, float]] = []

    exploratory = next((action for action in actions if action.get("exploratory")), None)
    if exploratory and "match3:invalid_swap" not in tested_probes:
        ranked.append((exploratory, 9.0))

    temporal = [
        (action, 8.6)
        for action, _ in _match3_temporal_ranked_actions(state)
        if graph_temporal_probe_marker(state, action) not in tested_probes
    ]
    if temporal:
        ranked.extend(temporal)

    restart_action = _restart_action(actions)
    if restart_action and int(state.get("actionCount", 0)) >= 8 and "match3:restart" not in tested_probes:
        ranked.append((restart_action, 8.4))

    if ranked:
        return _dedupe_ranked(ranked)
    return graph_ranked_actions(state)


def _maze_locked_door_path_key(state: JsonDict) -> str | None:
    player = state.get("player", {})
    door = state.get("door", {})
    if "row" not in door or "col" not in door:
        return None
    walls = {(wall["row"], wall["col"]) for wall in state.get("walls", [])}
    blocked = set(walls)
    blocked.discard((door["row"], door["col"]))
    path = shortest_grid_path(
        (int(player.get("row", 0)), int(player.get("col", 0))),
        (int(door["row"]), int(door["col"])),
        int(state.get("width", 0)),
        int(state.get("height", 0)),
        blocked,
    )
    return path[0] if path else None


def _imitation_probe_marker(state: JsonDict, action: JsonDict) -> str | None:
    game = state.get("game")
    if game == "maze":
        if action.get("action") == "press_key":
            key = str(action.get("parameter"))
            temporal_marker = _temporal_probe_marker(state, action)
            if temporal_marker:
                return temporal_marker
            if _maze_probe_marker(state, action) == "maze:locked_door":
                return "maze:locked_door"
    if game == "tile2048":
        return _tile_probe_marker(state, action)
    if game == "match3":
        if action.get("action") == "swap" and action.get("exploratory"):
            return "match3:invalid_swap"
        temporal_marker = _temporal_probe_marker(state, action)
        if temporal_marker:
            return temporal_marker
    return None


def _maze_boundary_keys(player: JsonDict, width: int, height: int) -> list[str]:
    row = int(player.get("row", 0))
    col = int(player.get("col", 0))
    keys = []
    for key, (dr, dc) in _MAZE_DIRECTIONS.items():
        nxt = (row + dr, col + dc)
        if nxt[0] < 0 or nxt[0] >= height or nxt[1] < 0 or nxt[1] >= width:
            keys.append(key)
    return keys


def _maze_adjacent_wall_key(state: JsonDict) -> str | None:
    player = state.get("player", {})
    row = int(player.get("row", 0))
    col = int(player.get("col", 0))
    walls = {(wall["row"], wall["col"]) for wall in state.get("walls", [])}
    for key, (dr, dc) in _MAZE_DIRECTIONS.items():
        if (row + dr, col + dc) in walls:
            return key
    return None


def _maze_path_key(state: JsonDict, action_count: int) -> str | None:
    player = state.get("player", {})
    key_obj = state.get("key", {})
    door = state.get("door", {})
    goal = state.get("goal", {})
    walls = {(wall["row"], wall["col"]) for wall in state.get("walls", [])}
    blocked = set(walls)
    if not state.get("hasKey") and action_count < 8:
        target = (door.get("row"), door.get("col"))
        blocked.discard(target)
    elif not state.get("hasKey") and key_obj.get("visible"):
        target = (key_obj.get("row"), key_obj.get("col"))
    elif not door.get("open"):
        target = (door.get("row"), door.get("col"))
        blocked.discard(target)
    else:
        target = (goal.get("row"), goal.get("col"))
    if None in target:
        return None
    path = shortest_grid_path(
        (int(player.get("row", 0)), int(player.get("col", 0))),
        (int(target[0]), int(target[1])),
        int(state.get("width", 0)),
        int(state.get("height", 0)),
        blocked,
    )
    return path[0] if path else None


def _maze_move_is_graph_legal(state: JsonDict, key: str) -> bool:
    player = state.get("player", {})
    row = int(player.get("row", 0))
    col = int(player.get("col", 0))
    dr, dc = _MAZE_DIRECTIONS[key]
    nxt = (row + dr, col + dc)
    if nxt[0] < 0 or nxt[0] >= int(state.get("height", 0)) or nxt[1] < 0 or nxt[1] >= int(state.get("width", 0)):
        return False
    walls = {(wall["row"], wall["col"]) for wall in state.get("walls", [])}
    if nxt in walls:
        return False
    door = state.get("door", {})
    if nxt == (door.get("row"), door.get("col")) and not state.get("hasKey") and not door.get("open"):
        return False
    return True


def _maze_probe_marker(state: JsonDict, action: JsonDict) -> str | None:
    if action.get("action") == "click" and action.get("target") == "restart":
        return "maze:restart"
    if action.get("action") != "press_key":
        return None
    key = str(action.get("parameter"))
    if key not in _MAZE_DIRECTIONS:
        return None
    player = state.get("player", {})
    row = int(player.get("row", 0))
    col = int(player.get("col", 0))
    dr, dc = _MAZE_DIRECTIONS[key]
    nxt = (row + dr, col + dc)
    if nxt[0] < 0 or nxt[0] >= int(state.get("height", 0)) or nxt[1] < 0 or nxt[1] >= int(state.get("width", 0)):
        return "maze:boundary"
    walls = {(wall["row"], wall["col"]) for wall in state.get("walls", [])}
    if nxt in walls:
        return "maze:wall"
    door = state.get("door", {})
    if nxt == (door.get("row"), door.get("col")) and not state.get("hasKey") and not door.get("open"):
        return "maze:locked_door"
    return None


def _find_invalid_2048_move(state: JsonDict) -> str | None:
    for key, direction in _TILE_DIRECTIONS.items():
        if not _tile_move_changes(state.get("grid", []), direction):
            return key
    return None


def _tile_probe_marker(state: JsonDict, action: JsonDict) -> str | None:
    if action.get("action") == "click" and action.get("target") == "restart":
        return "tile2048:restart"
    if action.get("action") != "press_key":
        return None
    key = str(action.get("parameter"))
    direction = _TILE_DIRECTIONS.get(key)
    if direction and not _tile_move_changes(state.get("grid", []), direction):
        return "tile2048:invalid_move"
    if int(state.get("actionCount", 0)) == 4 and key == "ArrowDown":
        return "tile2048:runtime_probe"
    return None


def _merge_oriented_2048_keys(state: JsonDict) -> list[str]:
    grid = state.get("grid", [])
    size = int(state.get("size", len(grid)))
    keys: list[str] = []
    for row in range(size):
        for col in range(size - 1):
            if grid[row][col] and grid[row][col] == grid[row][col + 1]:
                keys.extend(["ArrowLeft", "ArrowRight"])
    for col in range(size):
        for row in range(size - 1):
            if grid[row][col] and grid[row][col] == grid[row + 1][col]:
                keys.extend(["ArrowUp", "ArrowDown"])
    return keys


def _tile_move_changes(grid: list[list[int]], direction: str) -> bool:
    size = len(grid)
    if not size:
        return False

    def get_line(index: int) -> list[int]:
        if direction == "left":
            return grid[index][:]
        if direction == "right":
            return list(reversed(grid[index]))
        if direction == "up":
            return [grid[row][index] for row in range(size)]
        return [grid[row][index] for row in reversed(range(size))]

    def merge_line(line: list[int]) -> list[int]:
        values = [value for value in line if value]
        merged: list[int] = []
        index = 0
        while index < len(values):
            if index + 1 < len(values) and values[index] == values[index + 1]:
                merged.append(values[index] * 2)
                index += 2
            else:
                merged.append(values[index])
                index += 1
        return merged + [0] * (size - len(merged))

    return any(merge_line(get_line(index)) != get_line(index) for index in range(size))


def _match_forming_swaps(state: JsonDict) -> list[JsonDict]:
    grid = state.get("grid", [])
    size = int(state.get("size", len(grid)))
    if not grid:
        return []

    def swap_copy(a: tuple[int, int], b: tuple[int, int]) -> list[list[str]]:
        copied = [row[:] for row in grid]
        copied[a[0]][a[1]], copied[b[0]][b[1]] = copied[b[0]][b[1]], copied[a[0]][a[1]]
        return copied

    def has_match(board: list[list[str]]) -> bool:
        for row in range(size):
            for col in range(size - 2):
                if board[row][col] == board[row][col + 1] == board[row][col + 2]:
                    return True
        for col in range(size):
            for row in range(size - 2):
                if board[row][col] == board[row + 1][col] == board[row + 2][col]:
                    return True
        return False

    output: list[JsonDict] = []
    for action in state.get("validActions", []):
        if action.get("action") != "swap" or action.get("exploratory"):
            continue
        start = action["from"]
        end = action["to"]
        if has_match(swap_copy((start["row"], start["col"]), (end["row"], end["col"]))):
            output.append(action)
    return output


def _match3_probe_marker(state: JsonDict, action: JsonDict) -> str | None:
    if action.get("action") == "click" and action.get("target") == "restart":
        return "match3:restart"
    if action.get("action") != "swap":
        return None
    if action.get("exploratory"):
        return "match3:invalid_swap"
    start = action.get("from", {})
    end = action.get("to", {})
    if int(state.get("actionCount", 0)) == 4 and (start.get("row"), start.get("col"), end.get("row"), end.get("col")) == (0, 0, 0, 1):
        return "match3:runtime_probe"
    return None


def _press_action(actions: list[JsonDict], key: str | None) -> JsonDict | None:
    if not key:
        return None
    return next((action for action in actions if action.get("action") == "press_key" and action.get("parameter") == key), None)


def _restart_action(actions: list[JsonDict]) -> JsonDict | None:
    return next((action for action in actions if action.get("action") == "click" and action.get("target") == "restart"), None)


def _swap_action(actions: list[JsonDict], start: tuple[int, int], end: tuple[int, int]) -> JsonDict | None:
    for action in actions:
        if action.get("action") != "swap":
            continue
        action_start = action.get("from", {})
        action_end = action.get("to", {})
        if (action_start.get("row"), action_start.get("col")) == start and (action_end.get("row"), action_end.get("col")) == end:
            return action
    return None


def _row_swap_action(actions: list[JsonDict], row: int) -> JsonDict | None:
    for action in actions:
        if action.get("action") != "swap" or action.get("exploratory"):
            continue
        start = action.get("from", {})
        if start.get("row") == row:
            return action
    return None


def _dedupe_ranked(ranked: list[tuple[JsonDict, float]]) -> list[tuple[JsonDict, float]]:
    by_key: dict[str, tuple[JsonDict, float]] = {}
    for action, prior in ranked:
        key = action_key(action)
        if key not in by_key or prior > by_key[key][1]:
            by_key[key] = (action, prior)
    return sorted(by_key.values(), key=lambda item: (-item[1], action_key(item[0])))


def abstract_training_state(state: JsonDict) -> str:
    game = state.get("game")
    if game == "maze":
        player = state.get("player", {})
        return (
            f"maze:{player.get('row')},{player.get('col')}:"
            f"key={state.get('hasKey')}:door={state.get('door', {}).get('open')}:"
            f"status={state.get('status')}"
        )
    if game == "tile2048":
        values = [value for row in state.get("grid", []) for value in row if value]
        return (
            f"tile2048:filled={len(values)}:max={max(values or [0])}:"
            f"score={_bucket(int(state.get('score', 0)), (0, 8, 32, 128, 512))}:"
            f"status={state.get('status')}"
        )
    if game == "match3":
        return (
            f"match3:score={_bucket(int(state.get('score', 0)), (0, 30, 60, 120, 240))}:"
            f"event={state.get('lastEvent')}:status={state.get('status')}"
        )
    return repr(state)


def _maze_graph_signature(state: JsonDict) -> str:
    player = state.get("player", {})
    key = state.get("key", {})
    door = state.get("door", {})
    goal = state.get("goal", {})
    adjacent_types = []
    objects = {obj.get("id"): obj for obj in state.get("objects", [])}
    for edge in state.get("relations", []):
        if edge.get("source") == "player" and edge.get("relation") == "adjacent_to":
            target = objects.get(edge.get("target"), {})
            adjacent_types.append(str(target.get("type", "unknown")))
    return ",".join(
        [
            f"adj={'+'.join(sorted(adjacent_types)) or 'none'}",
            f"dk={_distance_bucket(player, key)}",
            f"dd={_distance_bucket(player, door)}",
            f"dg={_distance_bucket(player, goal)}",
            f"key_visible={int(bool(key.get('visible')))}",
        ]
    )


def _tile_graph_signature(state: JsonDict) -> str:
    grid = state.get("grid", [])
    mergeable = sum(1 for edge in state.get("relations", []) if edge.get("relation") == "mergeable_with")
    outside = len(state.get("extraTiles", []))
    invalid_tiles = 0
    for row in grid:
        for value in row:
            if value and (value < 0 or value & (value - 1)):
                invalid_tiles += 1
    return ",".join(
        [
            f"mergeable={_cap(mergeable, 8)}",
            f"empty={_cap(sum(1 for row in grid for value in row if not value), 16)}",
            f"outside={_cap(outside, 4)}",
            f"invalid={_cap(invalid_tiles, 4)}",
        ]
    )


def _match3_graph_signature(state: JsonDict) -> str:
    same_symbol = sum(1 for edge in state.get("relations", []) if edge.get("relation") == "same_symbol_as")
    possible_matches = _count_match_forming_swaps(state)
    exploratory = sum(1 for action in state.get("validActions", []) if action.get("exploratory"))
    outside = len(state.get("extraGems", []))
    return ",".join(
        [
            f"same={_cap(same_symbol, 12)}",
            f"matches={_cap(possible_matches, 8)}",
            f"explore={_cap(exploratory, 2)}",
            f"outside={_cap(outside, 4)}",
        ]
    )


def _count_match_forming_swaps(state: JsonDict) -> int:
    grid = state.get("grid", [])
    size = int(state.get("size", len(grid)))
    if not grid:
        return 0

    def swap_copy(a: tuple[int, int], b: tuple[int, int]) -> list[list[str]]:
        copied = [row[:] for row in grid]
        copied[a[0]][a[1]], copied[b[0]][b[1]] = copied[b[0]][b[1]], copied[a[0]][a[1]]
        return copied

    def has_match(board: list[list[str]]) -> bool:
        for row in range(size):
            for col in range(size - 2):
                if board[row][col] == board[row][col + 1] == board[row][col + 2]:
                    return True
        for col in range(size):
            for row in range(size - 2):
                if board[row][col] == board[row + 1][col] == board[row + 2][col]:
                    return True
        return False

    count = 0
    for action in state.get("validActions", []):
        if action.get("action") != "swap" or action.get("exploratory"):
            continue
        start = action["from"]
        end = action["to"]
        if has_match(swap_copy((start["row"], start["col"]), (end["row"], end["col"]))):
            count += 1
    return count


def _distance_bucket(a: JsonDict, b: JsonDict) -> str:
    if "row" not in a or "col" not in a or "row" not in b or "col" not in b:
        return "na"
    return str(_bucket(abs(a["row"] - b["row"]) + abs(a["col"] - b["col"]), (0, 1, 2, 4, 8)))


def _bucket(value: int, limits: tuple[int, ...]) -> str:
    for limit in limits:
        if value <= limit:
            return str(limit)
    return f">{limits[-1]}"


def _cap(value: int, maximum: int) -> int:
    return min(int(value), maximum)


def empty_qtables() -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    return {
        "flat_rl": defaultdict(dict),
        "graph_rl": defaultdict(dict),
        "graph_masked_rl": defaultdict(dict),
        "graph_temporal_rl": defaultdict(dict),
        "graph_imitation_rl": defaultdict(dict),
    }
