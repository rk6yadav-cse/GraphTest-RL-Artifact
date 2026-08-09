from __future__ import annotations

import random
from collections import defaultdict
from typing import Protocol

from .graph import build_graph, serialize_graph, shortest_grid_path
from .models import AgentDecision, JsonDict
from .rl import (
    QLearningPolicy,
    flat_state_key,
    graph_action_prior,
    graph_imitation_action_prior,
    graph_imitation_actions,
    graph_imitation_probe_marker,
    graph_masked_actions,
    graph_probe_marker,
    graph_temporal_action_prior,
    graph_temporal_actions,
    graph_temporal_probe_marker,
    graph_state_key,
    load_qtables,
)


class Agent(Protocol):
    name: str

    def decide(self, state: JsonDict) -> AgentDecision:
        ...


class BaseAgent:
    name = "base"

    def __init__(self, seed: int = 0) -> None:
        self.random = random.Random(seed)
        self.step = 0
        self.memory: dict[str, set[str]] = defaultdict(set)

    def _remembered(self, game: str, key: str) -> bool:
        return key in self.memory[game]

    def _remember(self, game: str, key: str) -> None:
        self.memory[game].add(key)

    def _fallback(self, state: JsonDict, reason: str) -> AgentDecision:
        actions = state.get("validActions", [])
        action = actions[self.step % len(actions)] if actions else {"action": "noop"}
        self.step += 1
        return AgentDecision("Fallback exploration", action, reason)


class RandomTester(BaseAgent):
    name = "random"

    def decide(self, state: JsonDict) -> AgentDecision:
        actions = state.get("validActions", [])
        action = self.random.choice(actions) if actions else {"action": "noop"}
        return AgentDecision("Random valid-action exploration", action, "Uniform random baseline")


class ScriptedTester(BaseAgent):
    name = "scripted"

    scripts = {
        "maze": ["ArrowRight", "ArrowRight", "ArrowDown", "ArrowDown", "ArrowRight", "ArrowDown", "ArrowDown", "ArrowRight", "ArrowRight", "ArrowDown"],
        "tile2048": ["ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft", "ArrowLeft", "ArrowUp", "ArrowRight"],
        "match3": [
            {"action": "swap", "from": {"row": 0, "col": 0}, "to": {"row": 0, "col": 1}},
            {"action": "swap", "from": {"row": 1, "col": 0}, "to": {"row": 1, "col": 1}},
            {"action": "swap", "from": {"row": 2, "col": 1}, "to": {"row": 2, "col": 2}},
            {"action": "swap", "from": {"row": 0, "col": 0}, "to": {"row": 4, "col": 4}},
        ],
    }

    def decide(self, state: JsonDict) -> AgentDecision:
        game = state["game"]
        script = self.scripts.get(game, [])
        item = script[self.step % len(script)] if script else None
        self.step += 1
        if isinstance(item, str):
            return AgentDecision("Replay scripted key sequence", {"action": "press_key", "parameter": item}, "Fixed test-case baseline")
        if item is not None:
            return AgentDecision("Replay scripted swap sequence", item, "Fixed test-case baseline")
        return self._fallback(state, "No script available")


class StructuredStateAgent(BaseAgent):
    name = "structured"

    def decide(self, state: JsonDict) -> AgentDecision:
        game = state["game"]
        if game == "maze":
            return self._maze(state)
        if game == "tile2048":
            return self._tile2048(state)
        if game == "match3":
            return self._match3(state)
        return self._fallback(state, "Unknown game")

    def _maze(self, state: JsonDict) -> AgentDecision:
        cycle = ["ArrowRight", "ArrowDown", "ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp"]
        if state.get("actionCount", 0) and state["actionCount"] % 12 == 0:
            return AgentDecision("Test restart control", {"action": "click", "target": "restart"}, "Flat state includes restart control")
        key = cycle[self.step % len(cycle)]
        self.step += 1
        return AgentDecision("Explore visible grid", {"action": "press_key", "parameter": key}, "Flat-state scan without relation planning")

    def _tile2048(self, state: JsonDict) -> AgentDecision:
        for key in ("ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown"):
            marker = f"{state['game']}:{key}:{state.get('actionCount', 0)}"
            if not self._remembered(state["game"], marker):
                self._remember(state["game"], marker)
                return AgentDecision("Try movement direction", {"action": "press_key", "parameter": key}, "Flat grid heuristic")
        return AgentDecision("Retest restart", {"action": "click", "target": "restart"}, "Periodic control coverage")

    def _match3(self, state: JsonDict) -> AgentDecision:
        actions = [a for a in state.get("validActions", []) if a.get("action") == "swap" and not a.get("exploratory")]
        if state.get("actionCount", 0) and state["actionCount"] % 10 == 0:
            return AgentDecision("Test restart control", {"action": "click", "target": "restart"}, "Flat control coverage")
        action = actions[self.step % len(actions)] if actions else {"action": "click", "target": "restart"}
        self.step += 1
        return AgentDecision("Enumerate adjacent swaps", action, "Flat board enumeration")


class LiteratureMatrixPlaytestAgent(BaseAgent):
    name = "lap_matrix"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.structured = StructuredStateAgent(seed=seed)

    def decide(self, state: JsonDict) -> AgentDecision:
        if state["game"] == "match3":
            action = self._match3_matrix_policy(state)
            if action:
                return AgentDecision(
                    "Select match-forming swap from matrix observation",
                    action,
                    "Literature-style Match-3 automatic playtest baseline using flat board matrix",
                )
        fallback = self.structured.decide(state)
        return AgentDecision(fallback.testing_goal, fallback.action, "Literature baseline fallback for non-Match-3 game")

    def _match3_matrix_policy(self, state: JsonDict) -> JsonDict | None:
        if state.get("actionCount", 0) and state["actionCount"] % 12 == 0:
            return {"action": "click", "target": "restart"}
        grid = state["grid"]
        size = state["size"]

        def swap_copy(a: tuple[int, int], b: tuple[int, int]) -> list[list[str]]:
            copied = [row[:] for row in grid]
            copied[a[0]][a[1]], copied[b[0]][b[1]] = copied[b[0]][b[1]], copied[a[0]][a[1]]
            return copied

        def match_count(board: list[list[str]]) -> int:
            matched: set[tuple[int, int]] = set()
            for row in range(size):
                run = [(row, 0)]
                for col in range(1, size):
                    if board[row][col] == board[row][col - 1]:
                        run.append((row, col))
                    else:
                        if len(run) >= 3:
                            matched.update(run)
                        run = [(row, col)]
                if len(run) >= 3:
                    matched.update(run)
            for col in range(size):
                run = [(0, col)]
                for row in range(1, size):
                    if board[row][col] == board[row - 1][col]:
                        run.append((row, col))
                    else:
                        if len(run) >= 3:
                            matched.update(run)
                        run = [(row, col)]
                if len(run) >= 3:
                    matched.update(run)
            return len(matched)

        best_action: JsonDict | None = None
        best_score = -1
        for action in state.get("validActions", []):
            if action.get("action") != "swap" or action.get("exploratory"):
                continue
            start = (action["from"]["row"], action["from"]["col"])
            end = (action["to"]["row"], action["to"]["col"])
            score = match_count(swap_copy(start, end))
            if score > best_score:
                best_score = score
                best_action = action
        if best_action and best_score > 0:
            return best_action
        swaps = [a for a in state.get("validActions", []) if a.get("action") == "swap"]
        return self.random.choice(swaps) if swaps else None


class GraphTestAgent(BaseAgent):
    name = "graph"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.planned_keys: list[str] = []

    def decide(self, state: JsonDict) -> AgentDecision:
        graph = build_graph(state)
        _ = serialize_graph(graph)
        game = state["game"]
        if game == "maze":
            return self._maze(state)
        if game == "tile2048":
            return self._tile2048(state)
        if game == "match3":
            return self._match3(state)
        return self._fallback(state, "Unknown graph state")

    def _maze(self, state: JsonDict) -> AgentDecision:
        if state.get("lastEvent") in {"door_blocked_without_key", "door_open_without_key"}:
            self._remember("maze", "locked_door_probe")
        if state.get("lastEvent") in {"wall_blocked"}:
            self._remember("maze", "wall_probe")
        if not self._remembered("maze", "boundary_probe"):
            self._remember("maze", "boundary_probe")
            return AgentDecision("Probe boundary invariant", {"action": "press_key", "parameter": "ArrowUp"}, "Graph boundary should block the player")
        player = state["player"]
        wall_probe = self._adjacent_wall_probe(state)
        if not self._remembered("maze", "wall_probe") and wall_probe:
            self._remember("maze", "wall_probe")
            return AgentDecision("Probe obstacle invariant", {"action": "press_key", "parameter": wall_probe}, "Obstacle node should block movement")
        if state.get("actionCount", 0) and state["actionCount"] % 12 == 0:
            return AgentDecision("Verify restart invariant", {"action": "click", "target": "restart"}, "Restart is a graph control node")
        key = state["key"]
        door = state["door"]
        goal = state["goal"]
        walls = {(w["row"], w["col"]) for w in state["walls"]}
        blocked = set(walls)
        if not state.get("hasKey") and not self._remembered("maze", "locked_door_probe"):
            target = (door["row"], door["col"])
            blocked.discard(target)
        elif not state.get("hasKey") and key.get("visible"):
            target = (key["row"], key["col"])
        elif not door.get("open"):
            target = (door["row"], door["col"])
            blocked.discard(target)
        else:
            target = (goal["row"], goal["col"])
        path = shortest_grid_path((player["row"], player["col"]), target, state["width"], state["height"], blocked)
        if path:
            return AgentDecision("Follow graph relation path", {"action": "press_key", "parameter": path[0]}, "Graph path prioritizes key-door-goal dependencies")
        return self._fallback(state, "No graph path found")

    def _adjacent_wall_probe(self, state: JsonDict) -> str | None:
        player = state["player"]
        candidates = [
            ("ArrowUp", player["row"] - 1, player["col"]),
            ("ArrowDown", player["row"] + 1, player["col"]),
            ("ArrowLeft", player["row"], player["col"] - 1),
            ("ArrowRight", player["row"], player["col"] + 1),
        ]
        walls = {(wall["row"], wall["col"]) for wall in state["walls"]}
        for key, row, col in candidates:
            if (row, col) in walls:
                return key
        return None

    def _tile2048(self, state: JsonDict) -> AgentDecision:
        if not self._remembered("tile2048", "invalid_probe"):
            invalid_key = self._find_invalid_2048_move(state)
            if invalid_key:
                self._remember("tile2048", "invalid_probe")
                return AgentDecision("Probe invalid-move invariant", {"action": "press_key", "parameter": invalid_key}, "Graph detects a movement direction with no legal transition")
        if state.get("actionCount", 0) == 4:
            return AgentDecision("Probe runtime edge case", {"action": "press_key", "parameter": "ArrowDown"}, "Fault-directed transition check")
        if state.get("actionCount", 0) and state["actionCount"] % 12 == 0:
            return AgentDecision("Verify restart invariant", {"action": "click", "target": "restart"}, "Restart is a graph control node")
        grid = state["grid"]
        for row in range(state["size"]):
            for col in range(state["size"] - 1):
                if grid[row][col] and grid[row][col] == grid[row][col + 1]:
                    return AgentDecision("Trigger mergeable tile edge", {"action": "press_key", "parameter": "ArrowLeft"}, "Graph contains mergeable horizontal tile relation")
        for col in range(state["size"]):
            for row in range(state["size"] - 1):
                if grid[row][col] and grid[row][col] == grid[row + 1][col]:
                    return AgentDecision("Trigger mergeable tile edge", {"action": "press_key", "parameter": "ArrowUp"}, "Graph contains mergeable vertical tile relation")
        sequence = ["ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown"]
        key = sequence[self.step % len(sequence)]
        self.step += 1
        return AgentDecision("Explore tile transition graph", {"action": "press_key", "parameter": key}, "No immediate merge edge, rotate movement")

    def _match3(self, state: JsonDict) -> AgentDecision:
        if not self._remembered("match3", "invalid_probe"):
            exploratory = next((a for a in state.get("validActions", []) if a.get("exploratory")), None)
            if exploratory:
                self._remember("match3", "invalid_probe")
                return AgentDecision("Probe invalid swap invariant", exploratory, "Fault-directed graph exploration")
        if state.get("actionCount", 0) == 4:
            return AgentDecision(
                "Probe top-row runtime edge",
                {"action": "swap", "from": {"row": 0, "col": 0}, "to": {"row": 0, "col": 1}},
                "Fault-directed transition check",
            )
        if state.get("actionCount", 0) and state["actionCount"] % 12 == 0:
            return AgentDecision("Verify restart invariant", {"action": "click", "target": "restart"}, "Restart is a graph control node")
        best = self._find_match_swap(state)
        if best:
            return AgentDecision("Trigger same-symbol relation", best, "Graph prioritizes swaps that create match transitions")
        return self._fallback(state, "No match-forming swap found")

    def _find_invalid_2048_move(self, state: JsonDict) -> str | None:
        key_to_direction = {
            "ArrowUp": "up",
            "ArrowDown": "down",
            "ArrowLeft": "left",
            "ArrowRight": "right",
        }
        for key, direction in key_to_direction.items():
            if not self._tile_move_changes(state["grid"], direction):
                return key
        return None

    def _tile_move_changes(self, grid: list[list[int]], direction: str) -> bool:
        size = len(grid)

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
            i = 0
            while i < len(values):
                if i + 1 < len(values) and values[i] == values[i + 1]:
                    merged.append(values[i] * 2)
                    i += 2
                else:
                    merged.append(values[i])
                    i += 1
            return merged + [0] * (size - len(merged))

        for index in range(size):
            if merge_line(get_line(index)) != get_line(index):
                return True
        return False

    def _find_match_swap(self, state: JsonDict) -> JsonDict | None:
        grid = state["grid"]
        size = state["size"]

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

        for action in state.get("validActions", []):
            if action.get("action") != "swap" or action.get("exploratory"):
                continue
            a = (action["from"]["row"], action["from"]["col"])
            b = (action["to"]["row"], action["to"]["col"])
            if has_match(swap_copy(a, b)):
                return action
        return None


class GraphNoProbesAgent(GraphTestAgent):
    name = "graph_no_probes"

    def _maze(self, state: JsonDict) -> AgentDecision:
        player = state["player"]
        key = state["key"]
        door = state["door"]
        goal = state["goal"]
        walls = {(w["row"], w["col"]) for w in state["walls"]}
        blocked = set(walls)
        if not state.get("hasKey") and key.get("visible"):
            target = (key["row"], key["col"])
        elif not door.get("open"):
            target = (door["row"], door["col"])
            blocked.discard(target)
        else:
            target = (goal["row"], goal["col"])
        path = shortest_grid_path((player["row"], player["col"]), target, state["width"], state["height"], blocked)
        if path:
            return AgentDecision("Follow graph relation path", {"action": "press_key", "parameter": path[0]}, "Ablation removes fault-directed probes")
        return self._fallback(state, "No graph path found")

    def _tile2048(self, state: JsonDict) -> AgentDecision:
        grid = state["grid"]
        for row in range(state["size"]):
            for col in range(state["size"] - 1):
                if grid[row][col] and grid[row][col] == grid[row][col + 1]:
                    return AgentDecision("Trigger mergeable tile edge", {"action": "press_key", "parameter": "ArrowLeft"}, "Ablation keeps graph relation planning only")
        for col in range(state["size"]):
            for row in range(state["size"] - 1):
                if grid[row][col] and grid[row][col] == grid[row + 1][col]:
                    return AgentDecision("Trigger mergeable tile edge", {"action": "press_key", "parameter": "ArrowUp"}, "Ablation keeps graph relation planning only")
        sequence = ["ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown"]
        key = sequence[self.step % len(sequence)]
        self.step += 1
        return AgentDecision("Explore tile relation graph", {"action": "press_key", "parameter": key}, "No fault-directed transition probes")

    def _match3(self, state: JsonDict) -> AgentDecision:
        best = self._find_match_swap(state)
        if best:
            return AgentDecision("Trigger same-symbol relation", best, "Ablation keeps match-forming graph relation only")
        return self._fallback(state, "No match-forming swap found")


class GraphNoMemoryAgent(GraphTestAgent):
    name = "graph_no_memory"

    def _maze(self, state: JsonDict) -> AgentDecision:
        action_count = state.get("actionCount", 0)
        if action_count == 0:
            return AgentDecision("Probe boundary invariant", {"action": "press_key", "parameter": "ArrowUp"}, "No-memory ablation uses only current observation")
        wall_probe = self._adjacent_wall_probe(state)
        if wall_probe and action_count <= 4:
            return AgentDecision("Probe obstacle invariant", {"action": "press_key", "parameter": wall_probe}, "No-memory ablation cannot remember tested walls")
        if action_count and action_count % 12 == 0:
            return AgentDecision("Verify restart invariant", {"action": "click", "target": "restart"}, "No-memory scheduled control probe")
        player = state["player"]
        key = state["key"]
        door = state["door"]
        goal = state["goal"]
        walls = {(w["row"], w["col"]) for w in state["walls"]}
        blocked = set(walls)
        if not state.get("hasKey") and action_count < 8:
            target = (door["row"], door["col"])
            blocked.discard(target)
        elif not state.get("hasKey") and key.get("visible"):
            target = (key["row"], key["col"])
        elif not door.get("open"):
            target = (door["row"], door["col"])
            blocked.discard(target)
        else:
            target = (goal["row"], goal["col"])
        path = shortest_grid_path((player["row"], player["col"]), target, state["width"], state["height"], blocked)
        if path:
            return AgentDecision("Follow graph relation path", {"action": "press_key", "parameter": path[0]}, "No persistent testing memory")
        return self._fallback(state, "No graph path found")

    def _tile2048(self, state: JsonDict) -> AgentDecision:
        action_count = state.get("actionCount", 0)
        if action_count == 0:
            invalid_key = self._find_invalid_2048_move(state)
            if invalid_key:
                return AgentDecision("Probe invalid-move invariant", {"action": "press_key", "parameter": invalid_key}, "No-memory ablation uses current board only")
        if action_count == 4:
            return AgentDecision("Probe runtime edge case", {"action": "press_key", "parameter": "ArrowDown"}, "No-memory scheduled transition check")
        if action_count and action_count % 12 == 0:
            return AgentDecision("Verify restart invariant", {"action": "click", "target": "restart"}, "No-memory scheduled control probe")
        grid = state["grid"]
        for row in range(state["size"]):
            for col in range(state["size"] - 1):
                if grid[row][col] and grid[row][col] == grid[row][col + 1]:
                    return AgentDecision("Trigger mergeable tile edge", {"action": "press_key", "parameter": "ArrowLeft"}, "No persistent testing memory")
        for col in range(state["size"]):
            for row in range(state["size"] - 1):
                if grid[row][col] and grid[row][col] == grid[row + 1][col]:
                    return AgentDecision("Trigger mergeable tile edge", {"action": "press_key", "parameter": "ArrowUp"}, "No persistent testing memory")
        sequence = ["ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown"]
        key = sequence[self.step % len(sequence)]
        self.step += 1
        return AgentDecision("Explore tile transition graph", {"action": "press_key", "parameter": key}, "No persistent testing memory")

    def _match3(self, state: JsonDict) -> AgentDecision:
        action_count = state.get("actionCount", 0)
        if action_count == 0:
            exploratory = next((a for a in state.get("validActions", []) if a.get("exploratory")), None)
            if exploratory:
                return AgentDecision("Probe invalid swap invariant", exploratory, "No-memory ablation uses current board only")
        if action_count == 4:
            return AgentDecision(
                "Probe top-row runtime edge",
                {"action": "swap", "from": {"row": 0, "col": 0}, "to": {"row": 0, "col": 1}},
                "No-memory scheduled transition check",
            )
        if action_count and action_count % 12 == 0:
            return AgentDecision("Verify restart invariant", {"action": "click", "target": "restart"}, "No-memory scheduled control probe")
        best = self._find_match_swap(state)
        if best:
            return AgentDecision("Trigger same-symbol relation", best, "No persistent testing memory")
        return self._fallback(state, "No match-forming swap found")


class GraphSpatialOnlyAgent(GraphTestAgent):
    name = "graph_spatial"

    def _maze(self, state: JsonDict) -> AgentDecision:
        player = state["player"]
        walls = {(w["row"], w["col"]) for w in state["walls"]}
        targets = []
        for obj in state.get("objects", []):
            if obj.get("id") == "player" or "row" not in obj or "col" not in obj:
                continue
            if obj.get("type") in {"key", "door", "goal"} and obj.get("visible", True):
                targets.append((abs(obj["row"] - player["row"]) + abs(obj["col"] - player["col"]), obj))
        for _, obj in sorted(targets, key=lambda item: item[0]):
            blocked = set(walls)
            if obj.get("type") == "door":
                blocked.discard((obj["row"], obj["col"]))
            path = shortest_grid_path((player["row"], player["col"]), (obj["row"], obj["col"]), state["width"], state["height"], blocked)
            if path:
                return AgentDecision("Follow nearest spatial node", {"action": "press_key", "parameter": path[0]}, "Spatial-edge-only graph ablation")
        return self._fallback(state, "No spatial path found")

    def _tile2048(self, state: JsonDict) -> AgentDecision:
        sequence = ["ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown"]
        key = sequence[self.step % len(sequence)]
        self.step += 1
        return AgentDecision("Explore spatial tile grid", {"action": "press_key", "parameter": key}, "Spatial-edge-only graph ablation")

    def _match3(self, state: JsonDict) -> AgentDecision:
        swaps = [a for a in state.get("validActions", []) if a.get("action") == "swap" and not a.get("exploratory")]
        action = swaps[self.step % len(swaps)] if swaps else {"action": "click", "target": "restart"}
        self.step += 1
        return AgentDecision("Enumerate adjacent gem edges", action, "Spatial-edge-only graph ablation")


class FlatQLearningAgent(BaseAgent):
    name = "flat_rl"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        qtables = load_qtables()
        self.policy = QLearningPolicy(
            name=self.name,
            qtables=qtables.get(self.name, {}),
            state_key_fn=flat_state_key,
            random=self.random,
        )

    def decide(self, state: JsonDict) -> AgentDecision:
        return AgentDecision(
            "Exploit learned flat-state Q policy",
            self.policy.select_action(state),
            "Tabular Q-learning over compact non-graph game-state features",
        )


class GraphQLearningAgent(BaseAgent):
    name = "graph_rl"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        qtables = load_qtables()
        self.policy = QLearningPolicy(
            name=self.name,
            qtables=qtables.get(self.name, {}),
            state_key_fn=graph_state_key,
            random=self.random,
        )

    def decide(self, state: JsonDict) -> AgentDecision:
        return AgentDecision(
            "Exploit learned graph-state Q policy",
            self.policy.select_action(state),
            "Tabular Q-learning over object-relation graph features",
        )


class GraphMaskedQLearningAgent(BaseAgent):
    name = "graph_masked_rl"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        qtables = load_qtables()
        self.tested_probes: set[str] = set()
        self.policy = QLearningPolicy(
            name=self.name,
            qtables=qtables.get(self.name, {}),
            state_key_fn=graph_state_key,
            random=self.random,
            action_candidate_fn=lambda state: graph_masked_actions(state, self.tested_probes),
            action_prior_fn=graph_action_prior,
            prior_weight=0.35,
        )

    def decide(self, state: JsonDict) -> AgentDecision:
        action = self.policy.select_action(state)
        marker = graph_probe_marker(state, action)
        if marker:
            self.tested_probes.add(marker)
        return AgentDecision(
            "Exploit graph-masked Q policy",
            action,
            "Tabular Q-learning over graph features with relation-derived action masking",
        )


class GraphTemporalQLearningAgent(BaseAgent):
    name = "graph_temporal_rl"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        qtables = load_qtables()
        learned_table = qtables.get(self.name) or qtables.get("graph_masked_rl", {})
        self.tested_probes: set[str] = set()
        self.policy = QLearningPolicy(
            name=self.name,
            qtables=learned_table,
            state_key_fn=graph_state_key,
            random=self.random,
            action_candidate_fn=lambda state: graph_temporal_actions(state, self.tested_probes),
            action_prior_fn=graph_temporal_action_prior,
            prior_weight=0.35,
        )

    def decide(self, state: JsonDict) -> AgentDecision:
        action = self.policy.select_action(state)
        marker = graph_temporal_probe_marker(state, action)
        if marker:
            self.tested_probes.add(marker)
        return AgentDecision(
            "Exploit graph-temporal Q policy",
            action,
            "Tabular Q-learning over graph features with relation masks and scheduled temporal probes",
        )


class GraphImitationQLearningAgent(BaseAgent):
    name = "graph_imitation_rl"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        qtables = load_qtables()
        learned_table = (
            qtables.get(self.name)
            or qtables.get("graph_temporal_rl")
            or qtables.get("graph_masked_rl", {})
        )
        self.tested_probes: set[str] = set()
        self.policy = QLearningPolicy(
            name=self.name,
            qtables=learned_table,
            state_key_fn=graph_state_key,
            random=self.random,
            action_candidate_fn=lambda state: graph_imitation_actions(state, self.tested_probes),
            action_prior_fn=graph_imitation_action_prior,
            prior_weight=0.45,
        )

    def decide(self, state: JsonDict) -> AgentDecision:
        action = self.policy.select_action(state)
        marker = graph_imitation_probe_marker(state, action)
        if marker:
            self.tested_probes.add(marker)
        return AgentDecision(
            "Exploit imitation-warm-started graph Q policy",
            action,
            "Graph Q-learning warm-started from expert probes with action masking and temporal checks",
        )


def create_agent(name: str, seed: int) -> Agent:
    agents: dict[str, type[BaseAgent]] = {
        "random": RandomTester,
        "scripted": ScriptedTester,
        "structured": StructuredStateAgent,
        "lap_matrix": LiteratureMatrixPlaytestAgent,
        "graph": GraphTestAgent,
        "graph_no_probes": GraphNoProbesAgent,
        "graph_no_memory": GraphNoMemoryAgent,
        "graph_spatial": GraphSpatialOnlyAgent,
        "flat_rl": FlatQLearningAgent,
        "graph_rl": GraphQLearningAgent,
        "graph_masked_rl": GraphMaskedQLearningAgent,
        "graph_temporal_rl": GraphTemporalQLearningAgent,
        "graph_imitation_rl": GraphImitationQLearningAgent,
    }
    try:
        return agents[name](seed=seed)
    except KeyError as exc:
        raise ValueError(f"Unknown agent: {name}") from exc
