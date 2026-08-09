from __future__ import annotations

from typing import Iterable

from .models import JsonDict


def evaluate_oracles(
    state: JsonDict,
    previous_state: JsonDict | None,
    runtime_errors: Iterable[str],
    last_action: JsonDict | None,
) -> list[str]:
    failures: list[str] = []
    if list(runtime_errors):
        failures.append("runtime_error")
    failures.extend(_common_invariants(state, previous_state, last_action))
    game = state.get("game")
    if game == "maze":
        failures.extend(_maze_invariants(state, previous_state, last_action))
    elif game == "tile2048":
        failures.extend(_tile_invariants(state, previous_state, last_action))
    elif game == "match3":
        failures.extend(_match3_invariants(state, previous_state, last_action))
    return sorted(set(failures))


def _common_invariants(state: JsonDict, previous_state: JsonDict | None, last_action: JsonDict | None) -> list[str]:
    failures: list[str] = []
    if state.get("score", 0) < 0:
        failures.append("negative_score")
    if state.get("lastInvalidChangedState"):
        failures.append("invalid_action_changed_state")
    if previous_state and last_action and last_action.get("action") == "click" and last_action.get("target") == "restart":
        if state.get("lastEvent") == "restart_broken":
            failures.append("restart_not_reset")
        elif state.get("score", 0) != 0:
            failures.append("restart_not_reset")
    for obj in state.get("objects", []):
        if obj.get("type") in {"tile", "gem", "player"} and "row" in obj and "col" in obj:
            rows = state.get("height", state.get("size"))
            cols = state.get("width", state.get("size"))
            if rows is not None and cols is not None:
                if obj["row"] < 0 or obj["row"] >= rows or obj["col"] < 0 or obj["col"] >= cols:
                    failures.append("object_outside_board")
    return failures


def _maze_invariants(state: JsonDict, previous_state: JsonDict | None, last_action: JsonDict | None) -> list[str]:
    failures: list[str] = []
    player = state.get("player", {})
    if state.get("door", {}).get("open") and not state.get("hasKey"):
        failures.append("door_open_without_key")
    for wall in state.get("walls", []):
        if wall.get("row") == player.get("row") and wall.get("col") == player.get("col"):
            failures.append("collision_not_detected")
    if state.get("hasKey") and state.get("key", {}).get("visible"):
        failures.append("collectible_not_removed")
    if state.get("lastEvent") == "door_blocked_with_key":
        failures.append("door_failed_with_key")
    return failures


def _tile_invariants(state: JsonDict, previous_state: JsonDict | None, last_action: JsonDict | None) -> list[str]:
    failures: list[str] = []
    for row in state.get("grid", []):
        for value in row:
            if value and (value < 0 or value & (value - 1)):
                failures.append("invalid_tile_value")
    if previous_state and state.get("lastMerge") and state.get("score", 0) < previous_state.get("score", 0):
        failures.append("score_decreased_after_reward")
    return failures


def _match3_invariants(state: JsonDict, previous_state: JsonDict | None, last_action: JsonDict | None) -> list[str]:
    failures: list[str] = []
    if previous_state and state.get("lastEvent") == "match_cleared" and state.get("score", 0) < previous_state.get("score", 0):
        failures.append("score_decreased_after_reward")
    if state.get("lastEvent") == "match_cleared" and _cleared_cells_persisted(state):
        failures.append("matched_tiles_not_removed")
    return failures


def _cleared_cells_persisted(state: JsonDict) -> bool:
    grid = state.get("grid", [])
    persisted = 0
    for cell in state.get("lastMatchedCells", []):
        row = cell.get("row")
        col = cell.get("col")
        if row is None or col is None:
            continue
        if row < len(grid) and col < len(grid[row]) and grid[row][col] == cell.get("value"):
            persisted += 1
    if persisted >= 3:
        return True
    return False
