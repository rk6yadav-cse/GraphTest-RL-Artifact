from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GameSpec:
    name: str
    path: str
    mutants: tuple[str, ...]


GAMES: tuple[GameSpec, ...] = (
    GameSpec(
        name="maze",
        path="games/maze/index.html",
        mutants=(
            "door_opens_without_key",
            "door_stuck",
            "collision_off",
            "collectible_persists",
            "boundary_escape",
            "score_negative",
            "restart_broken",
            "js_exception",
        ),
    ),
    GameSpec(
        name="tile2048",
        path="games/tile2048/index.html",
        mutants=(
            "score_decrease_on_merge",
            "invalid_move_changes_state",
            "spawn_outside_board",
            "merge_wrong_value",
            "restart_broken",
            "js_exception",
        ),
    ),
    GameSpec(
        name="match3",
        path="games/match3/index.html",
        mutants=(
            "score_decrease_on_match",
            "invalid_swap_changes_state",
            "matched_tiles_persist",
            "extra_gem_outside_board",
            "restart_broken",
            "js_exception",
        ),
    ),
)


AGENTS = (
    "random",
    "scripted",
    "structured",
    "lap_matrix",
    "graph",
    "graph_no_probes",
    "graph_no_memory",
    "graph_spatial",
    "flat_rl",
    "graph_rl",
    "graph_masked_rl",
    "graph_temporal_rl",
    "graph_imitation_rl",
)
