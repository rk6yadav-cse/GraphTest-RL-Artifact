from __future__ import annotations

import argparse
import csv
import difflib
import shutil
from dataclasses import dataclass
from pathlib import Path

from .mutations import MANIFEST, MUTANTS_ROOT, ROOT


@dataclass(frozen=True)
class Recipe:
    name: str
    operator: str
    fault_family: str
    expected_oracle: str
    search: str
    replace_template: str
    replace_all: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate reviewer-scale JavaScript mutant corpus.")
    parser.add_argument("--per-game", type=int, default=100, help="Number of generated mutants per game.")
    parser.add_argument("--clean", action="store_true", help="Remove previous generated mutants before writing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.clean:
        shutil.rmtree(MUTANTS_ROOT / "generated", ignore_errors=True)
        shutil.rmtree(MUTANTS_ROOT / "patches", ignore_errors=True)
    rows: list[dict[str, str]] = []
    for game, recipes in recipe_catalog().items():
        source_path = ROOT / "games" / game / "index.html"
        source = source_path.read_text(encoding="utf-8")
        for index in range(1, args.per_game + 1):
            recipe = recipes[(index - 1) % len(recipes)]
            variant = 1 + (index - 1) // len(recipes)
            mutant_id = f"{game}_m{index:03d}_{recipe.name}"
            mutated = apply_recipe(source, recipe, variant)
            out_path = MUTANTS_ROOT / "generated" / game / mutant_id / "index.html"
            patch_path = MUTANTS_ROOT / "patches" / game / f"{mutant_id}.patch"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            patch_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(mutated, encoding="utf-8")
            patch_path.write_text(make_patch(source_path, source, out_path, mutated), encoding="utf-8")
            rows.append(
                {
                    "mutant_id": mutant_id,
                    "game": game,
                    "operator": recipe.operator,
                    "fault_family": recipe.fault_family,
                    "variant": str(variant),
                    "source_path": relative(out_path),
                    "patch_path": relative(patch_path),
                    "expected_oracle": recipe.expected_oracle,
                    "duplicate_group": f"{game}:{recipe.fault_family}",
                    "equivalent_status": "not_assessed",
                    "status": "generated",
                }
            )
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "mutant_id",
            "game",
            "operator",
            "fault_family",
            "variant",
            "source_path",
            "patch_path",
            "expected_oracle",
            "duplicate_group",
            "equivalent_status",
            "status",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {MANIFEST}")
    print(f"Generated {len(rows)} mutants ({args.per_game} per game).")


def apply_recipe(source: str, recipe: Recipe, variant: int) -> str:
    replacement = recipe.replace_template
    values = {
        "variant": str(variant),
        "threshold": str(1 + (variant % 5)),
        "score_delta": str(1 + (variant % 9)),
        "negative_score": str(1 + (variant % 12)),
        "key": ("ArrowDown", "ArrowRight", "ArrowLeft", "ArrowUp")[variant % 4],
        "direction": ("down", "right", "left", "up")[variant % 4],
        "row": str(variant % 3),
        "invalid_value": str(3 + (2 * (variant % 5))),
    }
    for key, value in values.items():
        replacement = replacement.replace("{" + key + "}", value)
    count = source.count(recipe.search)
    if count == 0:
        raise ValueError(f"Search text not found for recipe {recipe.name}: {recipe.search!r}")
    if recipe.replace_all:
        return source.replace(recipe.search, replacement)
    return source.replace(recipe.search, replacement, 1)


def make_patch(source_path: Path, source: str, out_path: Path, mutated: str) -> str:
    return "".join(
        difflib.unified_diff(
            source.splitlines(keepends=True),
            mutated.splitlines(keepends=True),
            fromfile=relative(source_path),
            tofile=relative(out_path),
        )
    )


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def recipe_catalog() -> dict[str, list[Recipe]]:
    return {
        "maze": [
            Recipe(
                "boundary_condition_negation",
                "conditional_boundary_negation",
                "boundary_escape",
                "object_outside_board",
                "if (!inBounds(next)) {",
                "if (false && !inBounds(next)) {",
            ),
            Recipe(
                "wall_collision_condition_negation",
                "conditional_collision_negation",
                "collision_off",
                "collision_not_detected",
                "if (isWall(next)) {",
                "if (false && isWall(next)) {",
            ),
            Recipe(
                "door_guard_condition_negation",
                "conditional_guard_negation",
                "door_opens_without_key",
                "door_open_without_key",
                "if (!state.hasKey) {",
                "if (false && !state.hasKey) {",
            ),
            Recipe(
                "door_stuck_boolean_replacement",
                "boolean_condition_replacement",
                "door_stuck",
                "door_failed_with_key",
                'if (mutant === "door_stuck") {',
                "if (true) {",
            ),
            Recipe(
                "collectible_persistence_boolean_replacement",
                "boolean_condition_replacement",
                "collectible_persists",
                "collectible_not_removed",
                'if (mutant !== "collectible_persists") {',
                "if (false) {",
            ),
            Recipe(
                "reward_sign_replacement",
                "arithmetic_sign_replacement",
                "score_negative",
                "negative_score",
                'state.score += mutant === "score_negative" ? -5 : 10;',
                "state.score += -{negative_score};",
            ),
            Recipe(
                "restart_guard_boolean_replacement",
                "boolean_condition_replacement",
                "restart_broken",
                "restart_not_reset",
                'if (mutant === "restart_broken") {',
                "if (true) {",
            ),
            Recipe(
                "runtime_exception_trigger_generalization",
                "conditional_threshold_replacement",
                "js_exception",
                "runtime_error",
                'if (mutant === "js_exception" && state.actionCount >= 3 && parameter === "ArrowDown") {',
                'if (state.actionCount >= {threshold} && parameter === "{key}") {',
            ),
            Recipe(
                "key_collection_assignment_replacement",
                "boolean_assignment_replacement",
                "key_not_collected",
                "survived_or_door_failed_with_key",
                "state.hasKey = true;",
                "state.hasKey = false;",
            ),
            Recipe(
                "goal_status_assignment_replacement",
                "string_assignment_replacement",
                "goal_status_missing",
                "survived_or_status_invariant",
                'state.status = "won";',
                'state.status = "playing";',
            ),
        ],
        "tile2048": [
            Recipe(
                "merge_score_sign_replacement",
                "arithmetic_sign_replacement",
                "score_decrease_on_merge",
                "score_decreased_after_reward",
                'state.score += mutant === "score_decrease_on_merge" ? -gained : gained;',
                "state.score += -Math.max(gained, {negative_score});",
            ),
            Recipe(
                "invalid_move_side_effect_boolean_replacement",
                "boolean_condition_replacement",
                "invalid_move_changes_state",
                "invalid_action_changed_state",
                'if (mutant === "invalid_move_changes_state") {',
                "if (true) {",
            ),
            Recipe(
                "outside_spawn_condition_replacement",
                "conditional_threshold_replacement",
                "spawn_outside_board",
                "object_outside_board",
                'if (mutant === "spawn_outside_board" && state.actionCount >= 2) {',
                "if (state.actionCount >= {threshold}) {",
            ),
            Recipe(
                "merge_value_arithmetic_replacement",
                "arithmetic_operator_replacement",
                "merge_wrong_value",
                "invalid_tile_value",
                'if (mutant === "merge_wrong_value") {\n          nextValue = values[i] + 1;\n        }',
                "if (true) {\n          nextValue = values[i] + {invalid_value};\n        }",
            ),
            Recipe(
                "restart_guard_boolean_replacement",
                "boolean_condition_replacement",
                "restart_broken",
                "restart_not_reset",
                'if (mutant === "restart_broken") {',
                "if (true) {",
            ),
            Recipe(
                "runtime_exception_trigger_generalization",
                "conditional_threshold_replacement",
                "js_exception",
                "runtime_error",
                'if (mutant === "js_exception" && state.actionCount >= 3 && direction === "down") {',
                'if (state.actionCount >= {threshold} && direction === "{direction}") {',
            ),
            Recipe(
                "game_over_guard_negation",
                "conditional_guard_negation",
                "game_over_missing",
                "survived_or_status_invariant",
                'if (mutant !== "game_over_missing") {',
                "if (false) {",
            ),
            Recipe(
                "spawn_value_constant_replacement",
                "numeric_constant_replacement",
                "invalid_spawn_value",
                "invalid_tile_value",
                "state.grid[row][col] = value;",
                "state.grid[row][col] = {invalid_value};",
            ),
            Recipe(
                "score_update_omission",
                "statement_replacement",
                "score_update_omitted",
                "survived_or_score_invariant",
                'state.score += mutant === "score_decrease_on_merge" ? -gained : gained;',
                "state.score += 0;",
            ),
            Recipe(
                "merge_change_flag_replacement",
                "boolean_assignment_replacement",
                "merge_change_flag_missing",
                "survived_or_invalid_transition",
                "changed = true;",
                "changed = false;",
            ),
        ],
        "match3": [
            Recipe(
                "match_score_sign_replacement",
                "arithmetic_sign_replacement",
                "score_decrease_on_match",
                "score_decreased_after_reward",
                'state.score += mutant === "score_decrease_on_match" ? -gained : gained;',
                "state.score += -Math.max(gained, {negative_score});",
            ),
            Recipe(
                "invalid_swap_side_effect_boolean_replacement",
                "boolean_condition_replacement",
                "invalid_swap_changes_state",
                "invalid_action_changed_state",
                'if (mutant === "invalid_swap_changes_state") {',
                "if (true) {",
            ),
            Recipe(
                "matched_tile_refill_omission",
                "statement_replacement",
                "matched_tiles_persist",
                "matched_tiles_not_removed",
                'if (mutant === "matched_tiles_persist") continue;',
                "if (true) continue;",
            ),
            Recipe(
                "outside_gem_condition_replacement",
                "conditional_threshold_replacement",
                "extra_gem_outside_board",
                "object_outside_board",
                'if (mutant === "extra_gem_outside_board" && state.actionCount >= 1) {',
                "if (state.actionCount >= {threshold}) {",
            ),
            Recipe(
                "restart_guard_boolean_replacement",
                "boolean_condition_replacement",
                "restart_broken",
                "restart_not_reset",
                'if (mutant === "restart_broken") {',
                "if (true) {",
            ),
            Recipe(
                "runtime_exception_trigger_generalization",
                "conditional_threshold_replacement",
                "js_exception",
                "runtime_error",
                'if (mutant === "js_exception" && state.actionCount >= 3 && a.row === 0) {',
                "if (state.actionCount >= {threshold} && a.row === {row}) {",
            ),
            Recipe(
                "adjacency_predicate_replacement",
                "relational_operator_replacement",
                "non_adjacent_swap_allowed",
                "invalid_action_changed_state",
                "function adjacent(a, b) { return Math.abs(a.row - b.row) + Math.abs(a.col - b.col) === 1; }",
                "function adjacent(a, b) { return true; }",
            ),
            Recipe(
                "match_threshold_replacement",
                "relational_operator_replacement",
                "match_threshold_changed",
                "survived_or_score_invariant",
                "if (run.length >= 3)",
                "if (run.length >= 4)",
                replace_all=True,
            ),
            Recipe(
                "refill_guard_condition_negation",
                "conditional_guard_negation",
                "refill_same_value",
                "survived_or_matched_tiles_not_removed",
                "if (nextValue === oldValue) {",
                "if (false && nextValue === oldValue) {",
            ),
            Recipe(
                "score_update_omission",
                "statement_replacement",
                "score_update_omitted",
                "survived_or_score_invariant",
                'state.score += mutant === "score_decrease_on_match" ? -gained : gained;',
                "state.score += 0;",
            ),
        ],
    }


if __name__ == "__main__":
    main()
