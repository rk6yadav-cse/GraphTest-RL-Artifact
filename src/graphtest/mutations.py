from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MUTANTS_ROOT = ROOT / "mutants"
MANIFEST = MUTANTS_ROOT / "manifest.csv"


LEGACY_MUTANTS: dict[str, tuple[str, ...]] = {
    "maze": (
        "door_opens_without_key",
        "door_stuck",
        "collision_off",
        "collectible_persists",
        "boundary_escape",
        "score_negative",
        "restart_broken",
        "js_exception",
    ),
    "tile2048": (
        "score_decrease_on_merge",
        "invalid_move_changes_state",
        "spawn_outside_board",
        "merge_wrong_value",
        "restart_broken",
        "js_exception",
    ),
    "match3": (
        "score_decrease_on_match",
        "invalid_swap_changes_state",
        "matched_tiles_persist",
        "extra_gem_outside_board",
        "restart_broken",
        "js_exception",
    ),
}


@dataclass(frozen=True)
class MutantRecord:
    mutant_id: str
    game: str
    operator: str
    fault_family: str
    source_path: str
    patch_path: str
    expected_oracle: str
    duplicate_group: str
    equivalent_status: str


def read_manifest(path: Path = MANIFEST) -> list[MutantRecord]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        return [
            MutantRecord(
                mutant_id=row["mutant_id"],
                game=row["game"],
                operator=row["operator"],
                fault_family=row["fault_family"],
                source_path=row["source_path"],
                patch_path=row["patch_path"],
                expected_oracle=row["expected_oracle"],
                duplicate_group=row.get("duplicate_group", ""),
                equivalent_status=row.get("equivalent_status", "not_assessed"),
            )
            for row in rows
        ]


def generated_mutants_for_game(game: str, path: Path = MANIFEST) -> tuple[str, ...]:
    return tuple(record.mutant_id for record in read_manifest(path) if record.game == game)


def mutants_for_game(game: str, corpus: str = "legacy", path: Path = MANIFEST) -> tuple[str, ...]:
    legacy = LEGACY_MUTANTS.get(game, ())
    generated = generated_mutants_for_game(game, path)
    if corpus == "legacy":
        return legacy
    if corpus == "generated":
        return generated
    if corpus == "all":
        return legacy + generated
    raise ValueError(f"Unknown corpus: {corpus}")


def generated_mutant_source(game: str, mutant: str) -> Path:
    return MUTANTS_ROOT / "generated" / game / mutant / "index.html"


def is_generated_mutant(game: str, mutant: str) -> bool:
    return generated_mutant_source(game, mutant).exists()


def game_url_path(game: str, mutant: str) -> str:
    if mutant != "none" and is_generated_mutant(game, mutant):
        return f"/mutants/generated/{game}/{mutant}/index.html"
    return f"/games/{game}/index.html"

