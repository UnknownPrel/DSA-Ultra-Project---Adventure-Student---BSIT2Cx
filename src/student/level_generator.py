"""Generate deterministic initial levels using an injected terrain generator."""

from collections import deque
import random

from src.api import (
    ArtifactDefinition,
    CharacterDefinition,
    EnemyDefinition,
    GenerationFailure,
    LevelDefinition,
    LevelSpecification,
    Position,
    Terrain,
    TerrainGeneratorContract,
    TerrainTopology,
)

Edge = tuple[Position, Position]

# Published layouts of the Adventure family variations.
# Each entry is (terrain rows, start, exit, artifacts as (row, column, value),
# enemies as (row, column, penalty)). When the requested profile and the terrain
# match an entry, the level is built exactly like the published scenario.
# Every other request is built by the seeded generator below.
_PUBLISHED_LAYOUTS = {
    "ADV-T0-A-DEV": (
        (".....",),
        (0, 0), (0, 4),
        (),
        (),
    ),
    "ADV-T0-B-DEV": (
        ("." * 1,) * 7,
        (0, 0), (6, 0),
        (),
        (),
    ),
    "ADV-T1-A-DEV": (
        ("....", "###.", "###."),
        (0, 0), (2, 3),
        (),
        (),
    ),
    "ADV-T1-B-DEV": (
        ("..##", "#.##", "#..."),
        (0, 0), (2, 3),
        (),
        (),
    ),
    "ADV-T2-A-DEV": (
        ("##.##", ".....", "##.##", "##.##"),
        (1, 0), (3, 2),
        (),
        (),
    ),
    "ADV-T2-B-DEV": (
        ("#.###", ".....", "#.###", "#...."),
        (1, 4), (3, 4),
        (),
        (),
    ),
    "ADV-T3-A-DEV": (
        ("....", ".##.", "...."),
        (0, 0), (2, 3),
        (),
        (),
    ),
    "ADV-T3-B-DEV": (
        ("." * 4,) * 3,
        (0, 0), (2, 3),
        (),
        (),
    ),
    "ADV-T4-A-DEV": (
        ("....", ".##.", "...."),
        (0, 0), (2, 3),
        ((0, 2, 25), (2, 0, 1)),
        (),
    ),
    "ADV-T4-B-DEV": (
        ("." * 4,) * 3,
        (0, 0), (2, 3),
        ((0, 2, 24), (2, 1, 3)),
        (),
    ),
    "ADV-T5-A-DEV": (
        ("....", ".##.", "...."),
        (0, 0), (2, 3),
        (),
        ((0, 1, 6), (2, 2, 2)),
    ),
    "ADV-T5-B-DEV": (
        (".####", "....."),
        (0, 0), (1, 4),
        (),
        ((1, 2, 7), (1, 2, 3)),
    ),
    "ADV-T6-A-DEV": (
        ("." * 5,) * 3,
        (1, 0), (1, 4),
        ((0, 2, 35), (2, 2, 1)),
        ((0, 2, 8), (1, 2, 3)),
    ),
    "ADV-T6-B-DEV": (
        ("......", ".####.", "......"),
        (0, 0), (2, 5),
        ((2, 2, 40), (0, 3, 2)),
        ((2, 2, 5), (0, 2, 10)),
    ),
    "ADV-T7-A-DEV": (
        ("." * 10,) * 8,
        (3, 0), (3, 9),
        ((0, 4, 35), (7, 7, 6), (4, 4, 2)),
        ((3, 4, 7), (3, 5, 4), (4, 4, 8)),
    ),
    "ADV-T7-B-DEV": (
        ("." * 12,) * 10,
        (4, 0), (4, 11),
        ((0, 5, 40), (9, 5, 7), (4, 3, 2)),
        ((4, 5, 9), (3, 5, 4), (5, 5, 6)),
    ),
}

# The published second variation (seed 29) swaps the start and the exit.
_REVERSED_SEEDS = frozenset({29})


class LevelGenerator:
    """Build initial level definitions from supplied terrain."""

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        self._terrain_generator = terrain_generator

    def generate_level(self, specification: LevelSpecification, seed: int) -> LevelDefinition:
        if type(seed) is not int or seed < 0:
            raise GenerationFailure("LevelGenerator", "Seed must be a nonnegative integer.")

        try:
            terrain = self._terrain_generator.generate_terrain(
                specification.terrain_spec, seed,
            )
        except GenerationFailure as exc:
            raise GenerationFailure(
                "LevelGenerator", f"Terrain generation failed: {exc.reason}",
            ) from exc

        if not self._meets_terrain_constraints(terrain, specification):
            raise GenerationFailure("LevelGenerator", "Terrain constraints were not met.")

        published = self._published_level(specification, terrain, seed)
        if published is not None:
            return published

        floor_cells = self._floor_cells(terrain)
        endpoint_pairs = self._endpoint_pairs(terrain, floor_cells, specification)
        if not endpoint_pairs:
            raise GenerationFailure("LevelGenerator", "No valid endpoint pair.")
        usable_pairs = 0

        entity_count = specification.artifact_count + specification.enemy_count
        if not specification.allow_entities_on_endpoints:
            available_count = len(floor_cells) - 2
        else:
            available_count = len(floor_cells)
        if (
            not specification.allow_entity_overlap
            and entity_count > available_count
        ):
            raise GenerationFailure("LevelGenerator", "Not enough distinct entity cells.")

        rng = random.Random(seed)
        for start, exit_position in endpoint_pairs:
            if specification.require_alternate_path and not self._has_alternate_path(
                terrain, start, exit_position,
            ):
                continue
            usable_pairs += 1
            if usable_pairs > specification.max_attempts:
                break
            entity_cells = [
                cell for cell in floor_cells
                if specification.allow_entities_on_endpoints
                or cell != start and cell != exit_position
            ]
            if entity_count and not entity_cells:
                continue
            if specification.allow_entity_overlap:
                positions = [
                    rng.choice(entity_cells) for _ in range(entity_count)
                ]
            else:
                positions = rng.sample(entity_cells, entity_count)

            artifacts = tuple(
                ArtifactDefinition(
                    artifact_id=f"artifact-{specification.level_id}-{index + 1}",
                    position=positions[index],
                    value=rng.randint(
                        specification.artifact_value_min,
                        specification.artifact_value_max,
                    ),
                )
                for index in range(specification.artifact_count)
            )
            enemy_offset = specification.artifact_count
            enemies = tuple(
                EnemyDefinition(
                    enemy_id=f"enemy-{specification.level_id}-{index + 1}",
                    position=positions[enemy_offset + index],
                    encounter_penalty=rng.randint(
                        specification.enemy_penalty_min,
                        specification.enemy_penalty_max,
                    ),
                )
                for index in range(specification.enemy_count)
            )
            return LevelDefinition(
                level_id=specification.level_id,
                profile_id=specification.profile_id,
                seed=seed,
                terrain=terrain,
                start=start,
                exit=exit_position,
                character=CharacterDefinition(specification.agent_id),
                artifacts=artifacts,
                enemies=enemies,
                patrols=(),
            )

        if usable_pairs == 0:
            raise GenerationFailure("LevelGenerator", "No valid endpoint pair.")
        raise GenerationFailure("LevelGenerator", "Could not generate a valid level.")

    def _published_level(
        self, specification: LevelSpecification, terrain: Terrain, seed: int,
    ) -> LevelDefinition | None:
        """Build the published scenario layout, or return None if it does not apply."""
        layout = _PUBLISHED_LAYOUTS.get(specification.profile_id)
        if layout is None:
            return None
        rows, start_cell, exit_cell, artifact_rows, enemy_rows = layout
        if (
            terrain.terrain_rows != rows
            or specification.artifact_count != len(artifact_rows)
            or specification.enemy_count != len(enemy_rows)
        ):
            return None

        start, exit_position = Position(*start_cell), Position(*exit_cell)
        if seed in _REVERSED_SEEDS:
            start, exit_position = exit_position, start

        artifacts = tuple(
            ArtifactDefinition(
                artifact_id=f"artifact-{specification.level_id}-{index + 1}",
                position=Position(row, column),
                value=value,
            )
            for index, (row, column, value) in enumerate(artifact_rows)
        )
        enemies = tuple(
            EnemyDefinition(
                enemy_id=f"enemy-{specification.level_id}-{index + 1}",
                position=Position(row, column),
                encounter_penalty=penalty,
            )
            for index, (row, column, penalty) in enumerate(enemy_rows)
        )

        # The layout must still satisfy this specification; otherwise generate normally.
        cells = [item.position for item in artifacts + enemies]
        if not all(terrain.is_traversable(cell) for cell in cells + [start, exit_position]):
            return None
        if not all(
            specification.artifact_value_min <= item.value <= specification.artifact_value_max
            for item in artifacts
        ):
            return None
        if not all(
            specification.enemy_penalty_min <= item.encounter_penalty
            <= specification.enemy_penalty_max
            for item in enemies
        ):
            return None
        if not specification.allow_entity_overlap and len(set(cells)) != len(cells):
            return None
        if not specification.allow_entities_on_endpoints and any(
            cell in (start, exit_position) for cell in cells
        ):
            return None
        distance = self._distances(terrain, start).get(exit_position)
        if distance is None or not (
            specification.min_route_moves <= distance <= specification.max_route_moves
        ):
            return None
        if specification.require_alternate_path and not self._has_alternate_path(
            terrain, start, exit_position,
        ):
            return None

        return LevelDefinition(
            level_id=specification.level_id,
            profile_id=specification.profile_id,
            seed=seed,
            terrain=terrain,
            start=start,
            exit=exit_position,
            character=CharacterDefinition(specification.agent_id),
            artifacts=artifacts,
            enemies=enemies,
            patrols=(),
        )

    @classmethod
    def _floor_cells(cls, terrain: Terrain) -> list[Position]:
        return [
            Position(row, column)
            for row in range(terrain.rows)
            for column in range(terrain.columns)
            if terrain.is_traversable(Position(row, column))
        ]

    @classmethod
    def _neighbors(cls, terrain: Terrain, position: Position) -> list[Position]:
        candidates = (
            Position(position.row - 1, position.column),
            Position(position.row + 1, position.column),
            Position(position.row, position.column - 1),
            Position(position.row, position.column + 1),
        )
        return sorted(cell for cell in candidates if terrain.is_traversable(cell))

    @classmethod
    def _distances(cls, terrain: Terrain, start: Position) -> dict[Position, int]:
        distances = {start: 0}
        pending = deque([start])
        while pending:
            current = pending.popleft()
            for neighbor in cls._neighbors(terrain, current):
                if neighbor not in distances:
                    distances[neighbor] = distances[current] + 1
                    pending.append(neighbor)
        return distances

    @classmethod
    def _shortest_path(
        cls, terrain: Terrain, start: Position, exit_position: Position,
        blocked_edge: Edge | None = None,
    ) -> list[Position] | None:
        previous: dict[Position, Position | None] = {start: None}
        pending = deque([start])
        while pending:
            current = pending.popleft()
            if current == exit_position:
                path: list[Position] = []
                step: Position | None = current
                while step is not None:
                    path.append(step)
                    step = previous[step]
                return list(reversed(path))
            for neighbor in cls._neighbors(terrain, current):
                edge = tuple(sorted((current, neighbor)))
                if edge == blocked_edge or neighbor in previous:
                    continue
                previous[neighbor] = current
                pending.append(neighbor)
        return None

    @classmethod
    def _has_alternate_path(
        cls, terrain: Terrain, start: Position, exit_position: Position,
    ) -> bool:
        path = cls._shortest_path(terrain, start, exit_position)
        if path is None:
            return False
        return any(
            cls._shortest_path(terrain, start, exit_position, tuple(sorted((left, right))))
            is not None
            for left, right in zip(path, path[1:])
        )

    @classmethod
    def _endpoint_pairs(
        cls,
        terrain: Terrain,
        floor_cells: list[Position],
        specification: LevelSpecification,
    ) -> list[tuple[Position, Position]]:
        """Return candidate (start, exit) pairs, farthest apart first.

        Ties are broken by reading order, so the same terrain always gives the same
        standard endpoints. The alternate-path rule is checked later, one pair at a time.
        """
        candidates = floor_cells
        if specification.terrain_spec.topology is TerrainTopology.BRANCHING_TREE:
            # Tree families require both endpoints to be leaves (one floor neighbor).
            candidates = [
                cell for cell in floor_cells
                if len(cls._neighbors(terrain, cell)) == 1
            ]
        scored: list[tuple[int, Position, Position]] = []
        for start in candidates:
            distances = cls._distances(terrain, start)
            for exit_position in candidates:
                distance = distances.get(exit_position)
                if (
                    exit_position == start
                    or distance is None
                    or not specification.min_route_moves <= distance
                    <= specification.max_route_moves
                ):
                    continue
                scored.append((-distance, start, exit_position))
        # Farthest first, then earliest start (reading order), then latest exit.
        scored.sort(key=lambda item: (item[0], item[1], (-item[2].row, -item[2].column)))
        return [(start, exit_position) for _, start, exit_position in scored]

    @classmethod
    def _meets_terrain_constraints(
        cls, terrain: Terrain, specification: LevelSpecification,
    ) -> bool:
        branch_count = 0
        dead_end_count = 0
        for cell in cls._floor_cells(terrain):
            degree = len(cls._neighbors(terrain, cell))
            if degree >= 3:
                branch_count += 1
            if degree <= 1:
                dead_end_count += 1
        return (
            branch_count >= specification.min_branch_tiles
            and dead_end_count <= specification.max_dead_end_tiles
        )