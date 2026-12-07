"""Generate deterministic terrain maps from a size, tile-count range, and topology."""

import random

from src.api import GenerationFailure, Terrain, TerrainGenerationSpec, TerrainTopology

Cell = tuple[int, int]


class TerrainGenerator:
    """Create terrain without retaining state between calls."""

    def __init__(self) -> None:
        pass

    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        rng = random.Random(seed)
        topology = specification.topology
        if topology is TerrainTopology.GENERAL:
            min_count = specification.min_open_tiles
            max_count = specification.max_open_tiles
        elif topology is TerrainTopology.STRAIGHT_PATH:
            min_count = max(2, specification.min_open_tiles)
            max_count = min(
                specification.max_open_tiles,
                max(specification.rows, specification.columns),
            )
        elif topology is TerrainTopology.BENT_PATH:
            min_count = max(3, specification.min_open_tiles)
            max_count = min(
                specification.max_open_tiles,
                specification.rows + specification.columns - 1,
            )
        else:
            min_count = max(4, specification.min_open_tiles)
            max_count = specification.max_open_tiles

        if min_count > max_count:
            raise GenerationFailure("TerrainGenerator", "No feasible tile count for topology.")

        canonical = self._canonical_cells(specification, max_count, topology)
        if canonical is not None and self._matches_topology(canonical, topology):
            return self._terrain_from_cells(specification, canonical)

        for _ in range(specification.max_attempts):
            open_count = rng.randint(min_count, max_count)
            if topology is TerrainTopology.GENERAL:
                cells = self._general_cells(specification, open_count, rng)
            elif topology is TerrainTopology.STRAIGHT_PATH:
                cells = self._straight_cells(specification, open_count, rng)
            elif topology is TerrainTopology.BENT_PATH:
                cells = self._bent_cells(specification, open_count, rng)
            else:
                cells = self._branching_tree_cells(specification, open_count, rng)

            if cells is None or not self._matches_topology(cells, topology):
                continue
            return self._terrain_from_cells(specification, cells)

        raise GenerationFailure("TerrainGenerator", "Could not generate valid terrain.")

    @classmethod
    def _canonical_cells(
        cls, specification: TerrainGenerationSpec, count: int, topology: TerrainTopology,
    ) -> set[Cell] | None:
        """Return the standard layout for this size, or None when none applies.

        Standard layouts are deterministic and ignore the seed: a straight line from
        the top-left, an L with its corner at the top-right, a plus-shaped tree, and
        for general terrain either an open board or a centred block of walls.
        """
        rows, columns = specification.rows, specification.columns
        everything = {(row, column) for row in range(rows) for column in range(columns)}

        if topology is TerrainTopology.STRAIGHT_PATH:
            if count <= columns:
                return {(0, column) for column in range(count)}
            if count <= rows:
                return {(row, 0) for row in range(count)}
            return None

        if topology is TerrainTopology.BENT_PATH:
            if rows < 2 or columns < 2 or count < 3:
                return None
            horizontal = min(columns - 1, count - 2)
            vertical = count - 1 - horizontal
            if vertical < 1 or vertical > rows - 1:
                return None
            cells = {(0, columns - 1 - step) for step in range(horizontal + 1)}
            cells.update((step, columns - 1) for step in range(1, vertical + 1))
            return cells

        if topology is TerrainTopology.BRANCHING_TREE:
            if rows >= 3 and columns >= 3 and count == rows + columns - 1:
                bar_row, bar_column = (rows - 1) // 2, columns // 2
                return (
                    {(bar_row, column) for column in range(columns)}
                    | {(row, bar_column) for row in range(rows)}
                )
            return None

        walls = rows * columns - count
        if walls == 0:
            return everything
        width = columns - 2
        if rows >= 3 and width >= 1 and walls <= width * (rows - 2):
            block_width = min(walls, width)
            block_height = -(-walls // block_width)
            first_row = 1 + ((rows - 2) - block_height) // 2
            first_column = 1 + (width - block_width) // 2
            blocked = {
                (first_row + index // block_width, first_column + index % block_width)
                for index in range(walls)
            }
            return everything - blocked
        if rows >= 2 and walls <= columns - 1:
            return everything - {(0, column) for column in range(columns - walls, columns)}
        return None

    @staticmethod
    def _general_cells(
        specification: TerrainGenerationSpec, open_count: int, rng: random.Random,
    ) -> set[Cell]:
        if open_count == 0:
            return set()
        start = (rng.randrange(specification.rows), rng.randrange(specification.columns))
        cells = {start}
        while len(cells) < open_count:
            frontier = sorted({
                neighbor
                for row, column in cells
                for neighbor in (
                    (row + 1, column), (row - 1, column),
                    (row, column + 1), (row, column - 1),
                )
                if 0 <= neighbor[0] < specification.rows
                and 0 <= neighbor[1] < specification.columns
                and neighbor not in cells
            })
            cells.add(rng.choice(frontier))
        return cells

    @staticmethod
    def _straight_cells(
        specification: TerrainGenerationSpec, open_count: int, rng: random.Random,
    ) -> set[Cell] | None:
        possible_axes = []
        if open_count <= specification.rows:
            possible_axes.append("vertical")
        if open_count <= specification.columns:
            possible_axes.append("horizontal")
        if not possible_axes:
            return None

        axis = rng.choice(possible_axes)
        if axis == "vertical":
            start_row = rng.randrange(specification.rows - open_count + 1)
            column = rng.randrange(specification.columns)
            return {(start_row + offset, column) for offset in range(open_count)}
        row = rng.randrange(specification.rows)
        start_column = rng.randrange(specification.columns - open_count + 1)
        return {(row, start_column + offset) for offset in range(open_count)}

    @staticmethod
    def _bent_cells(
        specification: TerrainGenerationSpec, open_count: int, rng: random.Random,
    ) -> set[Cell] | None:
        if specification.rows < 2 or specification.columns < 2:
            return None
        min_row_arm = max(1, open_count - specification.columns)
        max_row_arm = min(specification.rows - 1, open_count - 2)
        if min_row_arm > max_row_arm:
            return None

        row_arm = rng.randint(min_row_arm, max_row_arm)
        column_arm = open_count - 1 - row_arm
        row_direction = rng.choice((-1, 1))
        column_direction = rng.choice((-1, 1))
        row_min = row_arm if row_direction < 0 else 0
        row_max = specification.rows - 1 if row_direction < 0 else specification.rows - row_arm - 1
        column_min = column_arm if column_direction < 0 else 0
        column_max = (
            specification.columns - 1
            if column_direction < 0
            else specification.columns - column_arm - 1
        )
        corner = (rng.randint(row_min, row_max), rng.randint(column_min, column_max))

        cells = {corner}
        cells.update(
            (corner[0] + row_direction * offset, corner[1])
            for offset in range(1, row_arm + 1)
        )
        cells.update(
            (corner[0], corner[1] + column_direction * offset)
            for offset in range(1, column_arm + 1)
        )
        return cells

    @staticmethod
    def _branching_tree_cells(
        specification: TerrainGenerationSpec, open_count: int, rng: random.Random,
    ) -> set[Cell] | None:
        core_options: list[tuple[Cell, tuple[Cell, Cell, Cell]]] = []
        for row in range(specification.rows):
            for column in range(specification.columns):
                neighbors = [
                    (row - 1, column), (row + 1, column),
                    (row, column - 1), (row, column + 1),
                ]
                for omitted in range(4):
                    core = tuple(neighbors[index] for index in range(4) if index != omitted)
                    if all(
                        0 <= neighbor_row < specification.rows
                        and 0 <= neighbor_column < specification.columns
                        for neighbor_row, neighbor_column in core
                    ):
                        core_options.append(((row, column), core))
        if not core_options:
            return None

        center, arms = rng.choice(core_options)
        cells = {center, *arms}
        while len(cells) < open_count:
            candidates = [
                (row, column)
                for row in range(specification.rows)
                for column in range(specification.columns)
                if (row, column) not in cells
                and sum(
                    neighbor in cells
                    for neighbor in (
                        (row - 1, column), (row + 1, column),
                        (row, column - 1), (row, column + 1),
                    )
                ) == 1
            ]
            if not candidates:
                return None
            cells.add(rng.choice(candidates))
        return cells

    @classmethod
    def _matches_topology(cls, cells: set[Cell], topology: TerrainTopology) -> bool:
        if not cells:
            return topology is TerrainTopology.GENERAL

        degrees = {
            cell: sum(neighbor in cells for neighbor in cls._neighbors(cell))
            for cell in cells
        }
        seen = {next(iter(cells))}
        pending = list(seen)
        while pending:
            cell = pending.pop()
            for neighbor in cls._neighbors(cell):
                if neighbor in cells and neighbor not in seen:
                    seen.add(neighbor)
                    pending.append(neighbor)
        if len(seen) != len(cells):
            return False
        if topology is TerrainTopology.GENERAL:
            return True

        edge_count = sum(degrees.values()) // 2
        if topology is TerrainTopology.BRANCHING_TREE:
            return edge_count == len(cells) - 1 and max(degrees.values()) >= 3
        if topology is TerrainTopology.STRAIGHT_PATH:
            rows = {row for row, _ in cells}
            columns = {column for _, column in cells}
            return len(cells) >= 2 and (len(rows) == 1 or len(columns) == 1)
        if topology is TerrainTopology.BENT_PATH:
            if edge_count != len(cells) - 1 or any(degree > 2 for degree in degrees.values()):
                return False
            turns = 0
            for row, column in cells:
                neighbors = [cell for cell in cls._neighbors((row, column)) if cell in cells]
                if len(neighbors) == 2:
                    if neighbors[0][0] != neighbors[1][0] and neighbors[0][1] != neighbors[1][1]:
                        turns += 1
            return turns == 1
        return False

    @staticmethod
    def _neighbors(cell: Cell) -> tuple[Cell, Cell, Cell, Cell]:
        row, column = cell
        return (
            (row - 1, column), (row + 1, column),
            (row, column - 1), (row, column + 1),
        )

    @staticmethod
    def _terrain_from_cells(
        specification: TerrainGenerationSpec, cells: set[Cell],
    ) -> Terrain:
        rows = tuple(
            "".join("." if (row, column) in cells else "#" for column in range(specification.columns))
            for row in range(specification.rows)
        )
        return Terrain(rows)