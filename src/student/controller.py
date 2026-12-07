"""Choose deterministic actions from the current world snapshot."""

import heapq

from src.api import (
    EnemyDefinition,
    Position,
    WorldAction,
    WorldActionType,
    WorldSnapshot,
)

_MOVES = (
    (WorldActionType.MOVE_NORTH, -1, 0),
    (WorldActionType.MOVE_SOUTH, 1, 0),
    (WorldActionType.MOVE_WEST, 0, -1),
    (WorldActionType.MOVE_EAST, 0, 1),
)


def _plan_rank(
    plan: tuple[list[WorldAction], int, int, int],
) -> tuple[int, int, int]:
    _, net_points, projected_points, total_cost = plan
    return net_points, -total_cost, projected_points


def _search_complete_plan(
    state: WorldSnapshot,
    remaining_turns: int,
    required_order: tuple[str, ...] | None = None,
) -> tuple[list[WorldAction], int, int, int] | None:
    """Find a minimum-cost completion, optionally requiring one artifact order."""
    allowed = set(state.allowed_actions)
    if WorldActionType.EXIT not in allowed or remaining_turns < 1:
        return None

    level = state.level
    already_collected = set(state.collected_artifact_ids)
    artifacts = tuple(
        artifact for artifact in level.artifacts
        if artifact.artifact_id not in already_collected
    )
    artifact_indexes = {
        artifact.artifact_id: index for index, artifact in enumerate(artifacts)
    }
    if required_order is not None:
        if any(artifact_id not in artifact_indexes for artifact_id in required_order):
            return None
        required_indexes = tuple(artifact_indexes[item] for item in required_order)
    else:
        required_indexes = None

    patrol_ids = {patrol.enemy_id for patrol in level.patrols}
    defeated_ids = set(state.defeated_enemy_ids)
    enemies = tuple(sorted(
        (
            enemy for enemy in level.enemies
            if enemy.enemy_id not in defeated_ids and enemy.enemy_id not in patrol_ids
        ),
        key=lambda enemy: enemy.enemy_id,
    ))
    enemies_at: dict[Position, list[int]] = {}
    for index, enemy in enumerate(enemies):
        enemies_at.setdefault(enemy.position, []).append(index)

    observations = {
        observation.enemy_id: observation
        for observation in state.enemy_observations
    }
    patrol_schedules = []
    for patrol in level.patrols:
        observation = observations.get(patrol.enemy_id)
        phase = (
            observation.phase
            if observation is not None and observation.phase is not None
            else (patrol.initial_phase + state.turn) % patrol.period
        )
        patrol_schedules.append((patrol, phase))

    def patrol_phases(elapsed: int) -> tuple[int, ...]:
        return tuple(
            (phase + elapsed) % patrol.period
            for patrol, phase in patrol_schedules
        )

    def patrol_cells(elapsed: int) -> set[Position]:
        return {
            patrol.positions[(phase + elapsed) % patrol.period]
            for patrol, phase in patrol_schedules
        }

    def enemy_penalty(mask: int) -> int:
        return sum(
            enemy.encounter_penalty
            for index, enemy in enumerate(enemies)
            if mask & (1 << index)
        )

    prior_penalty = sum(
        enemy.encounter_penalty
        for enemy in level.enemies
        if enemy.enemy_id in defeated_ids
    )
    prior_reward = sum(
        artifact.value
        for artifact in level.artifacts
        if artifact.artifact_id in already_collected
    )

    # The key includes patrol phase rather than elapsed time: at an identical
    # world state and phase, an earlier arrival dominates a later one.
    start = (state.agent_position, 0, 0, 0, patrol_phases(0))
    best_elapsed = {start: 0}
    previous: dict[
        tuple[Position, int, int, int, tuple[int, ...]],
        tuple[tuple[Position, int, int, int, tuple[int, ...]], WorldAction],
    ] = {}
    pending = [(0, 0, 0, start)]
    sequence = 0
    best_plan = None

    def add_transition(
        current: tuple[Position, int, int, int, tuple[int, ...]],
        elapsed: int,
        position: Position,
        defeated: int,
        collected: int,
        stage: int,
        action: WorldAction,
    ) -> None:
        nonlocal sequence
        next_elapsed = elapsed + 1
        # Reserve one accepted action for the explicit EXIT.
        if next_elapsed >= remaining_turns:
            return
        if position in patrol_cells(next_elapsed):
            return
        phases = patrol_phases(next_elapsed)
        key = (position, defeated, collected, stage, phases)
        if next_elapsed >= best_elapsed.get(key, remaining_turns + 1):
            return
        best_elapsed[key] = next_elapsed
        previous[key] = (current, action)
        sequence += 1
        heapq.heappush(
            pending,
            (next_elapsed + enemy_penalty(defeated), next_elapsed, sequence, key),
        )

    while pending:
        _, elapsed, _, current = heapq.heappop(pending)
        if best_elapsed.get(current) != elapsed:
            continue
        position, defeated, collected, stage, _ = current

        order_complete = (
            required_indexes is None or stage == len(required_indexes)
        )
        if (
            order_complete
            and position == level.exit
            and elapsed + 1 <= remaining_turns
        ):
            reward = prior_reward + sum(
                artifact.value
                for index, artifact in enumerate(artifacts)
                if collected & (1 << index)
            )
            total_cost = (
                state.turn + elapsed + 1
                + prior_penalty + enemy_penalty(defeated)
            )
            excess = max(0, total_cost - state.baseline_cost)
            net_points = reward - state.deduction_rate * excess
            projected_points = (
                0
                if total_cost < state.baseline_cost
                or excess >= state.zero_score_excess
                else max(0, state.base_points + net_points)
            )
            reverse_actions = []
            cursor = current
            while cursor != start:
                parent, action = previous[cursor]
                reverse_actions.append(action)
                cursor = parent
            actions = list(reversed(reverse_actions))
            actions.append(WorldAction(WorldActionType.EXIT))
            plan = (actions, net_points, projected_points, total_cost)
            if best_plan is None or _plan_rank(plan) > _plan_rank(best_plan):
                best_plan = plan

        if elapsed + 1 >= remaining_turns:
            continue

        if WorldActionType.COLLECT in allowed:
            if required_indexes is None:
                collectable = range(len(artifacts))
            elif stage < len(required_indexes):
                collectable = (required_indexes[stage],)
            else:
                collectable = ()
            for index in collectable:
                artifact = artifacts[index]
                bit = 1 << index
                if not collected & bit and artifact.position == position:
                    add_transition(
                        current, elapsed, position, defeated, collected | bit,
                        stage + int(required_indexes is not None),
                        WorldAction(WorldActionType.COLLECT, target_id=artifact.artifact_id),
                    )

        if WorldActionType.ENGAGE in allowed:
            for index, enemy in enumerate(enemies):
                bit = 1 << index
                if defeated & bit:
                    continue
                if (
                    abs(enemy.position.row - position.row)
                    + abs(enemy.position.column - position.column) == 1
                ):
                    add_transition(
                        current, elapsed, position, defeated | bit, collected,
                        stage,
                        WorldAction(WorldActionType.ENGAGE, target_id=enemy.enemy_id),
                    )

        current_patrol_cells = patrol_cells(elapsed)
        for action_type, row_delta, column_delta in _MOVES:
            if action_type not in allowed:
                continue
            destination = Position(
                position.row + row_delta, position.column + column_delta,
            )
            if (
                not state.terrain.is_traversable(destination)
                or destination in current_patrol_cells
                or any(
                    not defeated & (1 << index)
                    for index in enemies_at.get(destination, ())
                )
            ):
                continue
            add_transition(
                current, elapsed, destination, defeated, collected, stage,
                WorldAction(action_type),
            )

        if WorldActionType.WAIT in allowed:
            add_transition(
                current, elapsed, position, defeated, collected, stage,
                WorldAction.wait(),
            )

    return best_plan


def _best_complete_plan(
    state: WorldSnapshot,
    remaining_turns: int,
) -> tuple[list[WorldAction], int, int, int] | None:
    artifacts = tuple(
        artifact.artifact_id
        for artifact in state.level.artifacts
        if artifact.artifact_id not in state.collected_artifact_ids
    )
    if len(artifacts) <= 6:
        return _search_complete_plan(state, remaining_turns)

    selected: tuple[str, ...] = ()
    best = _search_complete_plan(state, remaining_turns, selected)
    if best is None:
        return None
    remaining = list(artifacts)
    while remaining:
        next_choice = None
        next_plan = None
        for artifact_id in remaining:
            candidate = _search_complete_plan(
                state, remaining_turns, selected + (artifact_id,),
            )
            if candidate is None or candidate[1] <= best[1]:
                continue
            if next_plan is None or _plan_rank(candidate) > _plan_rank(next_plan):
                next_choice, next_plan = artifact_id, candidate
        if next_choice is None or next_plan is None:
            break
        selected += (next_choice,)
        remaining.remove(next_choice)
        best = next_plan
    return best


class AgentController:
    """Plan a low-cost route, collect reachable artifacts, and explicitly exit."""

    def __init__(self) -> None:
        pass

    def choose_action(self, state: WorldSnapshot, agent_id: str) -> WorldAction:
        if agent_id != state.agent_id:
            raise ValueError("agent_id does not match the snapshot.")

        remaining_turns = self._remaining_turns(state)
        if remaining_turns <= 0:
            raise RuntimeError("No turns remain for a complete route.")
        plan = _best_complete_plan(state, remaining_turns)
        if plan is None:
            raise RuntimeError("No complete route ending with EXIT is available.")
        return plan[0][0]

    @staticmethod
    def _remaining_turns(state: WorldSnapshot) -> int:
        limit = state.max_turns
        if state.deadline_turn is not None:
            limit = min(limit, state.deadline_turn)
        return max(0, limit - state.turn)

    @staticmethod
    def _occupancy(
        state: WorldSnapshot,
    ) -> tuple[
        dict[Position, list[EnemyDefinition]],
        set[Position],
        set[Position],
    ]:
        observations = {
            observation.enemy_id: observation
            for observation in state.enemy_observations
        }
        patrols = {patrol.enemy_id: patrol for patrol in state.level.patrols}
        defeated = set(state.defeated_enemy_ids)
        static_enemies: dict[Position, list[EnemyDefinition]] = {}

        for enemy in state.level.enemies:
            if enemy.enemy_id in defeated or enemy.enemy_id in patrols:
                continue
            observation = observations.get(enemy.enemy_id)
            enemy_position = (
                enemy.position if observation is None else observation.position
            )
            if enemy_position is not None:
                static_enemies.setdefault(enemy_position, []).append(enemy)

        patrol_cells: set[Position] = set()
        next_patrol_cells: set[Position] = set()
        for patrol in state.level.patrols:
            observation = observations.get(patrol.enemy_id)
            if observation is not None and observation.position is not None:
                current = observation.position
                phase = (
                    observation.phase
                    if observation.phase is not None
                    else (patrol.initial_phase + state.turn) % patrol.period
                )
            else:
                phase = (patrol.initial_phase + state.turn) % patrol.period
                current = patrol.positions[phase]
            patrol_cells.add(current)
            next_patrol_cells.add(patrol.positions[(phase + 1) % patrol.period])

        return static_enemies, patrol_cells, next_patrol_cells

    @staticmethod
    def _find_route(
        state: WorldSnapshot,
        start: Position,
        goal: Position,
        static_enemies: dict[Position, list[EnemyDefinition]],
        patrol_cells: set[Position],
        allowed: set[WorldActionType],
    ) -> tuple[list[WorldAction], int, int] | None:
        if start == goal:
            return [], 0, 0

        distances: dict[Position, tuple[int, int]] = {start: (0, 0)}
        previous: dict[
            Position, tuple[Position, tuple[WorldAction, ...]]
        ] = {}
        pending: list[tuple[int, int, int, Position]] = [(0, 0, 0, start)]
        sequence = 0

        while pending:
            cost, turns, _, current = heapq.heappop(pending)
            if distances.get(current) != (cost, turns):
                continue
            if current == goal:
                segments = []
                step = current
                while step != start:
                    parent, actions = previous[step]
                    segments.append(actions)
                    step = parent
                path = [
                    action
                    for segment in reversed(segments)
                    for action in segment
                ]
                return path, cost, turns

            for action_type, row_delta, column_delta in _MOVES:
                if action_type not in allowed:
                    continue
                neighbor = Position(
                    current.row + row_delta, current.column + column_delta,
                )
                if (
                    not state.terrain.is_traversable(neighbor)
                    or neighbor in patrol_cells
                ):
                    continue

                enemies = sorted(
                    static_enemies.get(neighbor, ()),
                    key=lambda enemy: enemy.enemy_id,
                )
                if enemies and (
                    WorldActionType.ENGAGE not in allowed
                    or current in patrol_cells
                ):
                    continue

                actions = tuple(
                    WorldAction(
                        WorldActionType.ENGAGE, target_id=enemy.enemy_id,
                    )
                    for enemy in enemies
                ) + (WorldAction(action_type),)
                edge_cost = 1 + sum(
                    1 + enemy.encounter_penalty for enemy in enemies
                )
                edge_turns = len(actions)
                next_distance = (cost + edge_cost, turns + edge_turns)
                if next_distance >= distances.get(
                    neighbor, (float("inf"), float("inf")),
                ):
                    continue

                distances[neighbor] = next_distance
                previous[neighbor] = (current, actions)
                sequence += 1
                heapq.heappush(pending, (
                    next_distance[0], next_distance[1], sequence, neighbor,
                ))

        return None
