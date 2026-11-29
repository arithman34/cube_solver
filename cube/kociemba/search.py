from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

from cube.cubies import CubieCube
from cube.kociemba.coords import (
    get_corners,
    get_flip,
    get_slice,
    get_slice_perm,
    get_twist,
    get_ud_edges,
)
from cube.kociemba.tables import PHASE_1_MOVES, PHASE_2_MOVES, Tables, get_tables

MAX_PHASE_1_DEPTH = 12
MAX_PHASE_2_DEPTH = 18

_BANNED_AFTER = {"D": "U", "L": "R", "B": "F"}  # U D and D U are the same cube
_PHASE_2_INDICES = {m for m, move in enumerate(PHASE_1_MOVES) if move in PHASE_2_MOVES}


@dataclass(frozen=True)
class _Lookup:
    """The tables as lists and bytes, which are much faster than numpy to read one
    value at a time. Each prune table is flat: row * width + column."""

    twist_move: list[list[int]]
    flip_move: list[list[int]]
    slice_move: list[list[int]]
    corners_move: list[list[int]]
    ud_edges_move: list[list[int]]
    slice_perm_move: list[list[int]]
    twist_slice_prune: bytes
    flip_slice_prune: bytes
    corners_slice_perm_prune: bytes
    ud_edges_slice_perm_prune: bytes
    n_slice: int
    n_slice_perm: int


@cache
def _lookup() -> _Lookup:
    """The tables from get_tables, converted once."""
    t = get_tables()
    return _Lookup(
        twist_move=t.twist_move.tolist(),
        flip_move=t.flip_move.tolist(),
        slice_move=t.slice_move.tolist(),
        corners_move=t.corners_move.tolist(),
        ud_edges_move=t.ud_edges_move.tolist(),
        slice_perm_move=t.slice_perm_move.tolist(),
        twist_slice_prune=t.twist_slice_prune.tobytes(),
        flip_slice_prune=t.flip_slice_prune.tobytes(),
        corners_slice_perm_prune=t.corners_slice_perm_prune.tobytes(),
        ud_edges_slice_perm_prune=t.ud_edges_slice_perm_prune.tobytes(),
        n_slice=t.twist_slice_prune.shape[1],
        n_slice_perm=t.corners_slice_perm_prune.shape[1],
    )


def _allowed(previous: str | None, move: str) -> bool:
    """Whether move may follow previous. False for the same face twice,
    or an opposite pair in the wrong order."""
    if previous is None:
        return True
    previous_face, face = previous[0], move[0]
    if face == previous_face:
        return False
    return _BANNED_AFTER.get(previous_face) != face


def phase_1_heuristic(tables: Tables, twist: int, flip: int, slice_: int) -> int:
    """Lower bound on the moves left to finish phase 1."""
    return max(
        int(tables.twist_slice_prune[twist, slice_]),
        int(tables.flip_slice_prune[flip, slice_]),
    )


def phase_2_heuristic(
    tables: Tables, corners: int, ud_edges: int, slice_perm: int
) -> int:
    """Lower bound on the moves left to finish phase 2."""
    return max(
        int(tables.corners_slice_perm_prune[corners, slice_perm]),
        int(tables.ud_edges_slice_perm_prune[ud_edges, slice_perm]),
    )


@cache
def _following(moves: tuple[str, ...]) -> dict[str | None, list[int]]:
    """For each previous move name (or None), the indices of moves allowed next."""
    return {
        previous: [m for m, move in enumerate(moves) if _allowed(previous, move)]
        for previous in [None, *PHASE_1_MOVES]
    }


def _phase_1_solutions(
    tables: _Lookup,
    twist: int,
    flip: int,
    slice_: int,
    depth_left: int,
    path: list[int],
) -> Iterator[list[int]]:
    """Yield every phase-1 solution of exactly depth_left more moves, as indices
    into PHASE_1_MOVES (including the moves already in path). Solutions ending in
    a phase-2 move are skipped, because a shorter solution already covers them.
    Children are pruned before recursing; path is left as it was."""
    n = tables.n_slice
    previous = PHASE_1_MOVES[path[-1]] if path else None
    for m in _following(PHASE_1_MOVES)[previous]:
        next_twist = tables.twist_move[twist][m]
        next_flip = tables.flip_move[flip][m]
        next_slice = tables.slice_move[slice_][m]
        bound = max(
            tables.twist_slice_prune[next_twist * n + next_slice],
            tables.flip_slice_prune[next_flip * n + next_slice],
        )
        if depth_left == 1:
            if bound == 0 and m not in _PHASE_2_INDICES:
                yield [*path, m]
            continue
        if bound >= depth_left:
            continue
        path.append(m)
        yield from _phase_1_solutions(
            tables, next_twist, next_flip, next_slice, depth_left - 1, path
        )
        path.pop()


def _phase_2_dfs(
    tables: _Lookup,
    corners: int,
    ud_edges: int,
    slice_perm: int,
    depth_left: int,
    path: list[int],
    previous: str | None,
) -> bool:
    """Depth-first search for a phase-2 finish using exactly depth_left more moves.
    path holds the indices into PHASE_2_MOVES chosen so far; on success it holds
    the whole solution and this returns True. On failure path is left as it was.
    previous is the move made just before path started, if any."""
    n = tables.n_slice_perm
    last = PHASE_2_MOVES[path[-1]] if path else previous
    for m in _following(PHASE_2_MOVES)[last]:
        next_corners = tables.corners_move[corners][m]
        next_ud_edges = tables.ud_edges_move[ud_edges][m]
        next_slice_perm = tables.slice_perm_move[slice_perm][m]
        bound = max(
            tables.corners_slice_perm_prune[next_corners * n + next_slice_perm],
            tables.ud_edges_slice_perm_prune[next_ud_edges * n + next_slice_perm],
        )
        if depth_left == 1:
            if bound == 0:
                path.append(m)
                return True
            continue
        if bound >= depth_left:
            continue
        path.append(m)
        if _phase_2_dfs(
            tables,
            next_corners,
            next_ud_edges,
            next_slice_perm,
            depth_left - 1,
            path,
            previous,
        ):
            return True
        path.pop()
    return False


def phase_1_solutions(
    cubies: CubieCube, max_depth: int = MAX_PHASE_1_DEPTH
) -> Iterator[list[str]]:
    """Yield the moves of every phase-1 solution up to max_depth moves, shortest
    first. Solutions that end in a phase-2 move are left out."""
    tables = _lookup()
    twist, flip, slice_ = get_twist(cubies), get_flip(cubies), get_slice(cubies)
    bound = phase_1_heuristic(get_tables(), twist, flip, slice_)

    for depth in range(bound, max_depth + 1):
        if depth == 0:
            yield []
            continue
        for path in _phase_1_solutions(tables, twist, flip, slice_, depth, []):
            yield [PHASE_1_MOVES[m] for m in path]


def search_phase_1(cubies: CubieCube, max_depth: int = MAX_PHASE_1_DEPTH) -> list[str]:
    """Shortest moves that bring twist, flip and slice to 0.
    Raises ValueError if none is found within max_depth."""
    for solution in phase_1_solutions(cubies, max_depth):
        return solution
    raise ValueError(f"No phase-1 solution within {max_depth} moves.")


def search_phase_2(
    cubies: CubieCube,
    max_depth: int = MAX_PHASE_2_DEPTH,
    previous: str | None = None,
) -> list[str]:
    """Shortest phase-2 moves that solve a cube already in phase 2. If previous is
    given, the solution does not start with a move on that face or one that may not
    follow it. Raises ValueError if the cube is not in phase 2 (twist, flip, slice
    not all 0) or no solution is found within max_depth."""
    if (get_twist(cubies), get_flip(cubies), get_slice(cubies)) != (0, 0, 0):
        raise ValueError("Cube is not in phase 2.")

    tables = _lookup()
    corners = get_corners(cubies)
    ud_edges = get_ud_edges(cubies)
    slice_perm = get_slice_perm(cubies)

    bound = phase_2_heuristic(get_tables(), corners, ud_edges, slice_perm)

    for depth in range(bound, max_depth + 1):
        if depth == 0:
            return []
        path: list[int] = []
        if _phase_2_dfs(tables, corners, ud_edges, slice_perm, depth, path, previous):
            return [PHASE_2_MOVES[m] for m in path]
    raise ValueError(f"No phase-2 solution within {max_depth} moves.")
