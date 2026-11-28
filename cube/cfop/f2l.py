from functools import cache

import numpy as np

from cube.cfop.cross import _cross_key, _distances, _edge_moves, _move_key
from cube.cfop.stages import solved_pairs
from cube.cubies import MOVE_CUBIES, NUM_CORNERS, CubieCube
from cube.kociemba.search import _allowed

MAX_PAIR_DEPTH = 20


def solve_f2l(cubies: CubieCube, previous: str | None = None) -> list[str]:
    """Moves that solve all four pairs, quickest pair first."""
    return [move for _, moves in solve_pairs(cubies, previous) for move in moves]


def solve_pairs(
    cubies: CubieCube, previous: str | None = None
) -> list[tuple[int, list[str]]]:
    """Each unsolved pair with its moves, in the order solved, quickest first."""
    done = solved_pairs(cubies)
    pairs = []

    while len(done) < 4:
        pair, moves = _quickest_pair(cubies, done, previous)
        for move in moves:
            cubies = cubies.apply_move(move)
        pairs.append((pair, moves))
        done.append(pair)
        if moves:
            previous = moves[-1]

    return pairs


def solve_pair(
    cubies: CubieCube, pair: int, done: list[int], previous: str | None = None
) -> list[str]:
    """Shortest moves that solve pair without breaking the cross or done pairs."""
    return _quickest_pair(cubies, done, previous, [pair])[1]


def _quickest_pair(
    cubies: CubieCube,
    done: list[int],
    previous: str | None,
    candidates: list[int] | None = None,
) -> tuple[int, list[str]]:
    """The candidate pair with the shortest solution, searching all at each depth."""
    if candidates is None:
        candidates = [pair for pair in range(4) if pair not in done]
    cross_key = _cross_key(cubies)
    keys = {pair: _pair_key(cubies, pair) for pair in [*done, *candidates]}

    for depth in range(MAX_PAIR_DEPTH + 1):
        for pair in candidates:
            pair_keys = {p: keys[p] for p in [*done, pair]}
            path: list[str] = []
            if _search(cross_key, pair_keys, depth, path, previous):
                return pair, path
    raise ValueError(f"No way to solve a pair within {MAX_PAIR_DEPTH} moves.")


def _search(
    cross_key: tuple[int, ...],
    pair_keys: dict[int, tuple[int, int]],
    depth_left: int,
    path: list[str],
    previous: str | None,
) -> bool:
    """Whether the pairs can be solved within depth_left moves; fills path if so."""
    bound = _distances()[cross_key]
    for p, (corner, edge) in pair_keys.items():
        index = _neighbour_index(corner, edge, cross_key[p], cross_key[(p + 1) % 4])
        bound = max(bound, _neighbour_distances(p)[index])
    if bound == 0:
        return True
    if bound > depth_left:
        return False

    last = path[-1] if path else previous
    for move, edge_table in _edge_moves().items():
        if not _allowed(last, move):
            continue
        corner_table = _corner_moves()[move]
        path.append(move)
        if _search(
            _move_key(cross_key, edge_table),
            {
                p: _move_pair_key(key, corner_table, edge_table)
                for p, key in pair_keys.items()
            },
            depth_left - 1,
            path,
            previous,
        ):
            return True
        path.pop()
    return False


def _pair_key(cubies: CubieCube, pair: int) -> tuple[int, int]:
    """Where a pair's corner and edge are."""
    corner_slot = list(cubies.corner_perm).index(4 + pair)
    twist = int(cubies.corner_orient[corner_slot])
    edge_slot = list(cubies.edge_perm).index(8 + pair)
    flip = int(cubies.edge_orient[edge_slot])
    return (3 * corner_slot + twist, 2 * edge_slot + flip)


def _move_pair_key(
    key: tuple[int, int], corner_table: list[int], edge_table: list[int]
) -> tuple[int, int]:
    """The pair key after a move."""
    corner, edge = key
    return (corner_table[corner], edge_table[edge])


@cache
def _corner_moves() -> dict[str, list[int]]:
    """Where each corner position goes after each move."""
    corner_moves = {}
    for move, cubies in MOVE_CUBIES.items():
        table = [0] * (3 * NUM_CORNERS)
        for new_slot in range(NUM_CORNERS):
            old_slot = int(cubies.corner_perm[new_slot])
            for twist in range(3):
                new_twist = (twist + int(cubies.corner_orient[new_slot])) % 3
                table[3 * old_slot + twist] = 3 * new_slot + new_twist
        corner_moves[move] = table
    return corner_moves


def _neighbour_index(corner: int, edge: int, cross_a: int, cross_b: int) -> int:
    """One number for a pair and the two cross edges either side of its slot."""
    return ((corner * 24 + edge) * 24 + cross_a) * 24 + cross_b


@cache
def _neighbour_distances(pair: int) -> bytes:
    """Fewest moves to solve pair and its two neighbouring cross edges, by index."""
    corner_table = np.array(list(_corner_moves().values()))
    edge_table = np.array(list(_edge_moves().values()))
    cross = _cross_key(CubieCube.solved())
    solved = _neighbour_index(
        *_pair_key(CubieCube.solved(), pair), cross[pair], cross[(pair + 1) % 4]
    )

    distances = np.full(24**4, 255, dtype=np.uint8)
    distances[solved] = 0
    frontier = np.array([solved])
    depth = 0

    while frontier.size:
        rest, cross_b = np.divmod(frontier, 24)
        rest, cross_a = np.divmod(rest, 24)
        corner, edge = np.divmod(rest, 24)
        depth += 1
        found = []
        for move in range(len(edge_table)):
            next_index = _neighbour_index(
                corner_table[move][corner],
                edge_table[move][edge],
                edge_table[move][cross_a],
                edge_table[move][cross_b],
            )
            next_index = np.unique(next_index[distances[next_index] == 255])
            distances[next_index] = depth
            found.append(next_index)
        frontier = np.unique(np.concatenate(found))

    return distances.tobytes()
