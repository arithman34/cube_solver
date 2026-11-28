from dataclasses import dataclass

from cube.cfop.algorithms import simplify
from cube.cfop.cross import solve_cross
from cube.cfop.f2l import solve_pairs
from cube.cfop.last_layer import solve_oll, solve_pll
from cube.cubies import CubieCube
from cube.faces import face_from_letter, opposite
from cube.state import Cube
from cube.validation import is_solvable


@dataclass
class Stage:
    """One named step of a solve, such as "Cross" or "OLL 27"."""

    name: str
    moves: list[str]


def solve(cube: Cube, time_limit: float = 0.0) -> list[str]:
    """Moves that solve the cube the CFOP way."""
    return [move for stage in solve_stages(cube) for move in stage.moves]


def solve_stages(cube: Cube, time_limit: float = 0.0) -> list[Stage]:
    """The CFOP solve split into its stages. Stages with no moves are left out."""
    if not is_solvable(cube):
        raise ValueError("Cube is not solvable.")

    cubies = CubieCube.from_stickers(cube.stickers)
    stages = []

    cross = solve_cross(cubies)
    cubies = _after(cubies, cross)
    stages.append(Stage("Cross", cross))

    for number, (_, moves) in enumerate(solve_pairs(cubies, _last(cross)), start=1):
        cubies = _after(cubies, moves)
        stages.append(Stage(f"Pair {number}", moves))

    oll_name, oll = solve_oll(cubies)
    cubies = _after(cubies, oll)
    stages.append(Stage(oll_name or "OLL", oll))

    pll_name, pll = solve_pll(cubies)
    stages.append(Stage(f"{pll_name} perm" if pll_name else "AUF", pll))

    return _join(stages)


def _join(stages: list[Stage]) -> list[Stage]:
    """Merge turns where two stages meet, keeping each move in its own stage."""
    joined: list[Stage] = []
    for stage in stages:
        moves = list(stage.moves)
        while joined and moves:
            last = joined[-1].moves
            if not last:
                joined.pop()
                continue
            at = _mergeable(last, moves[0])
            if at is None:
                break
            last[at:] = simplify([*last[at:], moves.pop(0)])
        if joined and not joined[-1].moves:
            joined.pop()
        if moves:
            joined.append(Stage(stage.name, moves))
    return joined


def _mergeable(moves: list[str], move: str) -> int | None:
    """Where move can merge into the end of moves: the last move, or the one
    before it if the last turns the opposite face."""
    if moves[-1][0] == move[0]:
        return len(moves) - 1
    if len(moves) >= 2 and moves[-2][0] == move[0] and _opposite(moves[-1], move):
        return len(moves) - 2
    return None


def _opposite(move_a: str, move_b: str) -> bool:
    """Whether two moves turn opposite faces."""
    return opposite(face_from_letter(move_a[0])) == face_from_letter(move_b[0])


def _after(cubies: CubieCube, moves: list[str]) -> CubieCube:
    """The cube after moves."""
    for move in moves:
        cubies = cubies.apply_move(move)
    return cubies


def _last(moves: list[str]) -> str | None:
    """The last move, if there is one."""
    return moves[-1] if moves else None
