from functools import cache

from cube.cfop.algorithms import OLL, PLL, expand, simplify
from cube.cfop.stages import is_f2l_solved, is_oll_solved, is_pll_solved
from cube.cubies import CubieCube

AUF = ([], ["U"], ["U2"], ["U'"])


def solve_oll(cubies: CubieCube) -> tuple[str | None, list[str]]:
    """The OLL case name (None if no algorithm is needed) and its shortest moves."""
    if not is_f2l_solved(cubies):
        raise ValueError("F2L is not solved.")

    best = None
    for name, alg in [(None, []), *_expanded(tuple(OLL.items()))]:
        for before in AUF:
            moves = simplify(before + alg)
            if is_oll_solved(_after(cubies, moves)) and _shorter(moves, best):
                best = (name, moves)
    if best is None:
        raise ValueError("No OLL algorithm fits this cube.")
    return best


def solve_pll(cubies: CubieCube) -> tuple[str | None, list[str]]:
    """The PLL case name (None if no algorithm is needed) and its shortest moves."""
    if not is_oll_solved(cubies):
        raise ValueError("OLL is not solved.")

    best = None
    for name, alg in [(None, []), *_expanded(tuple(PLL.items()))]:
        for before in AUF:
            for after in AUF:
                moves = simplify(before + alg + after)
                if is_pll_solved(_after(cubies, moves)) and _shorter(moves, best):
                    best = (name, moves)
    if best is None:
        raise ValueError("No PLL algorithm fits this cube.")
    return best


@cache
def _expanded(
    algorithms: tuple[tuple[str, str], ...],
) -> list[tuple[str, list[str]]]:
    """Each named algorithm as outer face turns."""
    return [(name, expand(alg)) for name, alg in algorithms]


def _after(cubies: CubieCube, moves: list[str]) -> CubieCube:
    """The cube after moves."""
    for move in moves:
        cubies = cubies.apply_move(move)
    return cubies


def _shorter(moves: list[str], best: tuple[str | None, list[str]] | None) -> bool:
    """Whether moves beats the best so far."""
    return best is None or len(moves) < len(best[1])
