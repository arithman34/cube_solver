import pytest

from backend.solvers import SolveFailed, Solver, cfop_solver, kociemba_solver
from cube.state import Cube
from scripts.benchmark import Result, run, table


def _undo(cube: Cube, time_limit: float = 0.0) -> list[str]:
    if cube == Cube.solved().apply_moves("R U"):
        return ["U'", "R'"]
    if cube == Cube.solved().apply_moves("F"):
        return ["F'"]
    raise SolveFailed("No idea.")


def test_run_counts_moves_and_failures():
    cubes = [
        Cube.solved().apply_moves("R U"),
        Cube.solved().apply_moves("F"),
        Cube.solved().apply_moves("D"),
    ]
    result = run(Solver("undo", "Undo", _undo), cubes)

    assert result.label == "Undo"
    assert result.attempts == 3
    assert result.solved == 2
    assert result.moves == [2, 1]
    assert len(result.seconds) == 2


def test_run_rejects_a_wrong_solution():
    solver = Solver("wrong", "Wrong", lambda cube, time_limit: ["R"])
    with pytest.raises(AssertionError, match="wrong gave a wrong solution"):
        run(solver, [Cube.solved().apply_moves("U")])


def test_run_adds_the_time_limit_to_the_label():
    cubes = [Cube.scramble(10, seed=seed) for seed in range(2)]
    result = run(kociemba_solver(), cubes, 0.1)

    assert result.label == "Kociemba (two-phase), 0.1 s"
    assert result.solved == 2


def test_run_solves_scrambles_with_cfop():
    cubes = [Cube.scramble(20, seed=seed) for seed in range(2)]
    result = run(cfop_solver(), cubes)

    assert result.label == "CFOP (human)"
    assert result.solved == 2


def test_table():
    results = [
        Result("Fast", 2, [20, 22], [0.5, 1.25]),
        Result("Broken", 2),
    ]
    assert table(results) == (
        "| Solver | Solved | Average moves | Most moves | Average time | Slowest |\n"
        "|---|---|---|---|---|---|\n"
        "| Fast | 2/2 | 21.0 | 22 | 0.88 s | 1.25 s |\n"
        "| Broken | 0/2 | - | - | - | - |"
    )
