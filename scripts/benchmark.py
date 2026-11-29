"""Compare the app's solvers on the same scrambles and print a Markdown table."""

import argparse
import time
from dataclasses import dataclass, field

from backend.solvers import SolveFailed, Solver, available_solvers
from cube.state import Cube


@dataclass
class Result:
    """How one solver did on a set of scrambles."""

    label: str
    attempts: int = 0
    moves: list[int] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)

    @property
    def solved(self) -> int:
        return len(self.moves)


def run(solver: Solver, cubes: list[Cube], time_limit: float = 0.0) -> Result:
    """Solve every cube, checking each solution really solves it."""
    label = solver.label
    if solver.uses_time_limit:
        label += f", {time_limit:g} s"
    result = Result(label)

    for cube in cubes:
        result.attempts += 1
        start = time.perf_counter()
        try:
            moves = solver.solve(cube, time_limit)
        except SolveFailed:
            continue
        seconds = time.perf_counter() - start
        if not cube.apply_moves(moves).is_solved():
            raise AssertionError(f"{solver.name} gave a wrong solution: {moves}")
        result.moves.append(len(moves))
        result.seconds.append(seconds)

    return result


def table(results: list[Result]) -> str:
    """The results as a Markdown table."""
    lines = [
        "| Solver | Solved | Average moves | Most moves | Average time | Slowest |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        if result.solved:
            moves = f"{sum(result.moves) / result.solved:.1f} | {max(result.moves)}"
            seconds = (
                f"{sum(result.seconds) / result.solved:.2f} s"
                f" | {max(result.seconds):.2f} s"
            )
        else:
            moves, seconds = "- | -", "- | -"
        lines.append(
            f"| {result.label} | {result.solved}/{result.attempts}"
            f" | {moves} | {seconds} |"
        )
    return "\n".join(lines)


def _pre_run(solver: Solver) -> None:
    """Solve one easy cube so tables are built before timing starts."""
    try:
        solver.solve(Cube.scramble(5, seed=0), 0.0)
    except SolveFailed:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scrambles", type=int, default=100)
    parser.add_argument("--length", type=int, default=30, help="moves per scramble")
    parser.add_argument(
        "--limits",
        type=float,
        nargs="+",
        default=[0.1, 1.0],
        help="thinking times in seconds, for solvers that use one",
    )
    parser.add_argument("--solvers", nargs="+", help="solver names; default all")
    args = parser.parse_args()

    cubes = [Cube.scramble(args.length, seed=seed) for seed in range(args.scrambles)]
    solvers = available_solvers()
    names = args.solvers or list(solvers)

    results = []
    for name in names:
        solver = solvers[name]
        _pre_run(solver)
        for limit in args.limits if solver.uses_time_limit else [0.0]:
            print(f"Running {solver.label}...", flush=True)
            results.append(run(solver, cubes, limit))

    print()
    print(f"{args.scrambles} scrambles of {args.length} random moves each.")
    print()
    print(table(results))


if __name__ == "__main__":
    main()
