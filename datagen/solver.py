"""Common solver interface. A backend turns a spec spot into a spec label."""
from __future__ import annotations

from typing import Protocol


class Solver(Protocol):
    def solve(self, spot: dict) -> dict:
        """spec spot (docs/SPEC.md section 5) -> spec label (section 6)."""
        ...


def make_solver(name: str, **kw) -> Solver:
    if name == "engine":
        from adapters.gto_advisor import EngineSolver
        return EngineSolver(**kw)
    raise ValueError(f"unknown solver backend {name!r}. Implement `Solver.solve` for other backends "
                     "(e.g. postflop-solver or TexasSolver) and register them here.")
