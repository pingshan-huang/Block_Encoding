"""Sparse state representation shared by the block-encoding primitives."""

from __future__ import annotations

# Keys follow the register order (flag, packed word, move row, system state).
BasisState = tuple[int, int, int, int]
SparseState = dict[BasisState, complex]


def add_amplitude(
    state: SparseState,
    basis: BasisState,
    amplitude: complex,
    *,
    atol: float = 1e-15,
) -> None:
    """Sum paths to the same basis state and prune tiny combined amplitudes."""
    value = state.get(basis, 0.0j) + amplitude
    if abs(value) <= atol:
        state.pop(basis, None)
    else:
        state[basis] = value
