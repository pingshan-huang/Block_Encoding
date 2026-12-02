"""Framework-independent PREP block for the grouped PMR circuit."""

from __future__ import annotations

import numpy as np

from pmr_model import PMRModel
from state import SparseState, add_amplitude


class PrepBlock:
    """Prepare amplitudes sqrt(b_mu / alpha) in the move register."""

    def __init__(self, model: PMRModel) -> None:
        self.model = model

    def target_state(self) -> np.ndarray:
        return self.model.preparation_amplitudes()

    def unitary(self) -> np.ndarray:
        """Return a Householder unitary whose first column is the PREP state."""
        target = self.target_state()
        unitary = np.eye(self.model.move_dim, dtype=np.complex128)
        tail_norm = np.hypot.reduce(np.abs(target[1:]))
        if tail_norm == 0:
            return unitary

        # The Householder direction is |0> - target. Dividing it by tail_norm
        # gives this first entry without subtracting two nearly equal numbers:
        # (1 - target[0]) / tail_norm = tail_norm / (1 + target[0]).
        direction = -target
        direction[1:] /= tail_norm
        direction[0] = tail_norm / (1.0 + target[0])
        direction /= np.linalg.norm(direction)
        unitary -= 2.0 * np.outer(direction, direction.conj())
        return unitary

    def inverse(self) -> np.ndarray:
        return np.conjugate(self.unitary().T)

    def _apply_gate(self, state: SparseState, gate: np.ndarray) -> SparseState:
        """Apply a move-register gate to a sparse (f,b,m,x) state."""
        result: SparseState = {}
        for (flag, workspace, move, x), amplitude in state.items():
            for output_move in range(self.model.move_dim):
                factor = gate[output_move, move]
                if abs(factor) > 1e-15:
                    add_amplitude(
                        result,
                        (flag, workspace, output_move, x),
                        factor * amplitude,
                    )
        return result

    def apply(self, state: SparseState) -> SparseState:
        """Apply PREP to the move register."""
        return self._apply_gate(state, self.unitary())

    def apply_inverse(self, state: SparseState) -> SparseState:
        """Apply PREP dagger to the move register."""
        return self._apply_gate(state, self.inverse())
