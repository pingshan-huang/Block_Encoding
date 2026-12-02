"""VALUE oracle for normalized, centered PMR move amplitudes."""

from __future__ import annotations

import numpy as np

from pmr_model import PMRModel, _finite_real_array


class ValueOracle:
    """Classical VALUE table indexed by move row and source state.

    Each entry is the centered coefficient divided by its row bound, or zero
    for a zero bound. Weighting the rows by b_mu/alpha gives the coefficients
    of (H - shift*I)/alpha before any angle quantization or sparse pruning.
    Public table access returns an independent copy.
    """

    def __init__(self, model: PMRModel, *, atol: float = 1e-12) -> None:
        """Cache VALUE for a validated model. The absolute tolerance applies only
        to roundoff in the unit-magnitude check, independently of bound coverage.
        """
        self._model = model
        tolerance = _finite_real_array(atol, name="VALUE atol")
        if tolerance.ndim != 0 or tolerance < 0:
            raise ValueError("VALUE atol must be a finite nonnegative scalar")
        self._atol = float(tolerance)
        normalized = model.normalized_coefficients()
        if np.any(np.abs(normalized) > 1.0 + self._atol):
            raise ValueError("normalized VALUE output exceeds unit magnitude")
        self._normalized = normalized

    @property
    def model(self) -> PMRModel:
        """The model used to calculate the cached VALUE table."""
        return self._model

    @property
    def atol(self) -> float:
        """Tolerance used to check the normalized magnitude at construction."""
        return self._atol

    def normalized_value(self, move_index: int, x: int) -> complex:
        """Return one complex VALUE entry for a mask row and source state.

        ``move_index`` is the row's position, not the XOR mask itself. A
        zero-bound row returns zero. Indices outside the model's row or system
        range raise IndexError; padded move-register states aren't table rows.
        """
        if not 0 <= move_index < self.model.move_count:
            raise IndexError("move_index is outside the valid move list")
        if not 0 <= x < self.model.system_dim:
            raise IndexError("x is outside the system register")
        return complex(self._normalized[move_index, x])

    def table(self) -> np.ndarray:
        """Return a separate ``(move_count, system_dim)`` VALUE table.

        Rows follow the supplied masks, without padded move states. Changing
        the returned array won't affect the cache or later scalar lookups.
        """
        return self._normalized.copy()
