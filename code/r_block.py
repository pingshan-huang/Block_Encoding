"""Framework-independent reversible implementation of lowercase r."""

from __future__ import annotations

import numpy as np

from rotation_codec import AnglePhaseCodec, RotationData
from state import SparseState, add_amplitude
from value import ValueOracle


class RBlock:
    """XOR a packed angle and phase into the workspace for each move and source."""

    def __init__(self, value_oracle: ValueOracle, codec: AnglePhaseCodec) -> None:
        self.value_oracle = value_oracle
        self.model = value_oracle.model
        self.codec = codec
        self.words = np.zeros(
            (self.model.move_dim, self.model.system_dim),
            dtype=np.uint64,
        )
        for move in range(self.model.move_count):
            for x in range(self.model.system_dim):
                z = value_oracle.normalized_value(move, x)
                self.words[move, x] = codec.encode_value(z)

    @property
    def workspace_bits(self) -> int:
        return self.codec.workspace_bits

    def lookup_word(self, move: int, x: int) -> int:
        if not 0 <= move < self.model.move_dim:
            raise IndexError("move is out of range")
        if not 0 <= x < self.model.system_dim:
            raise IndexError("system state is out of range")
        return int(self.words[move, x])

    def decoded_rotation(self, move: int, x: int) -> RotationData:
        return self.codec.decode_word(self.lookup_word(move, x))

    def apply_basis(
        self, flag: int, workspace: int, move: int, x: int
    ) -> tuple[int, int, int, int]:
        return flag, workspace ^ self.lookup_word(move, x), move, x

    def apply(self, state: SparseState) -> SparseState:
        result: SparseState = {}
        for basis, amplitude in state.items():
            add_amplitude(result, self.apply_basis(*basis), amplitude)
        return result

    def apply_inverse(self, state: SparseState) -> SparseState:
        """A second XOR with the same word restores any initial workspace."""
        return self.apply(state)
