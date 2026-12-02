"""Unit tests for the framework-independent modular implementation."""

from __future__ import annotations

import unittest

import numpy as np

from flag_rotation import FlagRotationBlock
from main import build_fig5_circuit, example_model, run_column
from move import MoveBlock
from pmr_model import PMRModel
from prep import PrepBlock
from r_block import RBlock
from rotation_codec import AnglePhaseCodec
from value import ValueOracle


class CircuitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = example_model()
        self.value = ValueOracle(self.model)
        self.codec = AnglePhaseCodec(theta_bits=12, phase_bits=16)
        self.r = RBlock(self.value, self.codec)

    def assert_unitary(self, matrix: np.ndarray, atol: float = 1e-12) -> None:
        identity = np.eye(matrix.shape[0], dtype=np.complex128)
        self.assertTrue(np.allclose(matrix.conj().T @ matrix, identity, atol=atol))

    def test_zero_magnitude_uses_last_theta_code_without_touching_phase(self) -> None:
        """At wide precision zero must survive packing as a half-turn on the flag."""
        for theta_bits in (12, 52, 54, 63):
            with self.subTest(theta_bits=theta_bits):
                codec = AnglePhaseCodec(theta_bits=theta_bits, phase_bits=1)
                word = codec.encode_value(0j)
                self.assertEqual(codec.unpack(word), ((1 << theta_bits) - 1, 0))
                rotation = codec.decode_word(word)
                self.assertEqual(rotation.theta, np.pi)
                self.assertLess(abs(rotation.normalized_value), 1e-15)

    def test_prep(self) -> None:
        """PREP is unitary and its first column has the intended move amplitudes."""
        prep = PrepBlock(self.model)
        self.assert_unitary(prep.unitary())
        self.assertTrue(np.allclose(prep.unitary()[:, 0], prep.target_state()))

    def test_prep_preserves_tiny_move_amplitudes(self) -> None:
        """Resolve tiny PREP amplitudes even when the leading amplitude rounds to one."""
        for bound in (1e-18, np.nextafter(0.0, 1.0)):
            with self.subTest(bound=bound):
                model = PMRModel.from_coefficients(
                    1, [0, 1], [[1, -1], [0, 0]], bounds=[1, bound], shift=0,
                )
                unitary = PrepBlock(model).unitary()
                expected = np.array([1, np.sqrt(bound)])
                self.assertNotEqual(unitary[1, 0], 0)
                np.testing.assert_allclose(unitary[:, 0], expected, atol=0, rtol=1e-15)
                np.testing.assert_allclose(
                    unitary.conj().T @ unitary, np.eye(2), atol=1e-15, rtol=0
                )

    def test_value_is_normalized_and_centered(self) -> None:
        """The diagonal centers to opposite unit values and all magnitudes fit in one."""
        table = self.value.table()
        self.assertTrue(np.all(np.abs(table) <= 1.0 + 1e-12))
        self.assertTrue(np.allclose(table[0], [1.0, -1.0]))

    def test_r_and_r_dagger(self) -> None:
        """Applying the same XOR lookup twice restores the input."""
        for move in range(self.model.move_dim):
            for x in range(self.model.system_dim):
                basis = (0, 0, move, x)
                loaded = self.r.apply_basis(*basis)
                self.assertEqual(self.r.apply_basis(*loaded), basis)

    def test_flag_rotation_uses_decoded_value(self) -> None:
        """The flag gate is unitary and its zero amplitude matches the decoded word."""
        block = FlagRotationBlock(self.r)
        for move in range(self.model.move_count):
            for x in range(self.model.system_dim):
                data = self.r.decoded_rotation(move, x)
                gate = block.single_qubit_unitary(data)
                self.assert_unitary(gate)
                self.assertAlmostEqual(abs(gate[0, 0] - data.normalized_value), 0.0)

    def test_move(self) -> None:
        """The XOR permutation is unitary and is its own inverse."""
        move = MoveBlock(self.model)
        self.assert_unitary(move.unitary())
        self.assertTrue(np.allclose(move.unitary() @ move.unitary(), np.eye(move.local_dim)))

    def test_workspace_is_clean_after_r_inverse(self) -> None:
        """No occupied basis state retains a lookup word after uncomputation."""
        final_state = run_column(
            0,
            PrepBlock(self.model),
            self.r,
            FlagRotationBlock(self.r),
            MoveBlock(self.model),
        )
        self.assertTrue(all(workspace == 0 for _, workspace, _, _ in final_state))

    def test_complete_block_encoding(self) -> None:
        """The simulated block approximates the shifted and scaled example."""
        build = build_fig5_circuit(self.model)
        self.assertTrue(
            np.allclose(build.encoded_block, self.model.target_block(), atol=5e-5)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
