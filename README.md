# Grouped PMR block encoding

## Overview

A Hamiltonian can connect `00` to `10` and `01` to `11` by flipping the same bit. The two transitions can have different complex amplitudes. In the **permutation matrix representation (PMR)** we use here, we group transitions by which bits flip and keep a coefficient for each starting state.

We build and test a Qiskit circuit that encodes a shifted, scaled Hamiltonian. This is one building block for quantum singular value transformation (QSVT). Our circuit follows Fig. 5 of *Permutation matrix representation for quantum singular value transformation: grouped block encodings and direct matrix functions*.

$$
(\langle 0^a|\otimes I)\,U\,(|0^a\rangle\otimes I) \approx \frac{H-sI}{\alpha}.
$$

The left side picks out the part of our circuit $U$ where all $a$ helper qubits start and end in zero. On the right, we subtract an energy shift $s$ from the diagonal of the Hamiltonian $H$, then divide by a positive scale $\alpha$. $I$ is the system identity.

## How it works

1. **Prepare the coefficients.** An XOR mask records which bits each move flips. The zero mask holds the diagonal. We check Hermiticity within tolerance, center the diagonal, and find or verify a bound on each row’s coefficient magnitudes. These bounds add up to $\alpha$.
2. **Build the circuit.** PREP puts the moves in superposition with weights set by their bounds. VALUE divides each centered coefficient by its row bound. For a zero-bound row, all coefficients must be zero and VALUE returns zero directly. Lowercase `r` loads the corresponding angle and phase into a workspace. Uppercase `R` uses them to rotate a flag qubit. We undo `r` to clear the workspace, apply MOVE to flip the system bits, then undo PREP.
3. **Check the block.** We simulate each system basis input and collect the amplitudes where all helper qubits return to zero. Those amplitudes give one column at a time of the block we compare with $(H-sI)/\alpha$.

## Project structure

```text
code/
  pmr_model.py, value.py            Shared PMR validation and normalization
  main.py                           NumPy sparse simulator
  qiskit_fig5.py, qiskit_oracles.py  Function-based Qiskit circuit and shared gates
Block Encoding Circuit/
  main.py, inspect_oracle.py        Modular Qiskit circuit and oracle inspector
tests/                              Regression tests and benchmark_qiskit.py
doc/                                Sparse simulator notes and circuit review
```

The NumPy simulator tracks amplitudes directly. The two Qiskit interfaces build the same circuit. Our teammate contributed both interfaces on the [`Antonio` branch](https://github.com/pingshan-huang/Block_Encoding/tree/9b091ffdd2f4daec9b39bfe5fc1dc1b7c3f5d667). Work on `Zayar` strengthened the existing NumPy core and connected both circuits to it. [Mathematical-core changes](https://github.com/pingshan-huang/Block_Encoding/commit/a23775993f9ddf7af7a7ca0239bb7fc8fe44ddbc) · [Circuit integration](https://github.com/pingshan-huang/Block_Encoding/commit/5861da95908184160fa5296a3914d667d204be26)

<a name="installation"></a>

## Installation and usage

These PowerShell commands use the `Zayar` checkpoint. Start with Python 3.14 available as `python`. We tested on Windows with Python 3.14.7 and the package versions below.

```powershell
git clone --branch Zayar https://github.com/pingshan-huang/Block_Encoding.git
cd Block_Encoding
$venv = Join-Path $env:TEMP ('pmr-env-' + [guid]::NewGuid())
python -m venv $venv
$python = Join-Path $venv 'Scripts/python.exe'
& $python -m pip install -r code/requirements-qiskit.txt numpy==2.4.6 qiskit==2.6.2 scipy==1.18.1
& $python -m pip check
```

For just the NumPy reference, install `-r code/requirements.txt` instead. Run the examples from the repository root in the same PowerShell session.

```powershell
# Start with the sparse reference, then simulate the same Hamiltonian in Qiskit.
& $python -B -X utf8 code/main.py
& $python -B -X utf8 code/qiskit_fig5.py --theta-bits 3 --phase-bits 4 --simulate
& $python -B -X utf8 'Block Encoding Circuit/main.py' --theta-bits 3 --phase-bits 4 --simulate

# Draw a small circuit or inspect its reversible lookup on its own.
& $python -B -X utf8 code/qiskit_fig5.py --theta-bits 1 --phase-bits 2 --draw
& $python -B -X utf8 'Block Encoding Circuit/inspect_oracle.py' r --theta-bits 1 --phase-bits 2
```

Run all tests with these three commands. The last two pick up suites that live beside their implementations.

```powershell
& $python -B -m unittest discover -s tests -p 'test_*.py'
& $python -B -m unittest discover -s code -p test.py
& $python -B -m unittest discover -s 'Block Encoding Circuit' -p test.py
```

## Current results

<a name="one-system-qubit-example"></a>

All **104 tests passed**. In our one-system-qubit example, both Qiskit interfaces gave a spectral-norm error of **0.04725935** against the ideal target at 3 angle bits and 4 phase bits. That includes the error from rounding. To check the circuit itself, we independently built the matrix those rounded values should give. The error against that matrix was **4.49 × 10⁻¹⁵**.

<details>
<summary>One-qubit example in numbers</summary>

The input is `H = [[1.5, 0.3−0.4i], [0.3+0.4i, −0.5]]`, with shift 0.5 and scale 1.5. The target diagonal is `(2/3, −2/3)`. Its lower-left entry is about `0.2+0.26666667i`, and the upper-right entry is its complex conjugate. With 3+4 bits, the lower-left phase rounds to π/4 and the entry becomes `0.23570226+0.23570226i`. The separate NumPy sparse run at 12+16 bits gave `0.20000102+0.26666590i`, with an ideal-target error of 1.27724 × 10⁻⁶.

</details>

Sharing controls across target bits added a few logical gates but reduced CX counts and depth after transpilation. Each arrow compares the previously reviewed circuit with our current version. We compiled both with Qiskit 2.6.2 without hardware routing.

| System qubits | Transpiled CX gates | Transpiled depth |
| --- | ---: | ---: |
| 1 | 571 → 555 | 571 → 533 |
| 2 | 2,110 → 1,902 | 2,706 → 2,233 |

The circuit review includes the original implementation, compiler settings and commands to reproduce all three versions. [Benchmark results and reproduction steps](doc/qiskit_review.md#reproducing-the-comparison)

## Current limitations and future work

The lookup stores one coefficient for every move and system basis state. For $M$ moves on $n$ system qubits, that means $M\times 2^n$ entries. At default precision, the one-system-qubit example needs 31 total qubits, or 32 GiB for one dense statevector. The sparse reference uses less memory on this example and may prune amplitudes of magnitude 10⁻¹⁵ or smaller.

Our verification so far uses small simulations. We’d like to compile for a specific device and see whether the CX savings survive routing between connected qubits. We’d also like to try other reversible lookups, such as quantum read-only memory (QROM) or computing structured coefficients directly. We haven’t run these circuits on hardware.
