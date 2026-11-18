# Grouped PMR block encoding

This research implementation constructs a quantum circuit whose all-zero-ancilla block approximates a centered, normalized Hamiltonian. PMR stands for **permutation matrix representation**. In the grouped qubit construction, each distinct bit flip carries a complex amplitude that can depend on the input basis state. Such a block can supply the Hamiltonian query in a quantum singular value transformation (QSVT) algorithm. This repository implements and checks the query itself on small systems.

The construction follows Fig. 5 in the research manuscript *Permutation matrix representation for quantum singular value transformation: grouped block encodings and direct matrix functions*. For the integration history and original resource measurements, see the [circuit review](doc/qiskit_review.md).

## Mathematical formulation

For an $n$-qubit system, $x$ labels a computational basis state, $\mu$ is a distinct $n$-bit mask, and $\oplus$ is bitwise XOR. The source coefficient $c_\mu(x)$ contributes to matrix row $x\oplus\mu$ and column $x$:

$$
H=\sum_{\mu,x} c_\mu(x)\,|x\oplus\mu\rangle\langle x|.
$$

Include the zero mask for the diagonal. The factory checks $|c_\mu(x\oplus\mu)-\overline{c_\mu(x)}|$ against a finite absolute tolerance (default $10^{-12}$, relative tolerance zero). Accepted residuals are retained. Subtract a real energy shift $s$ from the diagonal row to obtain centered coefficients $\tilde c_\mu(x)$. By default $s$ is the midpoint of the real diagonal range. Each nonnegative bound $b_\mu$ covers the largest centered magnitude in its row. Automatic bounds round up as needed for the stored floats. Supplied bounds must already cover the row.

$$
\alpha=\sum_\mu b_\mu>0,\qquad H_{\rm target}=\frac{H-sI}{\alpha},\qquad
(\langle0^a|\otimes I)U(|0^a\rangle\otimes I)\approx H_{\rm target}.
$$

Here $I$ is the system identity, $U$ is the complete circuit unitary, and $a$ counts the flag, lookup workspace, and move qubits. The tensor notation projects every ancillary qubit onto zero. The extractor uses their actual Qiskit positions. The approximation comes from storing angles and phases on finite grids.

## Architecture and repository structure

| Stage | Action |
| --- | --- |
| PREP | Prepare move-row amplitudes $\sqrt{b_\mu/\alpha}$, padding unused row labels with zero amplitude. |
| VALUE | Compute $v_\mu(x)=\tilde c_\mu(x)/b_\mu$ classically to synthesize the circuit. A zero bound requires an exactly zero row and returns zero VALUE. A zero row with a positive bound still contributes to $\alpha$. |
| Lowercase $r$ | XOR the packed angle and phase word for the move row and source into the workspace. |
| Uppercase $R$ | Rotate the flag by the decoded $\theta$ and apply the decoded phase $\phi$ on flag zero. Its success amplitude is $e^{i\phi}\cos(\theta/2)$, approximating VALUE. |
| $r^\dagger$ | Repeat the XOR lookup while the source is still available. This clears the initially zero workspace. |
| MOVE | Send the system state to $x\oplus\mu$ using the mask stored for that row. |
| $\mathrm{PREP}^\dagger$ | Undo move preparation. Projection onto zero contributes the second square root, giving each encoded coefficient weight $b_\mu/\alpha$. |

```text
code/
  pmr_model.py, value.py                         shared validation, normalization, VALUE
  main.py, state.py, prep.py, r_block.py,        NumPy sparse-state reference
  rotation_codec.py, flag_rotation.py, move.py
  qiskit_fig5.py, qiskit_oracles.py              function interface and shared circuit primitives
  requirements.txt, requirements-qiskit.txt, test.py
Block Encoding Circuit/
  main.py, inspect_oracle.py, test.py            modular builder, oracle inspector, original tests
  *_oracle.py, angle_phase_codec.py, model.py,   individual oracle interfaces and core adapters
  _shared_core.py, circuit_utils.py, requirements.txt
tests/
  test_pmr_{core,validation,ownership}.py       mathematical regressions
  test_qiskit_{circuit,modular}.py               primitive, block and integration checks
  benchmark_qiskit.py                            independently specified fixtures and resource counts
doc/
  README.md, qiskit_review.md                    sparse reference notes and circuit review
```

Use the function interface to build the whole circuit in one call. The modular interface exposes the same circuit as individually inspectable oracles. Both use the shared PMR model and Qiskit primitives. The NumPy reference instead evolves a dictionary of amplitudes keyed by (flag, workspace word, move row, system state).

## Installation

Run the following from the repository root in PowerShell with CPython 3.14 available. Use a fresh environment outside the checkout. The core and sparse reference require `numpy>=1.26,<2.5`. The optional Qiskit requirements include that same constraint and add `qiskit>=2.2,<3`.

```powershell
$venv = Join-Path ([IO.Path]::GetTempPath()) ('pmr-env-' + [guid]::NewGuid())
python3.14 -m venv $venv
$python = Join-Path $venv 'Scripts/python.exe'
& $python -m pip install -r code/requirements-qiskit.txt
& $python -m pip check
```

For a NumPy-only installation, use `code/requirements.txt` in the install command. The November 18 checkpoint used Windows x64, Python 3.14.7, NumPy 2.4.6 and Qiskit 2.6.2. To request those two package versions explicitly, append `numpy==2.4.6 qiskit==2.6.2` to the Qiskit install command. Keep the same PowerShell session for the commands below.

## Run and verify

```powershell
& $python -B -X utf8 code/main.py
& $python -B -X utf8 code/qiskit_fig5.py
& $python -B -X utf8 code/qiskit_fig5.py --theta-bits 1 --phase-bits 2 --draw
& $python -B -X utf8 code/qiskit_fig5.py --theta-bits 3 --phase-bits 4 --simulate
& $python -B -X utf8 'Block Encoding Circuit/main.py' --theta-bits 3 --phase-bits 4 --simulate
& $python -B -X utf8 'Block Encoding Circuit/inspect_oracle.py' all --theta-bits 1 --phase-bits 2
```

The inspector also accepts `value`, `prep`, `prep-dagger`, `r`, `R`, `r-dagger`, or `move`. Run the five suites explicitly because two standalone suites both use the filename `test.py`.

```powershell
& $python -B -m unittest discover -s tests -p 'test_pmr_*.py'
& $python -B -m unittest discover -s code -p test.py
& $python -B -m unittest discover -s 'Block Encoding Circuit' -p test.py
& $python -B -m unittest discover -s tests -p test_qiskit_circuit.py
& $python -B -m unittest discover -s tests -p test_qiskit_modular.py
```

For one bounded benchmark, run the following. For the complete three-version comparison in an unchanged checkout, use the [twelve-run PowerShell recipe](doc/qiskit_review.md#reproducing-the-comparison).

```powershell
$out = Join-Path ([IO.Path]::GetTempPath()) ('pmr-example-' + [guid]::NewGuid() + '.json')
& $python -B -X utf8 tests/benchmark_qiskit.py --source-root . --implementation monolithic --case example --theta-bits 3 --phase-bits 4 --repeats 5 --output $out
```

## One-system-qubit example

The example uses $H=\left(\begin{smallmatrix}1.5&0.3-0.4i\\0.3+0.4i&-0.5\end{smallmatrix}\right)$, masks 0 and 1, $s=0.5$ and $\alpha=1.5$. The represented bounds are 1 and 0.5000000000000001. The second covers the represented real and imaginary components conservatively.

All matrices below have diagonal $(2/3,-2/3)$ and lower-left entry $z$, with upper-right entry $\bar z$, to the displayed precision. The ideal target has $z=0.2+0.2666666667i$. The independently quantized references round $2\arccos|v|$ and $\arg(v)$ for each entry and then assemble the weighted XOR terms.

| Implementation | Theta + phase bits | Simulated $z$ | Spectral error to ideal | Spectral error to independently quantized target |
| --- | ---: | --- | ---: | ---: |
| NumPy sparse | 12 + 16 | 0.20000102 + 0.26666590i | 1.27724e-6 | 2.94e-16 |
| Qiskit, both interfaces | 3 + 4 | 0.23570226 + 0.23570226i | 0.04725935 | 4.49e-15 |

At 3+4 bits the conjugate off-diagonal phases round to $\pm\pi/4$. The independently quantized lower-left entry is $e^{i\pi/4}/3$ to floating-point precision. The two errors measure different things: the first includes angle rounding, while the second tests the circuit against those rounded angles. Extraction retains the raw zero-ancilla amplitudes and their phases.

## Current limitations

- For $M$ move rows and $n$ system qubits the classical table has $M2^n$ input coefficients. Reversible table loading and multi-controlled rotation synthesis remain costly.
- The bounded Qiskit example uses 10 qubits, including nine ancillas and seven workspace bits. With default 12+16 precision it uses 31 qubits. One dense complex128 statevector alone would need 32 GiB. The extractor's default guard is 16 qubits, with a separate 64 MiB output-block limit.
- In the sparse reference, amplitudes at or below $10^{-15}$ can be pruned. The shared codec represents the half-turn endpoint with an exact integer code. Its interior angle calculations still use floating point. The Qiskit codec restricts each field to 1–52 bits and the packed word to 64 bits. Float arithmetic limits useful precision near the endpoints.
- With Qiskit 2.6.2, sharing a control across several XOR targets changes logical gates from 46 to 50 and 135 to 154 versus the previously reviewed circuits. The cheaper decomposition reduces CX counts from 571 to 555 and from 2,110 to 1,902. The original circuits used 569 and 2,078 CXs. These measurements use two ideal, unrouted fixtures. Hardware execution and larger-scale performance remain open.
- The checkpoint establishes compatibility for the tested Windows environment. Other platforms and the full declared version ranges have not been surveyed.

## Contributors and provenance

The earlier NumPy implementation and sparse reference are documented in the repository history. The original teammate contribution supplies the function-based and modular Qiskit circuits on the [`Antonio` branch snapshot](https://github.com/pingshan-huang/Block_Encoding/tree/9b091ffdd2f4daec9b39bfe5fc1dc1b7c3f5d667). Work on `Zayar` strengthened normalization, numerical Hermiticity and array ownership, integrated both circuits, and added independent verification and control synthesis improvements. The [mathematical-core commit](https://github.com/pingshan-huang/Block_Encoding/commit/a23775993f9ddf7af7a7ca0239bb7fc8fe44ddbc) and [integration commit](https://github.com/pingshan-huang/Block_Encoding/commit/5861da95908184160fa5296a3914d667d204be26) record the attribution.
