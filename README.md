# Grouped PMR block encoding

In the **permutation matrix representation** (PMR), we group Hamiltonian entries by the bits that flip. A mask $\mu$ takes a basis state $x$ to $x\oplus\mu$. Its coefficient $c_\mu(x)$ can be different for each starting state. The zero mask holds the diagonal.

We build a circuit $U$ whose block with all $a$ helper qubits starting and ending in zero approximates a shifted, scaled Hamiltonian.

$$
(\langle 0^a|\otimes I)\,U\,(|0^a\rangle\otimes I) \approx (H-sI)/\alpha .
$$

We check Hermiticity within tolerance and subtract the energy shift $s$ from the diagonal. Each centered row gets a bound $b_\mu$, and $\alpha$ is their sum. **PREP** gives each move probability $b_\mu/\alpha$. **VALUE** divides the centered coefficient by its bound (zero for a zero-bound row). The reversible lookup **r** loads its angle and phase, and **R** uses them to rotate the flag. We undo **r** before **MOVE** flips the system bits, then undo **PREP**.

## Where to start

- `code/main.py` runs the NumPy sparse reference. The shared model and VALUE calculation live in `code/pmr_model.py` and `code/value.py`.
- `code/qiskit_fig5.py` builds the Qiskit circuit in one call. `Block Encoding Circuit/main.py` exposes the same construction as separate oracles. Both use `code/qiskit_oracles.py`.
- `tests/` contains regression tests and the benchmark driver. Each simulator directory also has a standalone test suite.

## Install and run

Open PowerShell in the repository root. These commands assume `python` runs Python 3.14.

```powershell
$envDir = Join-Path $env:TEMP ('pmr-env-' + [guid]::NewGuid())
python -m venv $envDir
$python = Join-Path $envDir 'Scripts/python.exe'
& $python -m pip install -r code/requirements-qiskit.txt numpy==2.4.6 qiskit==2.6.2 scipy==1.18.1
& $python -m pip check
```

For just the NumPy reference, use `code/requirements.txt` instead. The Qiskit demos below use a small workspace for statevector simulation.

```powershell
& $python -B -X utf8 code/main.py
& $python -B -X utf8 code/qiskit_fig5.py --theta-bits 3 --phase-bits 4 --simulate
& $python -B -X utf8 'Block Encoding Circuit/main.py' --theta-bits 3 --phase-bits 4 --simulate
& $python -B -X utf8 'Block Encoding Circuit/inspect_oracle.py' r --theta-bits 1 --phase-bits 2
```

## Tests and benchmarks

These three commands run all 106 tests.

```powershell
& $python -B -m unittest discover -s tests -p 'test_*.py'
& $python -B -m unittest discover -s code -p test.py
& $python -B -m unittest discover -s 'Block Encoding Circuit' -p test.py
```

Run one benchmark per interface and fixture. The JSON files record gate counts, depth, build times and block errors.

```powershell
$out = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ('pmr-bench-' + [guid]::NewGuid()))
foreach ($api in 'monolithic','modular') {
    foreach ($case in 'example','two_qubit') {
        $file = Join-Path $out.FullName "$api-$case.json"
        & $python -B tests/benchmark_qiskit.py --source-root . --implementation $api --case $case --theta-bits 3 --phase-bits 4 --repeats 21 --output $file
    }
}
```

At 3 angle bits and 4 phase bits, the one-system-qubit Qiskit block differs from the ideal target by **0.04726** in spectral norm. Against the independently quantized target the error is below **10⁻¹²** for both fixtures. With Qiskit 2.6.2, the one- and two-system-qubit circuits compile to **555 and 1,902 CX gates** (`u,cx` basis, optimization level 1, seed 7, no routing). These are small simulations. The lookup still enumerates one coefficient per move and system basis state.
