# NumPy sparse reference

The sparse implementation in `code/` evolves a dictionary keyed by (flag, packed word, move row, system basis state). The workspace word is an integer, so storing 28 angle/phase bits does not allocate a dense array of $2^{28}$ amplitudes. The number of occupied states still depends on the circuit. The accumulator in `code/state.py` drops combined amplitudes of magnitude at most $10^{-15}$.

Use the [root installation and run instructions](../README.md#installation). With the interpreter selected there, run the reference and its eight sparse tests from the repository root:

```powershell
& $python -B -X utf8 code/main.py
& $python -B -m unittest discover -s code -p test.py
```

Earlier repository history contains a Qrisp implementation. This reference uses NumPy. For the executable Qiskit circuit, its two interfaces and measured resources, see the [circuit review](qiskit_review.md).
