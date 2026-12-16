# Orbital gauge optimization for shot-efficient molecular force estimation

Code, records and paper source for *Orbital Gauge Optimization for Shot-Efficient Molecular Force Estimation on Quantum Computers* (submitted to IEEE QSys 2027).

The method adds orbital-rotation commutators Q_pq = [H, κ_pq] to each force operator. These terms have zero mean on any exact eigenstate, so they leave the force unchanged while lowering its shot variance. The coefficients come from a convex fit that uses a classical CISD state or pilot shots. Combined with shifted double factorisation, the method needs 1.3–3.2× fewer shots than the best of eight standard measurement schemes for every system tested except N2, over 121 geometries at 8–20 qubits (exact classical simulation).

## Layout

| Path | Contents |
| --- | --- |
| `src/gaugelib.py` | The method and all eight baselines |
| `src/run_v5.py` | Experiments (`python run_v5.py p1` … `p7`) |
| `src/make_v5.py`, `src/make_fig_v5.py` | Rebuild every table, quoted number and Fig. 2 from the records |
| `src/verify.py` | Recomputes random records from scratch and compares every number |
| `records.tar.gz` | One JSON record per geometry and experiment; unpacked to `records/` automatically on first use |
| `earlier/` | Scripts that produced the earlier records (`run_v4.py`; `v2/` with its own library) |
| `paper/` | LaTeX source (`main.tex` IEEE, `arxiv.tex`) and figures; `body.tex` holds placeholders that `make_v5.py` fills |
| `notebooks/` | Colab GPU notebooks and the benchmark notebook |

## Reproduce the paper's numbers

Python 3.11 or later.

```bash
pip install -r requirements.txt
cd src
OMP_NUM_THREADS=1 python make_v5.py      # writes paper/body_filled.tex and the tables
python make_fig_v5.py                    # writes paper/fig_practical.pdf
cd ../paper && latexmk -pdf main.tex
```

Check the records (a few minutes):

```bash
cd src && OMP_NUM_THREADS=1 python verify.py 3
```

Run single-threaded: with multithreaded BLAS the orientation of degenerate orbitals (the π pair of N2) can change between runs, which moves Pauli-scheme costs (Section VI-E of the paper).

## Rerun the experiments

`python run_v5.py p1` … `p7` writes new records to `records/` (or `$GAUGE_RECORDS`). The 18–20 qubit geometries take 2–15 minutes each.

The force-model files behind the learning-curve table (about 1.9 GB) are not included; `make_v5.py` reads `records/learning_curves.csv` instead.
