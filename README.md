# TFIM Ground-State Representation and Observable Kernels

Computational scientific report for the QML course (QST CSIC Master, 2026–2027), studying the 1D transverse-field Ising model via MPS/DMRG2 (`quimb`) and comparing an observable Gram kernel against a classical Gaussian field kernel.

## Repository structure
- `report.ipynb`: Main codebook-style report covering Tasks 1.1–6.2.
- `data/`: Generated CSV tables (`simulations.csv`, `features.csv`, `kernel.csv`, `classical_kernel.csv`).
- `figures/`: Generated figures (`bond_dimension.png`, `kernel.png`, `kernel_comparison.png`).
- `requirements.txt`: Python dependencies.

## Reproduction
Tested with **Python 3.12.2** on Windows (`q.seed_rand(42)` fixed in the setup cell):

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Windows (CMD):        .venv\Scripts\activate.bat
# Linux / macOS:        source .venv/bin/activate
pip install -r requirements.txt
jupyter lab report.ipynb
```

Execute all cells sequentially (**Run → Run All Cells**) to regenerate every table in `data/` and every figure in `figures/`.