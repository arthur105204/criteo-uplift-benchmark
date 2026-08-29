# Kaggle Runtime Audit and Fix Specification

## Context

This repository is a standalone paper-style Criteo Uplift v2.1 benchmark.

It must run in:
1. Local environment
2. Kaggle notebook environment

The repository was recently moved from a subfolder into an independent repository.

Current Kaggle issues:

1. Project root discovery failed because notebook still assumed old folder structure.
2. Import path problems occurred after moving repository.
3. Missing dependencies:
   ModuleNotFoundError: No module named 'econml'

Perform a complete runtime audit and fix all deployment issues.

Do NOT change:
- model algorithms;
- causal methodology;
- evaluation formulas;
- hyperparameters;
- experiment design.

Only fix infrastructure/runtime/reproducibility issues.


==================================================
PHASE 1 — Repository structure audit
==================================================

Inspect:

- src/
- notebooks/
- requirements.txt
- README.md
- .gitignore


Confirm the repository can run as:

criteo-uplift-benchmark/

├── src/
│   ├── data.py
│   ├── models.py
│   ├── metrics.py
│   └── plotting.py
│
├── notebooks/
│   ├── 01_conversion_experiment.ipynb
│   ├── 02_visit_experiment.ipynb
│   └── 03_report.ipynb
│
├── requirements.txt
└── README.md


Remove all references to:

- lightweight_benchmark/
- old repository names;
- old output paths;
- local absolute paths.


==================================================
PHASE 2 — Project root detection audit
==================================================

Audit all notebooks.

The current bootstrap searches for:

src/data.py
and
notebooks/


Make project root detection robust.

Requirements:

Support:

Local:

./src/data.py


Kaggle:

/kaggle/input/<dataset-name>/src/data.py


Possible nested Kaggle upload:

/kaggle/input/<dataset-name>/<repo-name>/src/data.py


Implementation should:

- search recursively;
- find the first valid project root;
- insert it into sys.path;
- print detected root.


Example output:

Project root:
 /kaggle/input/criteo-uplift-benchmark-code


Then:

from src.data import ...
from src.models import ...


must work.


==================================================
PHASE 3 — Dependency audit
==================================================

Audit all imports in:

src/
notebooks/


Extract every third-party dependency.

Compare with:

requirements.txt


Current known missing dependency:

econml


Ensure requirements.txt contains:

- econml
- lightgbm
- pandas
- numpy
- scipy
- scikit-learn
- matplotlib
- seaborn
- jupyter


Do not over-add unnecessary packages.


Add a notebook dependency installation cell.

It should work in Kaggle:

!pip install -q -r requirements.txt


Do not install packages manually inside source files.


==================================================
PHASE 4 — Kaggle data path audit
==================================================

Audit data loading.

The dataset can exist in:

Local:

data/raw/criteo-uplift-v2.1.csv


Kaggle:

/kaggle/input/<dataset>/criteo-uplift-v2.1.csv


Implement a robust data path resolver.

Priority:

1. Explicit environment variable if provided.
2. Local data/raw.
3. Kaggle input search.
4. Fail with informative message.


Example:

Searching dataset...
Found:
 /kaggle/input/criteo-uplift-v21/criteo-uplift-v2.1.csv


Do not hardcode Kaggle username paths.


==================================================
PHASE 5 — Notebook execution audit
==================================================

Audit:

01_conversion_experiment.ipynb
02_visit_experiment.ipynb
03_report.ipynb


Verify:

A fresh Kaggle kernel can:

1. Install dependencies.
2. Locate code.
3. Locate dataset.
4. Import src.
5. Run all cells sequentially.


Check:

- hidden state dependency;
- variables created in previous notebook;
- stale outputs;
- undefined variables;
- wrong filenames.


Each notebook must run independently.


==================================================
PHASE 6 — Output path audit
==================================================

Ensure:

Conversion:

results/conversion/


Visit:

results/visit/


Report:

reads:

results/conversion/
results/visit/


No overwriting.


All paths must use pathlib.

No:

"C:\\Users\\..."
"/home/user/..."


==================================================
PHASE 7 — Runtime error simulation
==================================================

Run validation:

Local:

python -m compileall src


Notebook checks:

- nbformat validation;
- compile all code cells.


Run debug experiment:

Use real Criteo data.

Allowed:

SAMPLE_ROWS=50000


Validate:

- load_raw()
- preprocessing
- all four models
- metrics
- result writing


Do not use synthetic data.

The repository already contains real Criteo data.


==================================================
PHASE 8 — Kaggle-specific checks
==================================================

Ensure compatibility with Kaggle:

- Python 3.x
- notebook execution;
- no interactive prompts;
- no local file assumptions.


Check Causal Forest dependency:

from econml.grf import CausalForest


must import successfully after requirements installation.


==================================================
PHASE 9 — Documentation update
==================================================

Update README:

Add:

## Running on Kaggle

Steps:

1. Attach Criteo dataset.
2. Attach repository code dataset or clone repository.
3. Install requirements.
4. Run experiment notebook.


Explain:

Full population experiments are executed on Kaggle because Causal Forest is computationally intensive.


==================================================
PHASE 10 — Final validation report
==================================================

After fixes provide:

1. Files changed.
2. Runtime problems found.
3. Fixes applied.
4. Local validation results.
5. Kaggle readiness status.


Important:

Do not simplify methodology.

Do not reduce dataset size.

Do not replace Causal Forest.

Do not modify model logic.

The goal is a clean, reproducible paper benchmark repository.