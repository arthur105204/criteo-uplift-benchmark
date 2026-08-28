Read and execute the instructions in docs/kaggle_notebook_audit.md.

Do not make assumptions. First inspect the repository structure, all notebooks, src modules, and README.

Goal:
Make the lightweight Criteo uplift benchmark repository fully runnable on Kaggle from a clean environment.

The repository is a standalone paper-style benchmark implementation.
Do NOT reintroduce the previous engineering-heavy pipeline.
Do NOT add unnecessary abstraction, artifact systems, or production infrastructure.

Focus on:
- Kaggle reproducibility
- notebook correctness
- clean imports
- readable research workflow
- paper-style presentation


==================================================
PHASE 1 — Repository structure audit
==================================================

Inspect:

- src/
- notebooks/
- README.md
- requirements.txt
- .gitignore

Verify the expected structure:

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
├── results/
│
└── README.md


If notebook code still references:

- lightweight_benchmark/
- previous repository paths
- local Windows paths
- old outputs/
- old artifact directories

replace them.


==================================================
PHASE 2 — Kaggle path/import audit
==================================================

Audit every notebook first cells.

Current problem:

Notebook searches for:

lightweight_benchmark/src/data.py

but repository is now standalone.

Replace fragile root discovery.

Implement a simple robust Kaggle-compatible bootstrap.

Requirements:

- Detect project root automatically.
- Support:

/kaggle/input/<repo-name>/

local execution

Jupyter execution


Example:

PROJECT_ROOT must contain:

src/data.py


After detection:

sys.path.insert(0, str(PROJECT_ROOT))


Validate:

from src.data import *
from src.models import *
from src.metrics import *


No hidden import dependency.


==================================================
PHASE 3 — Notebook naming and workflow audit
==================================================

The final workflow should be:

Notebook 1:

01_conversion_experiment.ipynb

Purpose:
Benchmark uplift models using conversion outcome.


Notebook 2:

02_visit_experiment.ipynb

Purpose:
Benchmark uplift models using visit outcome.


Notebook 3:

03_report.ipynb

Purpose:
Read saved results only.

No training.

No dependency on Kaggle runtime.


Each experiment notebook must:

1. Load data
2. Define outcome
3. Train models
4. Evaluate metrics
5. Save results


==================================================
PHASE 4 — Output isolation audit
==================================================

Verify:

Conversion:

results/conversion/

Visit:

results/visit/


Each must contain:

metrics.csv

figures/


No overwrite.

No shared filename collision.


Every metrics row must include:

- outcome
- model
- model_type
- qini
- auuc
- uplift_at_10


==================================================
PHASE 5 — Scientific presentation audit
==================================================

Review markdown cells.

The notebook must clearly distinguish:


Response baseline:

P(Y|X)

Question:

"Who is likely to respond?"


Uplift models:

tau(X)

Question:

"Who responds because of treatment?"


Never write:

"best model"

without context.


Use:

"highest ranking score"

or

"strongest uplift ranking performance"


Required models:

- Response LightGBM
- T-Learner
- X-Learner
- Causal Forest


==================================================
PHASE 6 — Full population requirement
==================================================

Important:

Lightweight means simpler code,
NOT smaller dataset.

The benchmark should run on:

Criteo Uplift v2.1 full population

(~13.98M rows)


Do NOT silently keep:

SAMPLE_SIZE=200000


Sampling may exist only as:

debug option.


Default:

SAMPLE_ROWS=None


README must clearly state:

Full population experiments are executed on Kaggle due to computational requirements.


==================================================
PHASE 7 — Memory audit for Kaggle Free
==================================================

Review:

data loading

preprocessing

Causal Forest encoding


Requirements:

- float32 for continuous features
- int8 for binary outcomes/treatment
- categorical columns memory efficient
- avoid unnecessary dataframe copies
- gc.collect() after large intermediate objects


Do NOT change:

- model definitions
- evaluation formulas
- causal methodology


==================================================
PHASE 8 — Notebook formatting audit
==================================================

Fix:

- broken markdown rendering
- escaped characters:
  \\|
  \\_
- invalid LaTeX
- encoding issues
- broken tables


Ensure Kaggle displays:

- headings
- formulas
- tables
- figures

correctly.


==================================================
PHASE 9 — Execution validation
==================================================

Do not run full 14M benchmark locally if hardware is insufficient.

Instead validate:

1. compile notebooks
2. import all modules
3. run debug mode if available
4. confirm no missing paths


For Kaggle readiness verify:

- Run All should work after attaching dataset.
- No manual path edits required.


==================================================
PHASE 10 — Final deliverables
==================================================

After changes provide:

1. Files changed
2. Problems found
3. Notebook fixes
4. Kaggle execution instructions
5. Validation results


Important restrictions:

DO NOT:
- modify model algorithms
- change hyperparameters for better scores
- change metrics
- add unnecessary classes/frameworks
- merge with previous production pipeline


The final repository should look like a concise research benchmark accompanying a paper.