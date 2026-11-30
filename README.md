# Scam Message Checker (research prototype)

This repository contains a research prototype for classifying SMS messages and
testing a detector for text obfuscation. It includes a Streamlit interface, data
preparation scripts, model training and evaluation scripts, and annotation
utilities.

This is not a production service or a validated consumer safety tool. Some
source labels are provisional, and results should be interpreted in light of
the data and study limitations described in the generated reports.

## Requirements

- Python 3.10 or newer
- Git
- The input datasets described below (not included in this repository)

Use a virtual environment so the project dependencies stay separate from your
system Python. The environment directory is named `.venv` and is ignored by
Git.

### Windows (PowerShell)

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, you can install and run through
the environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

When finished, leave the environment with:

```powershell
deactivate
```

### macOS and Linux

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

When finished, leave the environment with:

```bash
deactivate
```

If you open a new terminal, activate `.venv` again before running project
commands.

## Input data

Obtain each dataset from its original source and follow its license and
redistribution terms. The datasets are intentionally not committed to this
repository. Create a local `data/` directory and place the files there using
these exact names:

| File | Used by |
| --- | --- |
| `SMSSpamCollection` | Required by both training workflows |
| `SPAM_SMS.csv` | Optional for the legacy workflow; required for the three-source workflow |
| `tagalog-sms.xlsx` | Required for building the three-source master dataset |

The scripts expect the UCI `SMSSpamCollection` file as a tab-separated file
without a header. The Kaggle CSV is expected to contain a `text` column. The
three-source builder reads the Excel file with pandas.

The generated `data/master_dataset.csv` contains raw message text and is
intended to remain local. The masked `data/master_dataset_shareable.csv` is
also ignored by Git; masking does not by itself establish that a dataset is
safe or licensed to redistribute.

## Workflows

Run commands from the repository root, with `.venv` activated.

### Recommended: three-source master workflow

After placing all three input files in `data/`, run:

```bash
python build_master.py
python run_master.py
python eval_indicators.py
python report_master.py
```

`build_master.py` constructs the master dataset, initial annotation materials,
and data reports. `run_master.py` verifies the data, trains and evaluates the
models, and saves the trained model. `eval_indicators.py` benchmarks the
obfuscation detector. `report_master.py` generates the master dataset report.

The labels produced during data construction are provisional until human
annotation and adjudication are complete. See [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md)
before conducting annotation.

### Legacy: two-source proof of concept

To run the older UCI/Kaggle workflow without building the three-source master:

```bash
python run_poc.py
```

This workflow requires `SMSSpamCollection`; `SPAM_SMS.csv` is optional, but
without it the run is UCI-only and is not equivalent to the full study. Both
training workflows write `artifacts/pipeline_D.joblib`, so running one after
the other replaces the model used by the app.

### Validate input data

To run the input checks without training:

```bash
python verify_data.py
```

The check writes its report and supporting tables under `results/`. A non-zero
exit code indicates blocking validation failures.

## Run the Streamlit app

Train a model using one of the workflows above, then start the app:

```bash
python -m streamlit run app.py
```

Streamlit prints a local URL in the terminal. The app provides a **Check a
message** page and a **Researcher view** with technical details. To hide the
Researcher view for a demo:

PowerShell:

```powershell
$env:HIDE_RESEARCHER_VIEW = "1"
python -m streamlit run app.py
```

macOS/Linux:

```bash
HIDE_RESEARCHER_VIEW=1 python -m streamlit run app.py
```

This option only hides the page; it is not an authentication or access-control
mechanism.

## Repository contents and generated files

- `poc/` — data-loading, model, indicator, and obfuscation code
- `build_master.py`, `run_master.py`, `run_poc.py` — data preparation and training workflows
- `verify_data.py`, `eval_indicators.py`, `report_*.py` — validation, evaluation, and reporting
- `annotation_tools.py`, `annotate_app.py` — annotation utilities
- `app.py`, `user_page.py`, `researcher_page.py` — Streamlit application
- `requirements.txt` — Python dependencies

Generated datasets, annotation sheets, results, trained models, local input
data, virtual environments, and Python cache files are excluded by
[.gitignore](.gitignore). Keep those files locally and regenerate them with the
scripts when needed. Before pushing any data or generated output intentionally,
review its contents, privacy implications, and redistribution rights.

## Reproducibility

The scripts use fixed random seeds for dataset splits and generated
obfuscation variants. Reproducibility can still depend on the input dataset
versions and installed package versions; dependencies are currently listed
without version pins.
