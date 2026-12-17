# POC: Dual-Granularity Score-Fusion Linear SVM (Group 12)

1. Put `SMSSpamCollection` (UCI) and `SPAM_SMS.csv` (Kaggle) in `data/`.
2. `pip install -r requirements.txt`
3. `python build_master.py`, then `python run_master.py` (trains on the three-source master, ~1 min), then `python eval_indicators.py` (benchmarks the obfuscation detector and stores its tuned settings). `run_poc.py` is the older two-source run, kept for comparison  -> `results/*.csv`, `artifacts/pipeline_D.joblib` (about 1 min)
4. `python -m streamlit run app.py`  -> two pages: **Check a message** (plain language, for users) and **Researcher view** (benchmark, model card, data, CSV downloads). To hide the researcher page in a public demo: set `HIDE_RESEARCHER_VIEW=1` before launching.

Seed 42 for the fixed split and test variants; seed 43 for training augmentation; seed 44 for Configuration E validation variants.
If `SPAM_SMS.csv` is missing, the run is UCI-only and prints a warning.
All scored messages are real test-split messages (no hand-written data); only the obfuscated variants are simulated, by design.
Obfuscation uses custom functions (poc/obfuscate.py) that follow Table 7 limits; TextAttack is planned for the full study.
Kaggle messages are provisionally labelled scam; manual screening (manuscript 3.5.2) is not done in the POC.

## Master dataset (3 sources)
1. Put `SMSSpamCollection`, `SPAM_SMS.csv`, `tagalog-sms.xlsx` in `data/`.
2. `python build_master.py`  -> `data/master_dataset.csv` (raw text, keep LOCAL), `data/master_dataset_shareable.csv` (masked), `results/dedup_log.csv`, annotation sheets
3. `python report_master.py` -> `results/master_dataset_report.md`

`python run_master.py` keeps Configurations A-D and additionally trains adaptive Configuration E using validation-only scam variants (seed 44). Agreed `nondeceptive_promotion` labels are included as non-scam training examples while retaining their subtype for separate promotion false-positive rates. It reports E against a validation-tuned fixed-weight D' comparator, with a four-feature ablation and length/symbol shortcut control. Clean test metrics are grouped by source, language, and negative subtype; matched metrics are grouped by technique and source, with McNemar/Holm comparisons. E artifacts are saved under `artifacts/config_E*.pkl`; the researcher page can score E, while the public-facing checker remains on D. Remaining source/rule labels and unresolved annotations remain provisional.
Classes are provisional until the annotation sheets are completed (two annotators + adjudicator, Cohen's kappa >= 0.70).

For repeated experiments, run `python run_compliance_experiments.py --data data --seeds 42 43 44 45 46`. This evaluates five group-disjoint partitions, all five leave-one-obfuscation-technique-out cases (on split seed 42), a size-matched duplicate-data control, per-language FPR, paired McNemar/Holm tests, and phase runtime/peak-RSS measurements. Aggregate-only outputs are written to `results/compliance_experiments/`. These remain preliminary while the master labels are provisional.

## Split review annotation workflow
1. `python build_master.py`
2. `python split_review_set.py prepare --master data/master_dataset.csv --out annotation_split --annotators annotator1 annotator2`
3. Share the files under `annotation_split/annotators/` and collect returned files under `annotation_split/returned/<annotator>/`.
4. `python split_review_set.py merge --master data/master_dataset.csv --out annotation_split`
5. `python build_master.py` to apply completed human labels from `data/annotation_final.csv`, then rerun the model pipeline.

The split workflow writes:
- detailed results to `annotation_split/final/labels_by_uid.csv`
- adjudication work to `annotation_split/adjudicator/`
- canonical final class labels to `data/annotation_final.csv`

When both `.csv` and `.xlsx` versions exist, the merge workflow reads the most recently modified one so annotator edits in Excel are honored. Rows assigned to both annotators remain pending until both labels are present, and newly surfaced disagreements are appended without replacing existing adjudicator work.


.\.venv\Scripts\Activate.ps1
streamlit run app.py
streamlit run annotate_pp.py