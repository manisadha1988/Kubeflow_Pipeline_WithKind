# Health Habits Classifier

Predicts whether a person's health status is **good** or **bad** from their
morning, afternoon and dinner food habits, exercise habit, and a few body and
sleep measurements.

The project covers the full loop: synthetic data generation, cleaning, feature
engineering, text embeddings, stratified train/test split, cross-validated model
selection, evaluation, and saved artifacts.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

health-habits generate-data   # writes data/raw/health_habits_raw.csv (5,000 rows)
health-habits train           # cleans, engineers, embeds, splits, trains, evaluates
health-habits all             # both steps, generating data only if it is missing

pytest                        # run the test suite
```

Equivalent without the console script: `python -m health_habits all`.

## Dataset

`data/raw/health_habits_raw.csv` has 5,000 rows and these columns:

| Column | Type | Example | Notes |
|---|---|---|---|
| `record_id` | text | `P001502` | Person or record identifier |
| `age` | int | `34` | 18–80 in clean data |
| `bmi` | float | `25.6` | Body-mass index |
| `sleep_hours` | float | `6.9` | Average nightly sleep |
| `morning_food` | category | `oatmeal_with_fruit` | Breakfast habit |
| `afternoon_food` | category | `dal_rice_and_vegetables` | Lunch habit |
| `dinner_food` | category | `grilled_fish_and_vegetables` | Dinner habit |
| `exercise_habit` | category | `running` | `sedentary`, `light_walk`, `yoga`, `sports`, `gym`, `running` |
| `health_status` | label | `good` / `bad` | Target |

The food options and their healthiness scores live in
[configs/catalog.yaml](configs/catalog.yaml).

The raw file is deliberately imperfect, as real data-entry is: about 3% of rows
have messy casing or whitespace, some meals are missing, some ages are
impossible (for example `-3`, `0`, `150`, `999`), some labels are missing, and
about 1% of rows are duplicates. The cleaning step handles all of these.

### How the labels were made

The health label comes from a transparent rule in
[data_generation.py](src/health_habits/data_generation.py) (`_health_signal`):
diet quality, exercise, BMI band, sleep, and age, plus random noise. The model
has to learn this relationship from the features, not from the rule itself.
Treat results as a demonstration of the pipeline, not as medical findings.

## Pipeline

```
raw CSV ──► clean ──► feature engineering ──► stratified split ──► train / CV ──► evaluate
                                                  │
                                    (fit on train only from here on)
                                    imputation, scaling, one-hot, text embeddings
```

| Stage | Module | What it does |
|---|---|---|
| Generate | `data_generation.py` | Creates the synthetic dataset, including realistic entry errors |
| Clean | `cleaning.py` | Normalises text, drops invalid labels and duplicates, nulls out-of-range values, fills missing meals with `unknown` |
| Features | `features.py` | Row-wise features: `diet_score`, `exercise_score`, `skipped_meals`, `bmi_category` |
| Split | `splitting.py` | Stratified train/test split (80/20 by default) |
| Embed | `embeddings.py` | TF-IDF + truncated SVD over each meal column, fitted inside the pipeline |
| Model | `modeling.py` | Preprocessor, candidate models, CV selection, test metrics |
| Orchestrate | `workflow.py` | Runs the stages in order and writes artifacts |

Leakage is prevented by construction. Anything that learns from data
(imputers, scalers, encoders, text vocabularies, SVD projections) lives inside
the scikit-learn `Pipeline`. It is fitted during cross-validation and on the
training set only, and the test set is touched once, for the final evaluation.

### Embeddings

Each meal is embedded with TF-IDF over word n-grams, then reduced to
`embedding.n_components` dimensions per meal column with truncated SVD. It runs
offline, deterministically, with no model download. To use a neural sentence
encoder instead, implement a class with the same `fit`/`transform` interface and
swap it in `modeling.build_preprocessor`.

### Model selection

The candidates listed in `model.candidates` are compared with stratified k-fold
cross-validation on the training set (ROC AUC). The best one is refitted on the
full training set, then evaluated once on the held-out test set.

## Outputs

| Path | Content |
|---|---|
| `data/raw/health_habits_raw.csv` | Raw synthetic dataset |
| `data/processed/health_habits_clean.csv` | Cleaned dataset (before feature engineering) |
| `artifacts/models/health_model.joblib` | Trained scikit-learn pipeline (preprocessing + model) |
| `artifacts/metrics.json` | Cleaning report, split sizes, CV results, test metrics, confusion matrix |

## Configuration

All tunable values are in [configs/config.yaml](configs/config.yaml): seed,
dataset size, dirty-data rate, cleaning ranges, test size, embedding size,
CV folds and candidate models. Pass another file with `--config path/to.yaml`.

## Project layout

```
.
├── configs/
│   ├── config.yaml          # all tunable settings
│   └── catalog.yaml         # food and exercise catalog with healthiness scores
├── data/
│   ├── raw/                 # generated raw dataset
│   └── processed/           # cleaned dataset
├── artifacts/               # trained model and metrics (generated)
├── src/health_habits/
│   ├── cli.py               # command-line interface
│   ├── config.py            # typed configuration loader and validation
│   ├── schema.py            # column names and labels (single source of truth)
│   ├── catalog.py           # food and exercise catalog
│   ├── data_generation.py   # synthetic dataset generator
│   ├── cleaning.py          # cleaning and cleaning report
│   ├── features.py          # engineered features
│   ├── embeddings.py        # TF-IDF + SVD text embedder (scikit-learn compatible)
│   ├── splitting.py         # stratified train/test split
│   ├── modeling.py          # preprocessor, candidate models, selection, evaluation
│   ├── workflow.py          # end-to-end orchestration
│   └── utils.py             # I/O helpers
└── tests/                   # unit and end-to-end tests
```

## Extending the project

- **New food or exercise option:** add it to `configs/catalog.yaml` with a score.
- **New column:** add its name to `schema.py`, clean it in `cleaning.py`, derive
  features in `features.py`, and add it to the matching feature group in
  `schema.py`. The tests will show what needs updating.
- **New model:** add a factory to `CANDIDATE_FACTORIES` in `modeling.py` and list
  its key under `model.candidates`.
- **Different split, folds or metric:** edit `configs/config.yaml`.

## Kubeflow Pipelines

The same stages run as a Kubeflow Pipelines (KFP v2) DAG. Each stage is a
component that runs in the project container image and calls the same library
functions as the local CLI.

```
generate_data → clean_data → engineer_features → split_data → tune_trial (×N, parallel) → select_best → train_final_model → evaluate_model
```

| Component | Inputs | Outputs |
|---|---|---|
| `generate_data` | config | raw dataset |
| `clean_data` | raw dataset | clean dataset, cleaning report |
| `engineer_features` | clean dataset | feature dataset |
| `split_data` | feature dataset | train and test datasets |
| `tune_trial` (one per trial, run in parallel) | train dataset, trial JSON | CV result JSON |
| `select_best` | all trial results | best trial JSON, tuning report (every trial, ranked) |
| `train_final_model` | train dataset, best trial | model refitted on all training rows |
| `evaluate_model` | model, test dataset | metrics; **fails the run** if ROC AUC < `min_roc_auc` |

Files:

| Path | Purpose |
|---|---|
| `Dockerfile` | Image used by every step (`health-habits:<version>`) |
| `src/health_habits/kubeflow/components.py` | One KFP component per stage |
| `src/health_habits/kubeflow/pipeline.py` | The pipeline DAG |
| `src/health_habits/kubeflow/runner.py` | Compile and submit commands |
| `kubeflow/health_habits_pipeline.yaml` | Compiled pipeline package |

### Saved image

A copy of the built image is kept in `DockerImage/health-habits-0.1.0.tar`
(checksum in `DockerImage/health-habits-0.1.0.tar.sha256`). To load it without
rebuilding:

```bash
shasum -a 256 -c DockerImage/health-habits-0.1.0.tar.sha256
docker load -i DockerImage/health-habits-0.1.0.tar
```

### Run it

```bash
pip install -e ".[kubeflow,dev]"

# 1. Build and push the image the steps run in
docker build -t <registry>/health-habits:0.1.0 .
docker push <registry>/health-habits:0.1.0

# 2. Compile the pipeline, pointing it at that image
HEALTH_HABITS_IMAGE=<registry>/health-habits:0.1.0 \
  python -m health_habits.kubeflow.runner compile

# 3. Submit a run
KFP_HOST=https://<your-kfp-endpoint> HEALTH_HABITS_IMAGE=<registry>/health-habits:0.1.0 \
  python -m health_habits.kubeflow.runner submit --experiment health-habits --min-roc-auc 0.85
```

You can also upload `kubeflow/health_habits_pipeline.yaml` through the Kubeflow UI.

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `HEALTH_HABITS_IMAGE` | `health-habits:0.1.0` | Image for every component (set at compile time) |
| `HEALTH_HABITS_CONFIG` | `/app/configs/config.yaml` | Config path inside the image (set at compile time) |
| `KFP_HOST` | none | Pipelines API URL, used by `submit` |
| `KFP_NAMESPACE` | none | Optional namespace for multi-user installs |

Pipeline parameters: `config_path` and `min_roc_auc` (default `0.8`).

Notes:
- The image must be reachable by the cluster, and its tag must match the value used at compile time.
- Data is generated inside the pipeline on every run. To train on your own data, replace `generate_data` with a component that reads your source, keeping the same output schema.
- Steps pass data as KFP artifacts (CSV, joblib model, JSON). They do not share a disk.
- The model is a joblib file. Only load artifacts that your own pipeline produced.

## Hyperparameter tuning

The search space is in [configs/config.yaml](configs/config.yaml) under
`tuning.grids`. Every combination becomes one trial. A model without a grid runs
once with its defaults.

```yaml
tuning:
  grids:
    random_forest:
      n_estimators: [200, 400]
      max_depth: [null, 8]
```

Each trial is scored by stratified k-fold cross-validation on the training set
only, so the test set is never used for choosing parameters. The best trial is
refitted on all training rows and evaluated once on the test set.

In Kubeflow, the trials are a `dsl.ParallelFor` fan-out: each trial is its own
pipeline task and shows up in the UI. The trial list is expanded when the
pipeline is compiled, so after editing the grid, run
`python -m health_habits.kubeflow.runner compile` and rebuild the image. The
selection report (every trial, ranked) is saved as the `select_best` step's
artifact.

Notes:
- Grids multiply quickly. The default grid has 19 trials, and each one runs its own pod.
- scikit-learn 1.10 deprecates `LogisticRegression(C=...)` in favour of `alpha`, which will be removed in 1.14. Update the logistic grid when the project moves to that version.

## Requirements

Python 3.10+ with pandas, NumPy, scikit-learn, PyYAML and joblib (declared in
`pyproject.toml`).
