# R on Snowflake: ML Jobs with Custom Runtime Image

Run R ML workloads (tidymodels/ranger/xgboost/glmnet) as Snowflake ML Jobs using a custom
runtime image registered as a Custom Runtime Environment (CRE). The job is submitted with the
`@remote` decorator.

## 📋 Prerequisites

**Local tools**
- [Docker](https://docs.docker.com/get-docker/) (builds `linux/amd64` images)
- [Snowflake CLI](https://docs.snowflake.com/en/developer-guide/snowflake-cli/index) (`snow`) with a connection in `connections.toml`
- [uv](https://docs.astral.sh/uv/) and Python 3.12. The local Python minor version must match the image, because `@remote` pickles the function.

**Snowflake objects** (in `ML_DEMO.R_ML_JOBS`)

| Object | Name |
| --- | --- |
| Image repository | `R_IMAGES` |
| Stage | `JOB_STAGE` |
| Compute pool | `R_ML_JOBS_POOL` |
| Input table | `MEMBER_CHURN` |

`SYSTEM_COMPUTE_POOL_CPU` must also exist; CRE server-side validation runs on it.

## 🚀 Getting Started

### 1. Build and push the image
```bash
REG=$(snow spcs image-registry url); snow spcs image-registry login
docker build --platform linux/amd64 --build-arg REGISTRY=$REG -t r-runtime:v1 image/
snow custom-image validate r-runtime:v1
docker tag r-runtime:v1 $REG/ml_demo/r_ml_jobs/r_images/r-runtime:v1
docker push $REG/ml_demo/r_ml_jobs/r_images/r-runtime:v1
```

### 2. Register the CRE
```sql
CREATE OR REPLACE CUSTOM RUNTIME ENVIRONMENT R_RUNTIME_CRE
  IMAGE_PATH = '/ml_demo/r_ml_jobs/r_images/r-runtime:v1' BASE_IMAGE_TYPE = CPU;
```
Changing the image requires a new tag + recreating the CRE (job submission checks the image digest).

### 3. Install dependencies
```bash
uv sync   # Python 3.12 + snowflake-ml-python (pyproject.toml)
```

### 4. Train and register the model
```bash
SNOWFLAKE_CONNECTION_NAME=<your_connection> uv run python src/submit_job.py
```

### 5. Batch score
```bash
SNOWFLAKE_CONNECTION_NAME=<your_connection> uv run python src/batch_score.py   # scores latest version
```

### 6. Schedule (optional)
Deploys the `R_CHURN_PIPELINE` Task Graph (Mondays 6:00 AM America/Chicago):
`TRAIN_R_MODEL` (ML Job on the CRE) >> `BATCH_SCORE` (inference job on `VERSION = LAST`) >> `LOAD_SCORES` (-> `R_BATCH_SCORES`).
```bash
SNOWFLAKE_CONNECTION_NAME=<your_connection> uv run python src/pipeline.py [--run]   # --run also triggers one run now
```
Deploying resumes the graph, so the schedule is live immediately. The training payload is uploaded at deploy time:
re-run `pipeline.py` after changing `src/job/`. Pause with `ALTER TASK ML_DEMO.R_ML_JOBS.R_CHURN_PIPELINE SUSPEND;`.

### Outputs
| Output | Location |
| --- | --- |
| Predictions | `R_PREDICTIONS` |
| Metrics | `R_MODEL_METRICS` |
| Model artifact | `@JOB_STAGE/models/<run_id>/model.rds` |
| Registered model | `R_MEMBER_CHURN_RF` |
| Batch scores | `R_BATCH_SCORES` |

## Project Structure
```
.
├── image/
│   └── Dockerfile            # Container Runtime base + R 4.6 (r2u CRAN binaries) + rpy2
├── src/
│   ├── submit_job.py         # Submits train_r_model() via @remote on cre@R_RUNTIME_CRE
│   ├── batch_score.py        # mv.run_batch on the registered model -> R_BATCH_SCORES
│   ├── pipeline.py           # Weekly Task Graph: train -> batch score -> load R_BATCH_SCORES
│   ├── snowpark_session.py   # Local session helper (connections.toml)
│   └── job/                  # Shipped to the job via @remote imports
│       ├── main.py           # train(): read data -> run train.R -> write results -> log model
│       ├── train.R           # tidymodels random forest (Parquet in; preds/metrics/model.rds out)
│       └── r_model.py        # RModel CustomModel (rpy2) for the Model Registry
└── docs/
    └── docs.html             # Architecture and Snowflake object mapping
```

## How @remote ships the code
Calling `train_r_model(...)` uploads to `@JOB_STAGE/payload/train_r_model_<id>/` and starts the job:

```
@JOB_STAGE/payload/train_r_model_<id>/
├── app/                      # Job working directory
│   ├── func.py               # Generated entrypoint (pickled train_r_model)
│   ├── main.py.zip           # .py imports are zipped onto sys.path -> import main
│   ├── r_model.py.zip        #                                      -> import r_model
│   └── train.R               # Non-Python imports are copied as-is
├── system/                   # ML Jobs launcher scripts
└── output/
    └── <JOB_ID>/
        └── mljob_result      # Return value read by job.result()
```
Two consequences handled in `main.py`: `train.R` is found in the job's working directory (not next to
`main.py`, which is inside a zip), and `r_model.py` is written back out to a real file before
`log_model(code_paths=...)`, since the registry needs a file path.

## Adding R packages
Add `r-cran-<pkg>` to the apt line (fast, binary), or `Rscript -e 'install.packages(...)'`
for anything not in r2u. Rebuild with a new tag, push, recreate the CRE.
