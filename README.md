# R on Snowflake: ML Jobs with Custom Runtime Image

Run R ML workloads (tidymodels/ranger/xgboost/glmnet) as Snowflake ML Jobs using a custom
runtime image registered as a Custom Runtime Environment (CRE). The job is submitted with the
`@remote` decorator.

```
image/Dockerfile        Snowflake Container Runtime base + R 4.6 (r2u binary CRAN pkgs) + rpy2
src/submit_job.py       @remote(..., runtime_environment="cre@R_RUNTIME_CRE", imports=[...]) train_r_model()
src/job/main.py         train(): Snowpark I/O -> Rscript train.R -> write results back -> log model
src/job/train.R         Pure R tidymodels random forest (Parquet in; preds/metrics/model.rds out)
src/job/r_model.py      RModel CustomModel (rpy2) for the Model Registry
src/batch_score.py      mv.run_batch on the registered model -> R_BATCH_SCORES
src/snowpark_session.py Local session helper (connections.toml)
docs/docs.html          Architecture + how the pieces map to Snowflake objects
```

## Objects (ML_DEMO.R_ML_JOBS)
Image repo `R_IMAGES`, stage `JOB_STAGE`, CRE `R_RUNTIME_CRE`, pool `R_ML_JOBS_POOL`,
input `MEMBER_CHURN`, outputs `R_PREDICTIONS`, `R_MODEL_METRICS`, `@JOB_STAGE/models/<run_id>/model.rds`,
model `R_MEMBER_CHURN_RF`, batch output `R_BATCH_SCORES`.

## Build / push / register
```bash
REG=$(snow spcs image-registry url); snow spcs image-registry login
docker build --platform linux/amd64 --build-arg REGISTRY=$REG -t r-runtime:v1 image/
snow custom-image validate r-runtime:v1
docker tag r-runtime:v1 $REG/ml_demo/r_ml_jobs/r_images/r-runtime:v1
docker push $REG/ml_demo/r_ml_jobs/r_images/r-runtime:v1
```
```sql
-- Server-side validation runs on SYSTEM_COMPUTE_POOL_CPU (must exist)
CREATE OR REPLACE CUSTOM RUNTIME ENVIRONMENT R_RUNTIME_CRE
  IMAGE_PATH = '/ml_demo/r_ml_jobs/r_images/r-runtime:v1' BASE_IMAGE_TYPE = CPU;
```
Changing the image requires a new tag + recreating the CRE (job submission checks the image digest).

## Run
```bash
uv sync                                                        # Python 3.12 + snowflake-ml-python (pyproject.toml)
SNOWFLAKE_CONNECTION_NAME=<your_connection> uv run python src/submit_job.py    # train + register
SNOWFLAKE_CONNECTION_NAME=<your_connection> uv run python src/batch_score.py   # score latest version
```
The local Python minor version must match the image (3.12): `@remote` pickles the function.

## How @remote ships the code
Calling `train_r_model(...)` uploads to `@JOB_STAGE/payload/train_r_model_<id>/` and starts the job:

```
app/func.py             generated entrypoint holding the pickled train_r_model function
app/main.py.zip         imports: .py files are zipped and put on sys.path  -> `import main`
app/r_model.py.zip                                                         -> `import r_model`
app/train.R             imports: non-Python files are copied as-is (job cwd = app/)
system/                 ML Jobs launcher scripts
output/<JOB_ID>/mljob_result   return value read by job.result()
```
Two consequences handled in `main.py`: `train.R` is found in the job's working directory (not next to
`main.py`, which is inside a zip), and `r_model.py` is written back out to a real file before
`log_model(code_paths=...)`, since the registry needs a file path.

## Adding R packages
Add `r-cran-<pkg>` to the apt line (fast, binary), or `Rscript -e 'install.packages(...)'`
for anything not in r2u. Rebuild with a new tag, push, recreate the CRE.
