"""ML Job workload: Snowflake I/O in Python, modeling in R (custom runtime image).

Imported by the @remote function in submit_job.py and run inside the ML Job container:
1. Read the training table via Snowpark (in-account, no credentials: the job's session is injected)
2. Run train.R with Rscript, exchanging data as Parquet
3. Write predictions + metrics back to Snowflake tables and upload model.rds to a stage
4. Also exercises rpy2 to prove in-process Python -> R works in the image
"""

import inspect
import json
import os
import subprocess
import sys
import tempfile
import uuid
from datetime import UTC, datetime

import pandas as pd
from snowflake.snowpark import Session


def _job_file(name):
    """Locate a file shipped with the job. @remote zips .py imports, so this module's __file__
    is inside a zip; non-Python imports (train.R) land unzipped in the payload dir (the cwd)."""
    for d in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        path = os.path.join(d, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"{name} not found next to {__file__} or in {os.getcwd()}")


def train(source_table, target, output_schema, model_stage, trees=300, model_name=None):
    """Train the R model and write outputs. output_schema is DB.SCHEMA, model_stage is @DB.SCHEMA.STAGE/path.
    If model_name is set, the model is also logged to the Model Registry. Returns the metrics dict."""
    session = Session.builder.getOrCreate()
    run_id = os.environ.get("SNOWFLAKE_SERVICE_NAME", uuid.uuid4().hex[:12])
    print(f"run_id={run_id}")

    import rpy2.robjects as ro  # in-process R via rpy2

    print("rpy2 ->", ro.r("R.version.string")[0])

    work = tempfile.mkdtemp()
    in_path, out_dir = os.path.join(work, "input.parquet"), os.path.join(work, "out")
    df = session.table(source_table).to_pandas()
    df.to_parquet(in_path, index=False)
    print(f"Pulled {len(df)} rows from {source_table}")

    subprocess.run(
        ["Rscript", _job_file("train.R"), in_path, out_dir, target, str(trees)],
        check=True,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )

    db, schema = output_schema.split(".")
    preds = pd.read_parquet(os.path.join(out_dir, "predictions.parquet"))
    preds["RUN_ID"] = run_id
    session.write_pandas(preds, "R_PREDICTIONS", database=db, schema=schema, auto_create_table=True, overwrite=False)

    with open(os.path.join(out_dir, "metrics.json")) as f:
        metrics = json.load(f)
    session.sql(
        f"CREATE TABLE IF NOT EXISTS {output_schema}.R_MODEL_METRICS "
        "(RUN_ID STRING, RUN_TS TIMESTAMP_TZ, METRICS VARIANT)"
    ).collect()
    session.sql(
        f"INSERT INTO {output_schema}.R_MODEL_METRICS SELECT ?, ?, PARSE_JSON(?)",
        params=[run_id, datetime.now(UTC).isoformat(), json.dumps(metrics)],
    ).collect()

    model_rds = os.path.join(out_dir, "model.rds")
    session.file.put(model_rds, f"{model_stage}/{run_id}", auto_compress=False, overwrite=True)

    if model_name:
        metrics["model_version"] = register_model(
            session, db, schema, target, model_name, df, model_rds, metrics, run_id
        )
    print(f"Done. metrics={metrics}")
    return metrics


def register_model(session, db, schema, target, model_name, df, model_rds, metrics, run_id):
    """Log the R model to the Snowflake Model Registry as an rpy2-backed CustomModel. Returns the version name."""
    from snowflake.ml.model import custom_model
    from snowflake.ml.registry import Registry

    import r_model
    from r_model import R_CONDA_DEPS, RModel

    # log_model needs r_model.py as a real file; under @remote it is only available inside a zip
    r_model_py = r_model.__file__
    if not os.path.isfile(r_model_py):
        r_model_py = os.path.join(tempfile.mkdtemp(), "r_model.py")
        with open(r_model_py, "w") as f:
            f.write(inspect.getsource(r_model))

    features = df.drop(columns=[c for c in ("ID", target) if c in df.columns])
    model = RModel(custom_model.ModelContext(model_rds=model_rds))
    sample_out = model.predict(features.head(5))  # sanity check the wrapper before logging
    print("Wrapper predict OK:\n", sample_out)

    reg = Registry(session=session, database_name=db, schema_name=schema)
    version = f"V_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    mv = reg.log_model(
        model,
        model_name=model_name,
        version_name=version,
        sample_input_data=features.head(50),
        conda_dependencies=R_CONDA_DEPS,
        target_platforms=["SNOWPARK_CONTAINER_SERVICES"],  # R isn't available in warehouse Python
        code_paths=[r_model_py],
        comment=f"R tidymodels random forest trained in ML Job {run_id}",
    )
    for k in ("accuracy", "roc_auc", "n_train", "n_test", "trees"):
        mv.set_metric(k, metrics[k])
    mv.set_metric("ml_job_run_id", run_id)
    mv.set_metric("r_version", metrics["r_version"])
    print(f"Registered {db}.{schema}.{model_name} version {version}")
    return version
