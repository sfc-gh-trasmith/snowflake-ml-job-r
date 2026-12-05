"""Submit the R training workload as a Snowflake ML Job on the custom R runtime (CRE), using @remote.

Usage:  SNOWFLAKE_CONNECTION_NAME=<conn> python src/submit_job.py
"""

import os

from snowflake.ml.jobs import remote

from snowpark_session import create_snowpark_session

DATABASE, SCHEMA = "ML_DEMO", "R_ML_JOBS"
COMPUTE_POOL = "R_ML_JOBS_POOL"
CRE = "cre@R_RUNTIME_CRE"
JOB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "job")

session = create_snowpark_session()
session.use_database(DATABASE)
session.use_schema(SCHEMA)


# The function is pickled and runs in the container; the files it needs ride along via imports:
# .py files are zipped onto sys.path (import main, import r_model), train.R lands as-is in the payload dir.
@remote(
    COMPUTE_POOL,
    stage_name=f"@{DATABASE}.{SCHEMA}.JOB_STAGE/payload",
    runtime_environment=CRE,
    imports=[os.path.join(JOB_DIR, f) for f in ("main.py", "r_model.py", "train.R")],
    session=session,
)
def train_r_model(
    source_table: str,
    target: str,
    output_schema: str,
    model_stage: str,
    trees: int = 300,
    model_name: str | None = None,
) -> dict:
    import main

    return main.train(source_table, target, output_schema, model_stage, trees, model_name)


if __name__ == "__main__":
    job = train_r_model(
        f"{DATABASE}.{SCHEMA}.MEMBER_CHURN",
        "CHURN",
        f"{DATABASE}.{SCHEMA}",
        f"@{DATABASE}.{SCHEMA}.JOB_STAGE/models",
        trees=300,
        model_name="R_MEMBER_CHURN_RF",
    )
    print(f"Submitted job {job.id} on {COMPUTE_POOL} with {CRE}")
    status = job.wait()
    print(f"Final status: {status}")
    print("----- job logs -----")
    print(job.get_logs())
    if status != "DONE":
        raise SystemExit(1)
    print("Result:", job.result())
