"""Batch-score MEMBER_CHURN with the registered R model via job-based batch inference (SPCS).

Usage:  SNOWFLAKE_CONNECTION_NAME=<conn> python batch_score.py [VERSION]   (default: latest)
"""

import sys

# snowflake-ml-python 2.11 location (older docs: snowflake.ml.model.batch)
from snowflake.ml.model._client.model.batch_inference_job_specs import OutputSpec, SaveMode
from snowflake.ml.registry import Registry

from snowpark_session import create_snowpark_session

DATABASE, SCHEMA = "ML_DEMO", "R_ML_JOBS"
MODEL, POOL = "R_MEMBER_CHURN_RF", "R_ML_JOBS_POOL"
OUT = f"@{DATABASE}.{SCHEMA}.JOB_STAGE/batch_output/"

session = create_snowpark_session()
session.use_database(DATABASE)
session.use_schema(SCHEMA)

m = Registry(session=session, database_name=DATABASE, schema_name=SCHEMA).get_model(MODEL)
mv = m.version(sys.argv[1]) if len(sys.argv) > 1 else m.last()
print(f"Scoring with {MODEL} {mv.version_name}")

X = session.table(f"{DATABASE}.{SCHEMA}.MEMBER_CHURN").select(
    "ID", "AGE", "TENURE_MONTHS", "CLAIMS_12M", "MONTHLY_PREMIUM", "SUPPORT_CALLS"
)
job = mv.run_batch(X=X, compute_pool=POOL, output_spec=OutputSpec(stage_location=OUT, mode=SaveMode.OVERWRITE))
print(f"Batch job {job.id} submitted")
status = job.wait()
print(f"Status: {status}")
if status != "DONE":
    print(job.get_logs())
    raise SystemExit(1)

# run_batch writes to OUT/<job_name>/; read only this job's files, not earlier runs under OUT
res = session.read.option("pattern", ".*\\.parquet").parquet(f"{OUT}{job.name}/")
res.write.save_as_table(f"{DATABASE}.{SCHEMA}.R_BATCH_SCORES", mode="overwrite")
print(f"Wrote {res.count()} rows to {DATABASE}.{SCHEMA}.R_BATCH_SCORES")
res.show(5)
