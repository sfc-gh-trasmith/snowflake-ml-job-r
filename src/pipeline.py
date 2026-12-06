"""Weekly Task Graph: retrain the R model on the CRE, batch-score MEMBER_CHURN with it, load the scores.

    TRAIN_R_MODEL (ML Job on cre@R_RUNTIME_CRE) >> BATCH_SCORE (inference job, VERSION = LAST) >> LOAD_SCORES

Usage:  SNOWFLAKE_CONNECTION_NAME=<conn> python src/pipeline.py [--run]   (--run also triggers one run now)
"""

import json
import os
import re
import sys

from snowflake.core import Root
from snowflake.core.task import Cron
from snowflake.core.task.dagv1 import DAG, DAGOperation, DAGTask
from snowflake.ml.jobs import remote
from snowflake.ml.model.batch_inference import BatchInferenceTask, OutputSpec
from snowflake.ml.registry import Registry
from snowflake.snowpark import Session

from snowpark_session import create_snowpark_session

DATABASE, SCHEMA, WAREHOUSE = "ML_DEMO", "R_ML_JOBS", "COMPUTE_WH"
COMPUTE_POOL = "R_ML_JOBS_POOL"
CRE = "cre@R_RUNTIME_CRE"
MODEL = "R_MEMBER_CHURN_RF"
STAGE = f"@{DATABASE}.{SCHEMA}.JOB_STAGE"
DAG_NAME = "R_CHURN_PIPELINE"
SCHEDULE = Cron("0 6 * * 1", "America/Chicago")  # Mondays 6:00 AM Central
FEATURES = "ID, AGE, TENURE_MONTHS, CLAIMS_12M, MONTHLY_PREMIUM, SUPPORT_CALLS"
JOB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "job")

session = create_snowpark_session()
session.use_database(DATABASE)
session.use_schema(SCHEMA)
session.use_warehouse(WAREHOUSE)


# Same workload as submit_job.py, but argument-free: a DAG task can't pass call arguments.
# The payload is uploaded once at deploy time; each scheduled run re-executes it.
@remote(
    COMPUTE_POOL,
    stage_name=f"{STAGE}/payload",
    runtime_environment=CRE,
    imports=[os.path.join(JOB_DIR, f) for f in ("main.py", "r_model.py", "train.R")],
    session=session,
)
def train_r_model_task() -> None:
    import main

    main.train(
        f"{DATABASE}.{SCHEMA}.MEMBER_CHURN",
        "CHURN",
        f"{DATABASE}.{SCHEMA}",
        f"{STAGE}/models",
        trees=300,
        model_name=MODEL,
    )


def load_scores(session: Session) -> str:
    """Warehouse task: copy this run's batch output (path from BATCH_SCORE) into R_BATCH_SCORES."""
    from snowflake.core.task.context import TaskContext

    loc = json.loads(TaskContext(session).get_predecessor_return_value())["output_stage_location"]
    res = session.read.option("pattern", ".*\\.parquet").parquet(loc)
    res.write.save_as_table(f"{DATABASE}.{SCHEMA}.R_BATCH_SCORES", mode="overwrite")
    return f"Wrote {res.count()} rows from {loc}"


def build_dag() -> DAG:
    # BatchInferenceTask needs a concrete version to validate against, then bakes its name into the SQL.
    mv = Registry(session=session, database_name=DATABASE, schema_name=SCHEMA).get_model(MODEL).last()

    with DAG(
        DAG_NAME,
        schedule=SCHEDULE,
        warehouse=WAREHOUSE,
        stage_location=f"{STAGE}/dag",
        packages=["snowflake-snowpark-python", "snowflake.core"],
        use_func_return_value=True,
        user_task_timeout_ms=2 * 60 * 60 * 1000,  # 2h: covers a first-time inference image build
        comment="Weekly R churn retrain + batch score",
    ) as dag:
        train = DAGTask("TRAIN_R_MODEL", definition=train_r_model_task)
        score = BatchInferenceTask(
            "BATCH_SCORE",
            model_version=mv,
            compute_pool=COMPUTE_POOL,
            query=f"SELECT {FEATURES} FROM {DATABASE}.{SCHEMA}.MEMBER_CHURN",
            output_spec=OutputSpec(stage_location=f"{STAGE}/batch_output/"),
        )
        # Score whatever TRAIN_R_MODEL just registered, not the version that was latest at deploy time
        score.definition = re.sub(r"^VERSION = .*$", "VERSION = LAST", score.definition, flags=re.M)
        load = DAGTask("LOAD_SCORES", load_scores)

        train >> score >> load
    return dag


if __name__ == "__main__":
    dag = build_dag()
    dag_op = DAGOperation(Root(session).databases[DATABASE].schemas[SCHEMA])
    dag_op.deploy(dag, mode="orReplace")  # deploy also resumes the graph, so the schedule is live
    print(f"Deployed {DATABASE}.{SCHEMA}.{DAG_NAME} (schedule: {SCHEDULE.expr} {SCHEDULE.timezone})")
    if "--run" in sys.argv:
        dag_op.run(dag)
        print("Triggered a run; watch it in Snowsight > Monitoring > Task History")
