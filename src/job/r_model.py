"""Snowflake Model Registry wrapper for an R model saved as .rds.

predict() loads R in-process via rpy2 and calls R's predict() on the workflow. Works anywhere
R + rpy2 + the model's R packages are installed (this job image, or the SPCS inference image
built from the conda-forge deps declared at log_model time).
"""

import os
import sys

import pandas as pd
from snowflake.ml.model import custom_model

R_PREDICT = """
function(m, df) {
  suppressPackageStartupMessages({library(workflows); library(parsnip); library(recipes); library(ranger)})
  cls <- predict(m, df)
  prb <- predict(m, df, type = "prob")
  data.frame(PREDICTED = as.character(cls$.pred_class), PROB = prb[[ncol(prb)]],
             stringsAsFactors = FALSE)
}
"""

# conda-forge packages needed to load and score the tidymodels/ranger workflow at inference time
R_CONDA_DEPS = [
    "conda-forge::r-base",
    "conda-forge::r-ranger",
    "conda-forge::r-workflows",
    "conda-forge::r-parsnip",
    "conda-forge::r-recipes",
    "conda-forge::rpy2",
]


class RModel(custom_model.CustomModel):
    # R objects are created lazily on first predict(): rpy2 handles can't be pickled by log_model
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)
        self._model = None

    def _load(self):
        if "R_HOME" not in os.environ:  # conda env layout used by SPCS inference images
            conda_r = os.path.join(sys.prefix, "lib", "R")
            if os.path.isdir(conda_r):
                os.environ["R_HOME"] = conda_r
        import rpy2.robjects as ro

        self._model = ro.r["readRDS"](self.context["model_rds"])
        self._predict = ro.r(R_PREDICT)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_model"] = None
        state.pop("_predict", None)
        return state

    @custom_model.inference_api
    def predict(self, input_df: pd.DataFrame) -> pd.DataFrame:
        import rpy2.robjects as ro
        from rpy2.robjects import pandas2ri
        from rpy2.robjects.conversion import localconverter

        if self._model is None:
            self._load()
        with localconverter(ro.default_converter + pandas2ri.converter):
            r_df = ro.conversion.py2rpy(input_df.reset_index(drop=True))
            out = ro.conversion.rpy2py(self._predict(self._model, r_df))
        out = pd.DataFrame(out).reset_index(drop=True)
        out["PROB"] = out["PROB"].astype(float)
        return out[["PREDICTED", "PROB"]]
