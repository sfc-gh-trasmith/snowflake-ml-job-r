ARG REGISTRY
ARG BASE_IMAGE=/snowflake/images/snowflake_images/container_runtime/cpu_x86_64:3.0.7-py312
FROM ${REGISTRY}${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=UTC

# --- R from CRAN + r2u (prebuilt binary CRAN packages for Ubuntu 24.04 "noble") ---------------
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates gnupg wget \
 && wget -q -O- https://cloud.r-project.org/bin/linux/ubuntu/marutter_pubkey.asc \
      > /etc/apt/trusted.gpg.d/cran_ubuntu_key.asc \
 && echo "deb [arch=amd64] https://cloud.r-project.org/bin/linux/ubuntu noble-cran40/" \
      > /etc/apt/sources.list.d/cran_r.list \
 && wget -q -O- https://eddelbuettel.github.io/r2u/assets/dirk_eddelbuettel_key.asc \
      > /etc/apt/trusted.gpg.d/cranapt_key.asc \
 && echo "deb [arch=amd64] https://r2u.stat.illinois.edu/ubuntu noble main" \
      > /etc/apt/sources.list.d/cranapt.list \
 && printf 'Package: *\nPin: release o=CRAN-Apt Project\nPin: release l=CRAN-Apt Packages\nPin-Priority: 700\n' \
      > /etc/apt/preferences.d/99cranapt \
 && apt-get update && apt-get install -y --no-install-recommends \
      r-base-core r-base-dev \
      r-cran-tidymodels r-cran-ranger r-cran-xgboost r-cran-glmnet \
      r-cran-arrow r-cran-jsonlite r-cran-dbi r-cran-data.table r-cran-yardstick \
 && apt-get clean && rm -rf /var/lib/apt/lists/*

# Additional CRAN packages not in r2u can still be installed at build time, e.g.:
# RUN Rscript -e 'install.packages("somepkg", repos="https://cloud.r-project.org")'

# --- Python <-> R bridge (rpy2), installed into the base image's system Python ----------------
RUN uv pip install --system --break-system-packages "rpy2>=3.5" \
 && python -c "import rpy2.robjects as ro; print(ro.r('R.version.string')[0])"

ENV R_HOME=/usr/lib/R

# Smoke test the R ML stack at build time so broken images fail early
RUN Rscript -e 'suppressPackageStartupMessages({library(tidymodels); library(ranger); library(xgboost); library(arrow)}); cat("R OK:", R.version.string, "\n")'

# Platform requirements (inherited from base; restated so they are explicit and validated)
ENV DASHBOARD_PORT=12003
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
