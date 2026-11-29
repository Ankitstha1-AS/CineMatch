# Architecture decisions

Short records of decisions made during the project. Each entry states the context,
the decision, and the consequences.

## ADR-001: Python 3.12 for backend and ML

- **Context:** the development laptop shipped with Python 3.13 only. The stack in
  AGENTS.md targets 3.11/3.12 and pins `scikit-surprise==1.1.5`.
- **Decision:** install Python 3.12.10 and pin `requires-python = ">=3.11,<3.13"`
  for the backend. Use the same interpreter for the ML virtual environment.
- **Consequences:** `pip install` fails fast on 3.13 instead of attempting a
  source build. CI uses 3.12.

## ADR-002: NumPy/SciPy SVD for M4 (Surprise blocked)

- **Context:** the `scikit-surprise==1.1.5` wheel for CPython 3.12 installs, but
  importing it on the development laptop fails:

  ```text
  ImportError: DLL load failed while importing optimize_baselines:
  An Application Control policy has blocked this file.
  ```

  Windows Smart App Control is in enforcement mode
  (`VerifiedAndReputablePolicyState = 1`) and blocks the unsigned Surprise DLL.
  NumPy, SciPy, scikit-learn and pandas import normally.
- **Decision:** implement M4 as a pure NumPy/SciPy biased matrix factorisation
  (regularised biases plus truncated SVD of the residual matrix) and do not
  depend on scikit-surprise. Do **not** disable Smart App Control as part of the
  project. Surprise remains an optional comparison if it can be installed on the
  deployment machine, but it is not required and is absent from
  `ml/requirements.txt`.
- **Consequences:** the pipeline runs identically on this laptop and in CI. The
  NumPy/SciPy implementation doubles as the extra comparison model planned in
  AGENTS.md section 4. Manifests record the factorisation parameters and seed.

## ADR-003: Native dev servers first, Docker Compose once WSL2 is enabled

- **Context:** Docker Desktop is installed, but WSL2 is not installed and the
  Docker daemon is not running yet.
- **Decision:** develop and verify the backend/frontend natively for Phase 0.
  `docker-compose.yml` is committed but marked unverified until WSL2 is enabled
  and the machine is rebooted.
- **Consequences:** Phase 0's "running skeleton" is demonstrated with local
  `uvicorn` + Vite. Compose validation is a follow-up task.

## ADR-004: Surrogate movie keys plus a catalogue-only MovieLens import

- **Context:** the app needs its own primary keys (stable API URLs, cascade rules,
  manually curated metadata), while offline artifacts are keyed by MovieLens ids.
  The MovieLens ratings themselves are training data, not application data.
- **Decision:** give `movies` an autoincrement `id` and a unique `ml_movie_id`.
  Import only the catalogue (movies, genres, tags, TMDB ids) into PostgreSQL;
  keep MovieLens ratings in the processed files. `ratings` holds only ratings from
  real CineMatch accounts.
- **Consequences:** model artifacts join to the catalogue through `ml_movie_id`.
  Re-running the importer is idempotent. Demo and user-study data stay honest, and
  there are no synthetic accounts to purge. If a future phase needs MovieLens
  ratings in the database for analysis, it must use a separate staging table rather
  than the production `ratings` table.

## ADR-005: Test on SQLite, deploy on PostgreSQL

- **Context:** Docker-based PostgreSQL is unavailable until WSL2 is installed
  (ADR-003), but schema and importer behaviour still need automated tests.
- **Decision:** declare dialect variants for JSONB (→ JSON) and BIGINT primary keys
  (→ INTEGER) in `app/db/types.py`, and run the test suite against in-memory SQLite.
  Alembic still targets PostgreSQL and its DDL is verified with
  `alembic upgrade head --sql`.
- **Consequences:** fast, serverless tests; PostgreSQL-specific features (JSONB
  operators, partial indexes in production) must be checked when the Docker stack
  is finally run. The schema avoids constructs SQLite cannot model.

## ADR-006: Separate rating and ranking blends with an adaptive content weight

- **Context:** Phase 2 showed that item-KNN (M3) ranks best while biased SVD (M4)
  predicts ratings best. A single blend weight cannot serve both objectives, and
  new users need more content signal than established users.
- **Decision:** keep two blends. Rating prediction uses
  `0.2 * content + 0.8 * SVD` (item-KNN share 0). Ranking uses item-KNN as the
  collaborative score and an adaptive content weight
  `alpha(n) = 0.0 + 0.1 * exp(-0.05 * n)`. Users with zero ratings fall back to a
  popularity prior. All weights were tuned on validation data only; the alpha
  sweep from 0 to 1 is stored in `docs/results/alpha-sweep.json`.
- **Consequences:** M5 is the best rating predictor (RMSE 0.8405, significant
  against every baseline) and has the highest ranking point estimate
  (NDCG@10 0.0633), with wider coverage than M3. The M5–M3 ranking difference is
  not statistically significant (paired Wilcoxon, p = 0.25), so M3 parity is the
  honest claim. The two objectives can be tuned independently in later phases, and
  the API can expose the ranking blend without changing the rating model.

## ADR-007: Cold-start and significance evidence use deterministic user samples

- **Context:** re-fitting five models at six reveal levels for every test user is
  too slow for a laptop, and paired tests need per-user metrics that the aggregate
  JSON does not store.
- **Decision:** run the cold-start curve on a deterministic sample of 100 users
  with at least 50 training ratings, and run ranking significance on a
  deterministic 500-user sample. Rating significance uses every validation
  user. Sample sizes and seeds are written into the result JSON.
- **Consequences:** the curve and tests are reproducible and finish in minutes.
  The report states the sampling explicitly; the final test-split evaluation
  remains exhaustive and once-only.
