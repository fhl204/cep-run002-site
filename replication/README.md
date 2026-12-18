# Replication materials: small LLMs rating NYC school improvement plans

This folder holds what is needed to rebuild the study's inputs and rerun its pipeline. It does not hold the plans
themselves or anything that names a school.

## The plans

The study rates Comprehensive Education Plans (CEPs) for school year 2025-26. These are public documents published by
New York City Public Schools (NYCPS):
https://www.schools.nyc.gov/get-involved/families/school-leadership-team/comprehensive-education-plans

The PDFs used in the study are kept in a private archive and are available from the author on request.

## What is here

| Path | Contents |
|---|---|
| `sample_fingerprints.csv` | One row per sampled plan, in draw order: selection order, school year, SHA-256 of the PDF, page count, sample membership (25, 50, 100), seed and candidate count. School codes, names and file names are removed. |
| `code/utils/` | The pipeline modules. `sampling.py` holds the eligibility rules and the seeded draw. `pull_models.sh` pulls the Ollama models. |
| `code/scripts/` | `build_notebook.py` writes the study notebook; `run3_driver.sh` runs it milestone by milestone. |
| `code/site/run3.py` | Builds the main-study status page; plans appear under keyed code names (the key is kept locally and not published). |
| `code/tests/` | The test suite (synthetic fixtures only). |
| `code/config/` | Study configuration, scope, change log, rubric checks and one file per model (Ollama tag and digest). |
| `code/requirements.txt` | Pinned Python packages. |
| `protocol/` | The frozen protocols for the main study (`run003`) and Pilot 2, the frozen prompt specification, and the two rubrics in normalized JSON form. |
| `MANIFEST.txt` | Size and SHA-256 of every file in this folder. |

The normalized rubric files hold public NYCPS rubric wording plus the author's derived scoring guidance. The pipeline
builds them from two source files, `original_rubric.pdf` and `detailed_rubric.xlsx`, which are not in this folder. The
sources are the NYC CEP rubric (https://www.iplanportal.com/publicresources/detail?id=1462) and the CEP reviewer
worksheet and comment bank (https://www.iplanportal.com/publicresources/detail?id=1274); the detailed rubric merges
the two. Their SHA-256 values are in the frozen protocol under `core.rubrics`.

## How the sample was drawn

1. Inventory every 2025-26 CEP PDF in one folder (`inventory_corpus`).
2. Apply the eligibility rules (`resolve_eligibility`): readable text, school code found on the cover, school year
   2025-2026, one plan per school. In the study all 1,588 PDFs were eligible.
3. Sort the eligible plans by school code and draw 100 with `random.Random(42).sample` (`draw_nested_samples`).
   The first 25 and the first 50 in draw order form the smaller samples, so the samples are nested.

Rerunning steps 2 and 3 on the study's corpus inventory with the code in this folder reproduces the published draw
order and every SHA-256 exactly (checked 16 December 2026).

## How to replicate

1. Install Python 3.12 and `pip install -r code/requirements.txt`. Install Ollama 0.34.x and pull the models with
   `code/utils/pull_models.sh`. Each file in `code/config/models/` gives the model tag and the digest used.
2. Download all 2025-26 CEP PDFs from the NYCPS source into one folder.
3. Rerun the draw (steps 1 to 3 above). The candidate count should be 1,588. As a further check, the SHA-256 of the
   sorted candidate school codes joined by newlines (no trailing newline) was
   `c2473b3754b666d4afab4305db6df8396d4e1fd722ebbd5d2279a2bc09c9d6bc`.
   If the candidate list differs, the same seed gives a different sample.
4. Compare each sampled file's SHA-256 with `sample_fingerprints.csv`, matching on `selection_order`. A mismatch
   means the plan was revised after the study.
5. Fill in the placeholders listed below. Copy `protocol/frozen_protocol_run003.json` and
   `protocol/frozen_protocol_run002-v2.json` into `code/config/`. The pipeline then reuses the frozen tokenizer
   calibration and stops if the protocol it rebuilds has different hashes.
6. Place the two rubric source files in the `code/` folder, create `code/.venv`, and register a Jupyter kernel
   named `cep-run002`. Run `python scripts/build_notebook.py`, then `scripts/run3_driver.sh` from `code/`.
   Set `CEP_RUN3_PUSH_SITE=0`: the study's website scripts are not part of this folder.
7. `pytest tests` runs the test suite. It needs the two rubric source files.

## Frozen protocol and school codes

In `protocol/frozen_protocol_run003.json` and `protocol/frozen_protocol_run002-v2.json`, the list `core.sample_dbns`
originally held the 100 school codes in draw order. Here it holds the selection orders 1 to 100 instead. The
`methodology_hash` was computed over the original list of school codes, so it cannot be recomputed from the redacted
file. A replicator who rebuilds the sample with the real codes reproduces the hash (`a593eef4040559d1` for the main study).
Nothing else in the protocols was changed, apart from an added `_replication_note` field. The pipeline compares only
the three hashes, so the redacted files work in step 5.

## Placeholders

Values in the code that pointed to the author's machine or named a school were replaced in this copy:

| File | Original value | Placeholder |
|---|---|---|
| `code/scripts/build_notebook.py` | local project folder | `<WORK_DIR>` |
| `code/scripts/build_notebook.py` | local folder of the plan PDFs | `<RAW_CORPUS_DIR>` |
| `code/scripts/build_notebook.py` | school code of the plan used during development (sample plan 1) | `<SAMPLE_DBN>` |
| `code/scripts/run3_driver.sh` | local project folder | `"<WORK_DIR>"` |
| `code/config/experiment_config.json` | `WORK_DIR` and `RAW_PDF_DIR` | `<WORK_DIR>`, `<RAW_CORPUS_DIR>` |
| `code/utils/db_pilot.py` | path to a private answers database | `<ANSWERS_DB_PATH>` |
| `code/utils/db_pilot.py` | school code always included in the database side pilot | `<PILOT_SCHOOL_CODE>` |

`experiment_config.json` is rewritten by the notebook from the values in `build_notebook.py`. The database side pilot
(`db_pilot.py`) needs a private database that is not distributed; it is not part of the main pipeline.

## Not included

Plan PDFs; extracted plan text, evidence packets, model responses and evaluation records; the sample manifest columns
that name schools; the executed notebook; the Pilot 1 protocol (superseded and not read by the code); the rubric
source files.
