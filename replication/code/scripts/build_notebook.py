"""Builds <WORK_DIR>/run_experiment.ipynb (14 stages + Stage 10R for Run 3).\n\nRun:  .venv/bin/python scripts/build_notebook.py   (rewrites the notebook without outputs; see docs/CHANGELOG.md)"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


GATE = {"legacy": False}   # after Stage 10R, Run 2 report cells are wrapped in `if not RUN3:`


def code(s):
    s = s.strip()
    if GATE["legacy"]:
        s = "if not RUN3:   # Run 2 reporting; skipped in Run 3 mode (results are in Stage 10R)\n" + "\n".join(
            ("    " + l) if l.strip() else l for l in s.splitlines())
    C.append(nbf.v4.new_code_cell(s))


md("""
# CEP Evaluation Experiment - Run 002 and Run 3 (focused sections)
### Evaluating AI judgment in reviewing NYC School Improvement Plans (SY 2025-26 CEPs)

**Current mode: Run 3** (`EXPERIMENT_VERSION = "run003"`): needs analysis (E02 root causes, E03 priority need, E04 needs
assessment overall), key strategies (E07) and action steps (E08); 25 plans with Waves 3 -> 2 -> 1, then 50 plans with
Waves 3 -> 2 -> 1; all 8 conditions (M1-M4 x order A/B) in every milestone; holdout tests (omitted / conflicting evidence)
for every wave. Full method: `docs/METHODOLOGY.md`; every change: `docs/CHANGELOG.md`. Set
`CEP_EXPERIMENT_VERSION=run002-v2` to reproduce Run 2 instead.

**Single entry point.** Adjust the configuration cell in Stage 3, then *Run All*. Everything runs locally (Ollama on this
Mac); no plan text is sent to any external service. All results are checkpointed per evaluation key, so re-running the
notebook resumes exactly where it stopped and never repeats a completed evaluation.

Headless execution (same notebook, recorded outputs):
`.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 run_experiment.ipynb`

Run 3, one milestone per execution (the notebook is saved with its results after each milestone):
`scripts/run3_driver.sh` (loops `CEP_RUN3_MAX_MILESTONES=1` executions until every milestone is complete).
""")

# ------------------------------------------------------------------------------------------------ Stage 1
md("""
## Stage 1 - Research objectives and experimental design

**Primary objective.** Determine how model selection, rubric prompt design, scoring sequence and confidence-based
reassessment influence evaluation reliability, consistency, evidence quality, failure patterns and compute cost.
**Secondary objective.** Explore what the evaluations suggest about the written SY 2025-26 plans, recognising the limits
of AI-generated judgments.

| | Research question |
|---|---|
| RQ1 | How differently do AI models evaluate the same CEP using the same rubric? |
| RQ2 | How does scoring methodology influence evaluation outcomes? |
| RQ3 | Does an evidence-grounded explanation before the score improve consistency and evidence support? |
| RQ4 | Does a more detailed rubric improve evaluation quality compared with the original wording? |
| RQ5 | Does confidence-based reassessment improve consistency, evidence quality or justification, at what cost? |
| RQ6 | What types of failures occur? |
| RQ7 | Which model/method combinations balance reliability, evidence quality and compute best (as observed)? |
| RQ8 | What strengths and weaknesses recur across the sampled CEPs? |
| RQ9 | What safeguards and human validation would responsible use require? |

**Design.** One seeded random draw of 100 plans (nested 25 within 50 within 100). Section 5 is evaluated per rubric element
(E01-E12) and priority (P1-P5, ATT, SWD); E04 and E12 (Overall criteria) are scored directly; E09 (SIG) only where
applicable. Ten local models in three cumulative waves (4 -> 7 -> 10) x four methods (M1 original rubric; M2 detailed
rubric; M3/M4 detailed rubric + self-reported confidence with reassessment below 75/90) x two sequences (A score-first,
B explanation-first) = 8 conditions per model (32 / 56 / 80 cumulative). A supplementary Five Whys root-cause check (RC1-RC5)
is run once per model x plan x priority, separately from the E02 score.

**No human reference scores exist in this study**: agreement between conditions is reported as consistency, never accuracy.
""")

md("""
### Run 3 design (focused sections) - added 2026-12-15
| | |
|---|---|
| Sections | Needs analysis: **E02** root causes, **E03** priority need, **E04** needs assessment overall; **E07** key strategies; **E08** action steps |
| Units | each section x each plan priority (P1-P5, attendance ATT, students with disabilities SWD) = 35 per plan; run order P1, ATT, SWD, P2-P5 so a narrower scope never wastes finished work (`FOCUS_PRIORITIES`) |
| Milestones | 25 plans: Wave 3 (3 models, 7-8B) -> Wave 2 (3 models, ~4B) -> Wave 1 (4 models, 1-2.5B); then plans 26-50: Wave 3 -> 2 -> 1 (plans 1-25 are reused, never re-run) |
| Conditions | the same 8 in every milestone: M1 original rubric, M2 detailed rubric, M3/M4 detailed rubric + confidence (second look below 75/90, at most 2) x order A (score first) / B (explanation first) |
| Holdout tests | per wave, after its 25-plan milestone: a fictional plan rated unchanged (base) and with one property held out (OMITTED), contradicted (CONFLICTING) or only reformatted (CONTROL); 13 tests on the five sections; expected direction fixed in advance (`utils/fixtures.py`, holdout-v1) |
| Protocol | identical prompts (prompt-v2), rubric blocks, validation (validate-v3), decoding (temperature 0, top_k 1, num_ctx 8192) and evidence extracts as Run 2; new experiment version `run003`, frozen in `config/frozen_protocol_run003.json` |
| Outputs | documented row per evaluation (what it is, method, prompt, extract, level, score, rationale, quotes, nuances, held-out reason, runtime) in `outputs/master/cep_master.sqlite` and `outputs/run003/run003_results.xlsx`; figures in `outputs/run003/figures`; live status in `outputs/run003/status.json` (website Status tab) |
""")

# ------------------------------------------------------------------------------------------------ Stage 2
md("""
## Stage 2 - Environment setup and dependency validation
Checks the Python environment, required packages, hardware and disk. Inference uses a local Ollama server (checked in Stage 7).
""")
code("""
import os, sys, json, time, shutil, subprocess
from pathlib import Path
from IPython.display import display, Markdown, Image
import pandas as pd, numpy as np

NOTEBOOK_DIR = Path.cwd()
sys.path.insert(0, str(NOTEBOOK_DIR))
from utils import pipeline as P, analysis as A, reporting as R, deliverables as D, fixtures as FX
from utils.common import Logger, write_json, read_json, read_jsonl, iter_jsonl_dir, sha256_file, now_iso, hash_obj
from utils.rubric import parse_original_rubric, parse_detailed_rubric, validate_rubrics, verify_original_against_raw_text, scope_map, ELEMENTS, PRIORITIES
from utils.sampling import inventory_corpus, resolve_eligibility, draw_nested_samples, copy_samples, build_manifest, check_nested
from utils.model_runner import Ollama, ensure_server, resolve_models, Study, ResourceMonitor, calibrate_chars_per_token, build_packets, plan_units
from utils.prompts import METHODS as METHOD_SPECS, PROMPT_VERSION

pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
REQUIRED = ["pandas", "numpy", "scipy", "scikit-learn", "krippendorff", "openpyxl", "pymupdf", "matplotlib", "reportlab",
            "python-pptx", "requests", "psutil", "nbformat", "nbconvert", "ipykernel", "pytest"]
ENV = P.environment_report(REQUIRED, "http://127.0.0.1:11434")
assert not ENV["missing_packages"], f"Install missing packages: {ENV['missing_packages']} (pip install -r requirements.txt)"
assert ENV["ollama_cli"], "Ollama CLI not found: install from https://ollama.com and re-run"
SESSION_T0 = time.time()
display(pd.Series({k: v for k, v in ENV.items() if k != "packages"}).to_frame("environment"))
""")

# ------------------------------------------------------------------------------------------------ Stage 3
md("""
## Stage 3 - Experiment configuration and parameters
**This is the only cell you normally edit.** Paths follow the Run 002 handoff. Optional environment variables
(`CEP_WAVE_BUDGET_HOURS`, `CEP_MAX_RUNTIME_HOURS`, `CEP_CONTINUE_PAST_INCOMPLETE_WAVE`) let an unattended run be
time-bounded without editing the notebook; unset, the run continues until every planned key is complete.
""")
code("""
# ============================== CONFIGURATION (edit here) ==============================
WORK_DIR        = Path("<WORK_DIR>")
RAW_PDF_DIR     = Path("<RAW_CORPUS_DIR>")
ORIGINAL_RUBRIC = WORK_DIR / "original_rubric.pdf"      # M1 only; never modified
DETAILED_RUBRIC = WORK_DIR / "detailed_rubric.xlsx"     # M2-M4; never modified
RESOURCES       = {"five_whys": WORK_DIR / "resources/uncovering-root-causes-using-the-five-whys.pdf",
                   "worksheet": WORK_DIR / "resources/nycps_2026-27_cep-reviewer-worksheet-and-comment-bank_07132027.docx",
                   "literature": WORK_DIR / "resources/literature.md"}
EXPERIMENT_VERSION = os.environ.get("CEP_EXPERIMENT_VERSION", "run003")      # run003 = focused sections (docs/METHODOLOGY.md); run002-v2 = CICP cycle 2
SEED = 42
SAMPLE_SIZES        = [25, 50, 100]
ACTIVE_SAMPLE_SIZES = [25, 50, 100]

# Ordered registry (no substitution). Wave 1: 4 lightweight, Wave 2: +3 intermediate, Wave 3: +3 larger. Q4_K_M GGUF via Ollama.
MODEL_REGISTRY = [
    {"wave": 1, "model_id": "qwen2.5-1.5b",  "display_name": "Qwen2.5 1.5B Instruct",       "ollama_tag": "qwen2.5:1.5b-instruct-q4_K_M"},
    {"wave": 1, "model_id": "smollm2-1.7b",  "display_name": "SmolLM2 1.7B Instruct",       "ollama_tag": "smollm2:1.7b-instruct-q4_K_M"},
    {"wave": 1, "model_id": "falcon3-1b",    "display_name": "Falcon3 1B Instruct",         "ollama_tag": "falcon3:1b-instruct-q4_K_M"},
    {"wave": 1, "model_id": "granite3.3-2b", "display_name": "Granite 3.3 2B Instruct",     "ollama_tag": "granite3.3:2b"},
    {"wave": 2, "model_id": "qwen3-4b-2507", "display_name": "Qwen3 4B Instruct 2507",      "ollama_tag": "qwen3:4b-instruct-2507-q4_K_M"},
    {"wave": 2, "model_id": "gemma3-4b",     "display_name": "Gemma 3 4B IT",               "ollama_tag": "gemma3:4b-it-q4_K_M"},
    {"wave": 2, "model_id": "phi4-mini",     "display_name": "Phi-4 Mini Instruct (3.8B)",  "ollama_tag": "phi4-mini:3.8b-q4_K_M"},
    {"wave": 3, "model_id": "qwen2.5-7b",    "display_name": "Qwen2.5 7B Instruct",         "ollama_tag": "qwen2.5:7b-instruct-q4_K_M"},
    {"wave": 3, "model_id": "granite3.3-8b", "display_name": "Granite 3.3 8B Instruct",     "ollama_tag": "granite3.3:8b"},
    {"wave": 3, "model_id": "mistral-7b-v0.3","display_name": "Mistral 7B Instruct v0.3",   "ollama_tag": "mistral:7b-instruct-v0.3-q4_K_M"},
]
MODEL_WAVES = [1, 2, 3]
METHODS     = ["M1", "M2", "M3", "M4"]
SEQUENCES   = ["A", "B"]
CONFIDENCE_THRESHOLDS = {"M3": 75, "M4": 90}
MAX_REASSESSMENTS     = 2           # at most 3 substantive attempts
MAX_FORMAT_REPAIRS    = 1           # an invalid response gets one format-repair request before it counts as unscored
MAX_TECHNICAL_RETRIES = 2           # separate from reassessment
REQUEST_TIMEOUT_S     = 900
NUM_CTX, NUM_PREDICT, MIN_REASSESS_PREDICT = 8192, 2048, 1024    # context window / output tokens
TEMPERATURE, TOP_K = 0, 1
PROMPT_TOKEN_TARGET, TEMPLATE_OVERHEAD_TOKENS, CPT_SAFETY, CPT_FALLBACK = 5350, 60, 0.95, 3.4

PARALLEL          = True
MAX_MODEL_WORKERS = 4               # never more than the active models of a wave
SLOTS_PER_MODEL   = 4               # concurrent requests per model (= OLLAMA_NUM_PARALLEL); tuned by the Stage 9 benchmark
OLLAMA_URL        = "http://127.0.0.1:11434"
OLLAMA_SERVER_ENV = {"OLLAMA_MAX_LOADED_MODELS": 4, "OLLAMA_NUM_PARALLEL": 4, "OLLAMA_FLASH_ATTENTION": 1,
                     "OLLAMA_KEEP_ALIVE": "30m", "OLLAMA_HOST": "127.0.0.1:11434"}

RUN_PILOT               = True
RUN_FULL                = os.environ.get("CEP_RUN_FULL", "1") == "1"   # production waves (Stage 10)
PILOT_DOC_COUNT         = 2
RUN_CONCURRENCY_BENCHMARK = True
RUN_MODEL_FIXTURES      = os.environ.get("CEP_RUN_FIXTURES", "1") == "1"   # planted-defect fixtures (0 = reuse latest earlier cycle's, labelled)
RUN_ROOT_CAUSE          = True
AUTO_ADVANCE_WAVES      = True
CONTINUE_PAST_INCOMPLETE_WAVE = os.environ.get("CEP_CONTINUE_PAST_INCOMPLETE_WAVE", "0") == "1"
STOP_AFTER_WAVE         = None      # e.g. 1 to stop after reporting Wave 1
RESUME                  = True      # keyed resume is always exact; False refuses to run if results already exist
CHECKPOINT_EVERY        = 250       # progress log / checkpoint summary cadence (tasks)
MAX_RUNTIME_HOURS       = json.loads(os.environ.get("CEP_MAX_RUNTIME_HOURS", "null"))       # None = no limit
WAVE_TIME_BUDGET_HOURS  = {int(k): v for k, v in (json.loads(os.environ.get("CEP_WAVE_BUDGET_HOURS", "null")) or {}).items()}
MILESTONE_REPORTS       = True
BOOTSTRAP_B, BOOTSTRAP_SEED = 1000, 20261214
SCORE_CONVENTION = "0-100 study convention: L1 0-24, L2 25-49, L3 50-74, L4 75-100 (not an official NYCPS scale)"

# ---- Run 3 (focused sections) ------------------------------------------------------------
RUN3                = EXPERIMENT_VERSION.startswith("run003")
FOCUS_ELEMENTS      = ["E02", "E03", "E04", "E07", "E08"]     # root causes, priority need, needs overall, key strategies, action steps
# Scope: the original design and every dated update are in config/run3_scope.json (original: all 7 priorities,
# 25 then 50 plans). Current scope (updates U1-U4, 2026-12-15): priorities 1-3, 25 plans on all 10 models, then breadth.
FOCUS_PRIORITIES    = json.loads(os.environ.get("CEP_RUN3_PRIORITIES", '["P1", "P2", "P3"]'))   # "null" = all 7 (original)
RUN3_SCHEDULE       = [tuple(x) for x in json.loads(os.environ.get("CEP_RUN3_SCHEDULE", "[[10, [3, 2, 1]], [25, [3, 2, 1]]]"))]   # U5; original: [[25,[3,2,1]],[50,[3,2,1]]]
RUN3_BREADTH        = json.loads(os.environ.get("CEP_RUN3_BREADTH",     # breadth stage after the 25-plan milestones; "null" = none
                                            '{"plans": 100, "conditions": ["M2A"], "waves": [3, 2, 1]}'))
RUN3_HOLDOUT_TESTS  = True                                     # holdout-v1 tests once per wave
RUN3_RETEST         = json.loads(os.environ.get("CEP_RUN3_RETEST",      # U6: test-retest side pilot, outside the analysis set; "null" = none
                                            '{"plans": 3, "waves": [3, 2, 1]}'))
RUN3_PUBLISH_EVERY_PLANS = int(os.environ.get("CEP_RUN3_PUBLISH_EVERY_PLANS", "5"))   # U4: refresh database/workbook/figures every N finished plans
RUN3_PUSH_SITE      = os.environ.get("CEP_RUN3_PUSH_SITE", "1") == "1"   # after each refresh, rebuild and push the public site (user-approved)
# Overlap (16 Dec): a model that finishes its part of a milestone moves on to its next milestone (or frees its GPU place
# for the next milestone's models) instead of waiting for the slowest model. Up to RUN3_OVERLAP milestones run at once;
# the models running at once must fit RUN3_GPU_BUDGET, counting a 7-8B model (Wave 3) as 1 and a smaller one as 0.75
# (3 Wave 3 models, or 4 Wave 1 models, as benchmarked). The earliest milestone always gets the next free place.
RUN3_OVERLAP        = int(os.environ.get("CEP_RUN3_OVERLAP", "3"))    # 1 = one milestone at a time (as before)
RUN3_GPU_BUDGET     = float(os.environ.get("CEP_RUN3_GPU_BUDGET", "3.0"))
RUN3_GPU_WEIGHT     = {3: 1.0, 2: 0.75, 1: 0.75}                       # by wave
RUN3_MAX_MILESTONES = json.loads(os.environ.get("CEP_RUN3_MAX_MILESTONES", "null"))   # e.g. 1: run the next unfinished milestone, then report
RUN3_SMOKE          = os.environ.get("CEP_RUN3_SMOKE") == "1"  # tiny end-to-end test (1 plan, 2 units, Wave 3, 2 holdout tests) in outputs/run003_smoke
CPT_FROM_VERSION    = "run002-v2"                              # reuse Run 2's tokenizer calibration: evidence extracts identical to Run 2
RUN3_EST_RATE       = {3: 8.4, 2: 13.3, 1: 14.0}               # evaluations/min for the first ETA (benchmarks 2026-12-14/15; replaced by measured rates as the run goes)
if RUN3:
    RUN_PILOT, RUN_FULL, RUN_MODEL_FIXTURES, RUN_ROOT_CAUSE = False, False, False, False   # Run 2 stages not repeated
# ========================================================================================
""")
code("""
assert WORK_DIR.exists() and NOTEBOOK_DIR.resolve() == WORK_DIR.resolve(), f"Run the notebook from {WORK_DIR}"
PATHS = P.make_dirs(WORK_DIR)
RUN_STAMP = time.strftime("%Y%m%d-%H%M%S")
log = Logger(PATHS["execution_logs"] / f"run_{RUN_STAMP}.log")
CFG = {"EXPERIMENT_VERSION": EXPERIMENT_VERSION, "SEED": SEED, "SAMPLE_SIZES": SAMPLE_SIZES, "ACTIVE_SAMPLE_SIZES": ACTIVE_SAMPLE_SIZES,
       "MODEL_WAVES": MODEL_WAVES, "METHODS": METHODS, "SEQUENCES": SEQUENCES, "CONFIDENCE_THRESHOLDS": CONFIDENCE_THRESHOLDS,
       "MAX_REASSESSMENTS": MAX_REASSESSMENTS, "MAX_FORMAT_REPAIRS": MAX_FORMAT_REPAIRS, "MAX_TECHNICAL_RETRIES": MAX_TECHNICAL_RETRIES, "REQUEST_TIMEOUT_S": REQUEST_TIMEOUT_S,
       "NUM_CTX": NUM_CTX, "NUM_PREDICT": NUM_PREDICT, "MIN_REASSESS_PREDICT": MIN_REASSESS_PREDICT, "TEMPERATURE": TEMPERATURE,
       "TOP_K": TOP_K, "PROMPT_TOKEN_TARGET": PROMPT_TOKEN_TARGET, "TEMPLATE_OVERHEAD_TOKENS": TEMPLATE_OVERHEAD_TOKENS,
       "CPT_SAFETY": CPT_SAFETY, "CPT_FALLBACK": CPT_FALLBACK, "PARALLEL": PARALLEL, "MAX_MODEL_WORKERS": MAX_MODEL_WORKERS,
       "SLOTS_PER_MODEL": SLOTS_PER_MODEL, "OLLAMA_URL": OLLAMA_URL, "OLLAMA_SERVER_ENV": OLLAMA_SERVER_ENV,
       "PILOT_DOC_COUNT": PILOT_DOC_COUNT, "AUTO_ADVANCE_WAVES": AUTO_ADVANCE_WAVES,
       "CONTINUE_PAST_INCOMPLETE_WAVE": CONTINUE_PAST_INCOMPLETE_WAVE, "STOP_AFTER_WAVE": STOP_AFTER_WAVE, "RESUME": RESUME,
       "CHECKPOINT_EVERY": CHECKPOINT_EVERY, "MAX_RUNTIME_HOURS": MAX_RUNTIME_HOURS, "WAVE_TIME_BUDGET_HOURS": WAVE_TIME_BUDGET_HOURS,
       "BOOTSTRAP_B": BOOTSTRAP_B, "BOOTSTRAP_SEED": BOOTSTRAP_SEED, "SCORE_CONVENTION": SCORE_CONVENTION,
       "MODEL_REGISTRY": MODEL_REGISTRY, "RAW_PDF_DIR": str(RAW_PDF_DIR), "WORK_DIR": str(WORK_DIR),
       "RUN3": RUN3, "FOCUS_ELEMENTS": FOCUS_ELEMENTS, "FOCUS_PRIORITIES": FOCUS_PRIORITIES, "RUN3_SCHEDULE": RUN3_SCHEDULE,
       "RUN3_BREADTH": RUN3_BREADTH, "RUN3_PUBLISH_EVERY_PLANS": RUN3_PUBLISH_EVERY_PLANS, "RUN3_PUSH_SITE": RUN3_PUSH_SITE,
       "RUN3_OVERLAP": RUN3_OVERLAP, "RUN3_GPU_BUDGET": RUN3_GPU_BUDGET, "RUN3_GPU_WEIGHT": RUN3_GPU_WEIGHT,
       "RUN3_HOLDOUT_TESTS": RUN3_HOLDOUT_TESTS, "RUN3_SMOKE": RUN3_SMOKE, "CPT_FROM_VERSION": CPT_FROM_VERSION}
write_json(PATHS["config"] / "experiment_config.json", CFG)
write_json(PATHS["manifests"] / "environment.json", ENV)
GLOBAL_DEADLINE = SESSION_T0 + MAX_RUNTIME_HOURS * 3600 if MAX_RUNTIME_HOURS else None
log(f"Session {RUN_STAMP} | version {EXPERIMENT_VERSION} | waves {MODEL_WAVES} | samples {ACTIVE_SAMPLE_SIZES} | "
    f"budget total={MAX_RUNTIME_HOURS} h per-wave={WAVE_TIME_BUDGET_HOURS} | continue past incomplete wave={CONTINUE_PAST_INCOMPLETE_WAVE}")
""")

md("""
## Control center (Run 3)
This notebook is the single place where Run 3 is run, recorded and reported. Each execution (started by
`scripts/run3_driver.sh`, one milestone per execution) does all of the following:
- runs the next unfinished milestone;
- writes every evaluation to the stores;
- refreshes the **master database** (`outputs/master/cep_master.sqlite`), the figures and the documented workbook. This
  happens at the start of the execution, after every 5 finished plans and at the milestone's end;
- rebuilds and pushes the public site after each refresh;
- shows the results and QA below.

The executed notebook, with its results, is saved in place and copied to `outputs/run003/notebooks/` after every milestone.

**To change the scope:**
- edit the Run 3 settings in the cell above (via `scripts/build_notebook.py`), or set `CEP_RUN3_PRIORITIES`,
  `CEP_RUN3_SCHEDULE`, `CEP_RUN3_BREADTH`, `CEP_RUN3_PUBLISH_EVERY_PLANS` or `CEP_RUN3_PUSH_SITE`;
- add a dated entry to `config/run3_scope.json`. The original design there is never edited.
""")
code("""
if RUN3:
    _scope = read_json(PATHS["config"] / "run3_scope.json")
    display(Markdown("**Current settings**"))
    display(pd.DataFrame([
        ("Sections", ", ".join(FOCUS_ELEMENTS)), ("Priorities", ", ".join(FOCUS_PRIORITIES or ["all 7"])),
        ("8-condition schedule", " then ".join(f"plans 1-{s_} on Waves {', '.join(map(str, w_))}" if i == 0 else
                                              f"plans {RUN3_SCHEDULE[i - 1][0] + 1}-{s_} on Waves {', '.join(map(str, w_))}"
                                              for i, (s_, w_) in enumerate(RUN3_SCHEDULE))),
        ("Breadth stage", (f"plans 1-{RUN3_BREADTH['plans']}, {', '.join(RUN3_BREADTH['conditions'])}, Waves "
                           f"{', '.join(map(str, RUN3_BREADTH['waves']))}") if RUN3_BREADTH else "none"),
        ("Holdout tests", f"{FX.HOLDOUT_VERSION}, once per wave" if RUN3_HOLDOUT_TESTS else "off"),
        ("Results refresh", f"every {RUN3_PUBLISH_EVERY_PLANS} finished plans and at each milestone"),
        ("Public site push", "after each refresh" if RUN3_PUSH_SITE and not RUN3_SMOKE else "off"),
        ("Milestones per execution", RUN3_MAX_MILESTONES or "all"),
        ("Overlap", f"up to {RUN3_OVERLAP} milestones at once; GPU budget {RUN3_GPU_BUDGET:g} (Wave 3 model = 1, smaller = 0.75)"
                    if RUN3_OVERLAP > 1 else "one milestone at a time"), ("Smoke test", RUN3_SMOKE)],
        columns=["setting", "value"]).set_index("setting"))
    display(Markdown("**Scope: original design and dated updates** (`config/run3_scope.json`)"))
    _o = _scope["original"]
    display(Markdown(f"Original: {len(_o['sections'])} sections x {len(_o['priorities'])} priorities, "
                     + "; ".join(f"{x['plans']} plans on Waves {x['waves']}" for x in _o["schedule"])
                     + f"; {len(_o['conditions'])} conditions; {_o['models']} models; {_o['planned_evaluations']:,} evaluations."))
    display(pd.DataFrame(_scope["updates"])[["id", "date", "title", "change"]].set_index("id"))
    _sp = PATHS["out"] / ("run003_smoke" if RUN3_SMOKE else "run003") / "status.json"
    if _sp.exists():
        _st = read_json(_sp)
        display(Markdown(f"**Status at the start of this execution** (written {_st.get('updated_at', '?')[:16]} UTC): "
                         f"{_st['overall']['done']:,} of {_st['overall']['planned']:,} evaluations done"))
        display(pd.DataFrame(_st["milestones"])[[c for c in ("label", "status", "planned", "done", "plans_done", "plans_planned",
                                                             "results_plans_done") if c in pd.DataFrame(_st["milestones"])]])
""")

# ------------------------------------------------------------------------------------------------ Stage 4
md("""
## Stage 4 - Load and validate the original and detailed rubrics
Both files are read, never written. The original PDF supplies M1's exact Level 1-4 wording; the detailed workbook
(57 subcriteria x 4 levels) supplies M2-M4. Validation checks twelve elements, distinct Overall criteria, Level 1-4
mappings, and traceability of every detailed subcriterion to its original parent descriptor. Normalised copies are saved
separately under `config/` with source hashes; gaps are logged, not fixed.
""")
code("""
RUBRIC_HASHES_BEFORE = {"original": sha256_file(ORIGINAL_RUBRIC), "detailed": sha256_file(DETAILED_RUBRIC)}
ORIG = parse_original_rubric(ORIGINAL_RUBRIC)
DET = parse_detailed_rubric(DETAILED_RUBRIC)
RUBRIC_REPORT = validate_rubrics(ORIG, DET)
RUBRIC_REPORT["raw_text_check"] = verify_original_against_raw_text(ORIG, ORIGINAL_RUBRIC)
write_json(PATHS["config"] / "original_rubric_normalized.json", ORIG)
write_json(PATHS["config"] / "detailed_rubric_normalized.json", DET)
write_json(PATHS["config"] / "rubric_validation.json", RUBRIC_REPORT)
write_json(PATHS["config"] / "scope_map.json", scope_map())
write_json(PATHS["config"] / "cross_year_mapping.json", {
    "rubric_year": "2026-27", "plan_year": "2025-26",
    "rule": "Apply the SY 2026-27 rubric to SY 2025-26 plans; rubric references to SY 2026-27 / June 2027 are read as the plan's own "
            "year (SY 2025-26 / June 2026); plans are not penalised for own-year terminology or requirements that did not apply to them.",
    "implemented_in": "utils/prompts.py CROSS_YEAR_NOTE (identical for all conditions)"})
display(pd.DataFrame(RUBRIC_REPORT["checks"]))
print("issues:", RUBRIC_REPORT["issues"] or "none", "| hashes:", {k: v[:12] for k, v in RUBRIC_HASHES_BEFORE.items()})
assert all(c["passed"] for c in RUBRIC_REPORT["checks"]), "Rubric validation failed - see config/rubric_validation.json"
display(pd.DataFrame([{"element": e, "name": n, "M1 levels": len(ORIG["criteria"][e]["levels"]),
                       "M2-M4 subcriteria": sum(1 for s in DET["subcriteria"].values() if s["element_id"] == e)}
                      for e, n in ELEMENTS.items()]))
""")

# ------------------------------------------------------------------------------------------------ Stage 5
md("""
## Stage 5 - Reproducible random document sampling
The raw corpus is read-only. Every PDF is hashed and checked (readability, DBN on the cover, school year, exact duplicates,
duplicate DBNs; one CEP per DBN by a documented rule). One random draw of 100 from the DBN-sorted eligible list (seed 42)
defines the nested samples; PDFs are copied into `samples/sample_025|050|100` and verified by hash.
""")
code("""
assert RAW_PDF_DIR.exists(), f"Raw PDF directory not available: {RAW_PDF_DIR}"
INV = P.load_or_inventory(RAW_PDF_DIR, PATHS["manifests"] / "corpus_inventory.csv", inventory_corpus, log)
INV_ELIG, EXCLUSIONS = resolve_eligibility(INV)
EXCLUSIONS.to_csv(PATHS["manifests"] / "exclusion_log.csv", index=False)
SEL = draw_nested_samples(INV_ELIG, SAMPLE_SIZES, SEED)
COPIES = copy_samples(SEL, PATHS["samples"], SAMPLE_SIZES)
MANIFEST = build_manifest(SEL, COPIES, SAMPLE_SIZES)
MANIFEST.to_csv(PATHS["manifests"] / "sample_manifest.csv", index=False)
write_json(PATHS["manifests"] / "sample_manifest.json", {"seed": SEED, "raw_pdf_dir": str(RAW_PDF_DIR), "created_at": now_iso(),
           "rule": "stable DBN-sorted eligible list; random.Random(seed).sample; nested prefixes", "records": MANIFEST.to_dict("records")})
NEST = check_nested(MANIFEST, SAMPLE_SIZES)
CFG["_corpus_n"], CFG["_eligible_n"] = len(INV), int(INV_ELIG["eligible"].sum())
summary = {"PDFs in corpus": len(INV), "readable": int(INV["readable"].sum()), "eligible (one per DBN)": CFG["_eligible_n"],
           "excluded": len(EXCLUSIONS), "duplicate hashes": int(INV["sha256"].duplicated().sum()),
           "duplicate DBNs": int(INV["dbn"].dropna().duplicated().sum()), "school year 2025-2026": int(INV["year_consistent"].sum()),
           "sampled": len(MANIFEST), "copies hash-verified": bool(COPIES["hash_verified"].all()), **NEST}
display(pd.Series(summary).to_frame("sampling"))
if len(MANIFEST) < max(SAMPLE_SIZES):
    log(f"WARNING: only {len(MANIFEST)} eligible documents; sample sizes above that are incomplete")
assert NEST["nested"] and NEST["unique_dbn"] and COPIES["hash_verified"].all()
display(MANIFEST[["selection_order", "dbn", "school_name", "page_count", "sample_membership"]].head(10))
""")

# ------------------------------------------------------------------------------------------------ Stage 6
md("""
## Stage 6 - PDF extraction, section mapping and evidence preparation
Text is extracted once per sampled PDF with page geometry (tables read cell by cell), cached under
`outputs/extracted_content/`, and shared read-only by every model. Section 5 is segmented by priority and sub-section;
iPlan template directions repeated across plans are detected and excluded from evidence. Evaluation units and their
applicability (APPLICABLE / NOT_APPLICABLE / APPLICABILITY_UNKNOWN / EXPECTED_SECTION_MISSING / EXTRACTION_FAILURE) are
derived from the frozen scope map. Evidence packets are sized in Stage 8, after tokenizer calibration.
""")
code("""
t0 = time.time()
DOCS, TEMPLATE, DOC_QUALITY = P.extract_sample(MANIFEST, PATHS["extracted_content"])
UNITS, UNITS_DF = P.units_for(DOCS)
UNITS_DF.to_csv(PATHS["manifests"] / "evaluation_units.csv", index=False)
DOC_QUALITY.to_csv(PATHS["validation"] / "extraction_quality.csv", index=False)
log(f"extracted {len(DOCS)} plans in {time.time()-t0:.0f}s; template paragraphs {TEMPLATE['n_template_paragraphs']}")
display(DOC_QUALITY.describe().T.round(1))
display(pd.crosstab(UNITS_DF["element_id"], UNITS_DF["applicability"], margins=True))
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
DOC_QUALITY["section5_school_chars"].div(1000).plot.hist(bins=20, ax=axes[0], color=R.CAT[0], edgecolor="white")
axes[0].set_xlabel("Section 5 school-written text (thousand characters)"); axes[0].set_title("Extracted plan content (100 plans)")
DOC_QUALITY["accountability_status"].fillna("unknown").value_counts().plot.barh(ax=axes[1], color=R.CAT[0])
axes[1].set_title("Accountability status (drives E09 applicability)"); plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------------------------------------ Stage 7
md("""
## Stage 7 - Local model initialisation and resource validation
Starts (or reuses) the local Ollama server, resolves every registry entry to an installed tag and exact digest
(**no substitution** - a missing model is reported as a blocker with its install command), checks memory headroom per
wave, and calibrates characters-per-token on a fixed real prompt for every model. A background monitor records memory,
swap, CPU and loaded models every 30 s.
""")
code("""
SERVER = ensure_server(OLLAMA_URL, OLLAMA_SERVER_ENV, PATHS["execution_logs"] / "ollama_server.log")
assert SERVER["running"], "Ollama server is not running and could not be started (run `ollama serve`)."
CLI = Ollama(OLLAMA_URL)
MODELS = resolve_models(CLI, MODEL_REGISTRY)
write_json(PATHS["manifests"] / "model_registry_resolved.json", {"server": SERVER, "resolved_at": now_iso(), "models": MODELS})
import psutil
mem_gb = psutil.virtual_memory().total / 1e9
cap = []
for w in sorted({m["wave"] for m in MODELS}):
    ms = [m for m in MODELS if m["wave"] == w]
    weights = sum((m.get("size_bytes") or 0) for m in ms) / 1e9
    cap.append({"wave": w, "models": len(ms), "available": sum(bool(m["available"]) for m in ms), "weights_gb": round(weights, 2),
                "est_resident_gb_with_kv": round(weights * 1.35 + 1.5 * len(ms), 1), "ram_gb": round(mem_gb, 1),
                "workers_planned": min(MAX_MODEL_WORKERS if PARALLEL else 1, len(ms))})
CAPACITY = pd.DataFrame(cap); display(CAPACITY)
display(pd.DataFrame(MODELS)[["wave", "model_id", "ollama_tag", "available", "digest", "parameter_size", "quantization",
                              "native_context_length", "blocker"]])
BLOCKERS = [m["blocker"] for m in MODELS if not m["available"]]
for b in BLOCKERS: log("BLOCKER:", b)
MONITOR = ResourceMonitor(CLI, PATHS["execution_logs"] / f"resources_{RUN_STAMP}.jsonl").start()
""")

# ------------------------------------------------------------------------------------------------ Stage 8
md("""
## Stage 8 - Experimental prompt construction and versioning
Prompts differ between conditions only in the rubric block (M1 original wording; M2-M4 the supplied detailed rubric) and
the required output order (A score-first, B explanation-first), plus a confidence field for M3/M4. Plan evidence is
delimited as untrusted data. The protocol (rubric hashes, scope map, prompt spec, validation and inference settings,
evidence policy, thresholds, analysis plan) is **frozen** to `config/frozen_protocol_<EXPERIMENT_VERSION>.json`; later sessions must reproduce
the same hashes or stop (a methodological change requires a new `EXPERIMENT_VERSION`). Evidence packets are identical for
every model, method and sequence of a unit.
""")
code("""
FROZEN_PATH = PATHS["config"] / f"frozen_protocol_{EXPERIMENT_VERSION}.json"
_CPT_SRC = PATHS["config"] / f"frozen_protocol_{CPT_FROM_VERSION}.json" if RUN3 and CPT_FROM_VERSION else None
if FROZEN_PATH.exists():
    CPT = read_json(FROZEN_PATH)["budget_policy"]["chars_per_token_by_model"]
    log("tokenizer calibration reused from frozen protocol")
elif _CPT_SRC is not None and _CPT_SRC.exists():          # Run 3: identical evidence budgets (and extracts) to Run 2
    CPT = read_json(_CPT_SRC)["budget_policy"]["chars_per_token_by_model"]
    log(f"tokenizer calibration reused from {_CPT_SRC.name}")
else:
    calib_text = P.calibration_text(ORIG, DET, DOCS, UNITS)
    CPT = calibrate_chars_per_token(CLI, MODELS, calib_text, {"temperature": 0, "num_ctx": NUM_CTX})
    log("chars/token calibration:", CPT)
PROTOCOL = P.freeze_or_check(P.build_protocol(CFG, ORIG, DET, TEMPLATE, CPT, MANIFEST), FROZEN_PATH, log)
POLICY = PROTOCOL["budget_policy"]
t0 = time.time()
PACKETS, PACKETS_DF = P.all_packets(DOCS, UNITS, ORIG, DET, POLICY, PATHS["extracted_content"] / "evidence_packets.jsonl")
PACKETS_DF.to_csv(PATHS["manifests"] / "evidence_packets.csv", index=False)
PROMPT_EXAMPLES = P.save_prompt_examples(PATHS["prompts"], ORIG, DET, DOCS, UNITS, PACKETS)
log(f"evidence packets: {len(PACKETS_DF)} units in {time.time()-t0:.0f}s; truncated primary evidence in "
    f"{PACKETS_DF['truncated_primary'].mean():.1%}; chars/token worst {POLICY['chars_per_token_worst']}")
display(pd.DataFrame(CPT).T)
display(PROMPT_EXAMPLES.head(8))
WORKLOAD = P.workload(UNITS_DF, MANIFEST, [m for m in MODELS if m["wave"] in MODEL_WAVES], len(METHODS), len(SEQUENCES), SAMPLE_SIZES)
WORKLOAD.to_csv(PATHS["manifests"] / "planned_workload.csv", index=False)
display(Markdown("**Planned workload** (initial evaluations; reassessments, retries and root-cause checks are extra):")); display(WORKLOAD)
""")

# ------------------------------------------------------------------------------------------------ Stage 9
md("""
## Stage 9 - Pilot evaluations and quality assurance
1. **Deterministic validator fixtures** (synthetic text, known answers): verbatim/altered/fabricated/ellipsis/reformatted
   quotations, page checks.
2. **Pilot** on two sampled plans (the first SIG-eligible plan and the first other plan), all Wave 1 models x 4 methods x
   2 sequences on representative units (needs table, root cause, Overall, goals, targets, actions, monitoring, family,
   SIG where applicable). The run is deliberately interrupted and resumed to test recovery and de-duplication.
3. **Controlled model fixtures** (SYNTHETIC fictional plan; one property removed, corrupted or reformatted per pair):
   expected direction stated in advance (CheckList-style).
4. **Concurrency benchmark**: sequential vs parallel on identical tasks (separate throw-away stores).

Pilot results are stored separately (`outputs/pilot/`) and are **not** merged into the production dataset. Development
iterations before this notebook (prompt compaction, template-direction filtering, table reading) used plan <SAMPLE_DBN>, which is
also sample plan #1; its production evaluations are run fresh and the overlap is disclosed.
""")
code("""
W1 = [m["model_id"] for m in MODELS if m["wave"] == 1 and m["available"]]
INFER = PROTOCOL["inference"]
STUDY_CFG = {"OLLAMA_URL": OLLAMA_URL, "EXPERIMENT_VERSION": EXPERIMENT_VERSION, "MAX_TECHNICAL_RETRIES": MAX_TECHNICAL_RETRIES,
             "REQUEST_TIMEOUT_S": REQUEST_TIMEOUT_S, "CONFIDENCE_THRESHOLDS": CONFIDENCE_THRESHOLDS, "MAX_REASSESSMENTS": MAX_REASSESSMENTS,
             "MAX_FORMAT_REPAIRS": MAX_FORMAT_REPAIRS}
def make_study(store, docs=DOCS, units=UNITS, packets=PACKETS, label="production"):
    return Study(STUDY_CFG, PROTOCOL, ORIG, DET, MODELS, docs, units, packets, store, log, run_label=label)

VALIDATOR = pd.DataFrame(FX.run_validator_cases()); VALIDATOR.to_csv(PATHS["validation"] / "validator_fixture_results.csv", index=False)
display(VALIDATOR[["case", "expect_match", "got_match", "expect_page", "got_page", "pass"]])
assert VALIDATOR["pass"].all(), "deterministic validator fixtures failed"
PILOT_SUMMARY = {"validator_cases_passed": int(VALIDATOR["pass"].sum()), "validator_cases": len(VALIDATOR)}
""")
code("""
PILOT_DBNS = P.pilot_docs(MANIFEST, DOCS, PILOT_DOC_COUNT)
PILOT_STORE = PATHS["pilot"] / ("store" if EXPERIMENT_VERSION == "run002-v1" else f"store_{EXPERIMENT_VERSION}")
if RUN_PILOT and W1:
    ps = make_study(PILOT_STORE, label="pilot")
    ptasks = []
    for dbn in PILOT_DBNS:
        ptasks += ps.eval_tasks([dbn], W1, METHODS, SEQUENCES, unit_filter=P.pilot_filter)
        ptasks += ps.rc_tasks([dbn], W1, unit_filter=lambda u: u["priority_id"] == "P1")
    log(f"pilot: {len(ptasks)} tasks on {PILOT_DBNS}")
    ps.deadline = time.time() + 120                      # 1) deliberate interruption after 2 minutes
    r1 = ps.run_tasks(ptasks, W1, MAX_MODEL_WORKERS, SLOTS_PER_MODEL, CHECKPOINT_EVERY); ps.close()
    ps = make_study(PILOT_STORE, label="pilot")          # 2) resume in a fresh Study (as after a kernel restart)
    r2 = ps.run_tasks(ptasks, W1, MAX_MODEL_WORKERS, SLOTS_PER_MODEL, CHECKPOINT_EVERY); ps.close()
    ps = make_study(PILOT_STORE, label="pilot")          # 3) nothing left to run
    r3 = ps.run_tasks(ptasks, W1, MAX_MODEL_WORKERS, SLOTS_PER_MODEL, CHECKPOINT_EVERY); ps.close()
    pev, prc = A.load_records(PILOT_STORE)
    raw_lines = sum(len(read_jsonl(p)) for p in (PILOT_STORE / "evaluation_results").glob("*.jsonl"))
    PILOT_SUMMARY.update(pilot_tasks=len(ptasks), interrupted_run=r1, resumed_run=r2, rerun_after_completion=r3,
                         final_records_unique=len({r["eval_id"] for r in pev + prc}), final_record_lines=raw_lines,
                         resume_ok=sum(r3["ran"].values()) == 0 and r1["stopped_by_deadline"])
    PDF_ = A.evals_table(pev)
    PQ = A.quality_by_condition(PDF_)
    display(PQ[["model_id", "method", "sequence", "n", "valid_rate", "invalid_rate", "unresolved_rate", "order_compliance",
                "band_consistency", "quote_verified_rate", "page_correct_rate", "mean_model_seconds"]].round(3))
    PQ.to_csv(PATHS["validation"] / "pilot_quality.csv", index=False)
    print({k: PILOT_SUMMARY[k] for k in ("pilot_tasks", "final_records_unique", "final_record_lines", "resume_ok")})
""")
code("""
FIX_STORE = PATHS["validation"] / ("fixtures_store" if EXPERIMENT_VERSION == "run002-v1" else f"fixtures_store_{EXPERIMENT_VERSION}")
def run_model_fixtures(model_ids, label):
    fx = FX.build_model_fixture_docs()
    fdocs = {f["dbn"]: f["doc"] for f in fx}
    funits = {f["dbn"]: [u for u in plan_units(f["doc"]) if u["element_id"] == f["element_id"]] for f in fx}
    fpk = {d: build_packets(fdocs[d], funits[d], ORIG, DET, POLICY) for d in fdocs}
    st = make_study(FIX_STORE, fdocs, funits, fpk, label=label)
    tasks = st.eval_tasks(list(fdocs), model_ids, ["M1", "M2"], SEQUENCES)
    st.run_tasks(tasks, model_ids, MAX_MODEL_WORKERS, SLOTS_PER_MODEL, 10**6); st.close()
    ev, _ = A.load_records(FIX_STORE)
    return pd.DataFrame(FX.score_model_fixtures([r for r in ev if r["model_id"] in model_ids]))

if RUN_PILOT and W1 and RUN_MODEL_FIXTURES:
    FIXRES = run_model_fixtures(W1, "fixture")
    FIXRES.to_csv(PATHS["validation"] / f"model_fixture_results_{EXPERIMENT_VERSION}_wave1.csv", index=False)
    display(FIXRES.pivot_table(index=["fixture_id", "expected"], columns="model_id", values="result",
                               aggfunc=lambda s: f"{(s=='PASS').sum()}/{len(s)}"))
    PILOT_SUMMARY["model_fixture_pass_rate"] = float((FIXRES["result"] == "PASS").mean())
""")
code("""
BENCH = None
prior_bench = sorted(PATHS["validation"].glob("concurrency_benchmark_*.csv"))
if prior_bench and RUN_CONCURRENCY_BENCHMARK:      # benchmark once; later sessions reuse the measured result
    BENCH = pd.read_csv(prior_bench[-1]); log(f"concurrency benchmark reused: {prior_bench[-1].name}")
elif RUN_PILOT and RUN_CONCURRENCY_BENCHMARK and len(W1) > 1:
    d0 = PILOT_DBNS[-1]
    bs = make_study(PATHS["pilot"] / "benchmark" / "_plan")
    btasks = bs.eval_tasks([d0], W1, METHODS, SEQUENCES, unit_filter=lambda u: u["priority_id"] == "P1" and u["element_id"] in ("E02", "E05"))
    configs = [{"label": "sequential_1model_1slot", "models": W1[:1], "workers": 1, "slots": 1},
               {"label": "parallel_1model_4slots", "models": W1[:1], "workers": 1, "slots": 4},
               {"label": "parallel_4models_1slot", "models": W1, "workers": len(W1), "slots": 1},
               {"label": "parallel_4models_4slots", "models": W1, "workers": len(W1), "slots": 4}]
    swap0 = psutil.swap_memory().used
    BENCH = P.benchmark_concurrency(lambda lab: make_study(PATHS["pilot"] / "benchmark" / f"{lab}_{RUN_STAMP}", label=f"benchmark:{lab}"),
                                    btasks, configs, log)
    BENCH["swap_growth_gb"] = round((psutil.swap_memory().used - swap0) / 1e9, 2)
    BENCH.to_csv(PATHS["validation"] / f"concurrency_benchmark_{RUN_STAMP}.csv", index=False)
if BENCH is not None:
    display(BENCH)
    multi = BENCH[BENCH["models"] > 1].sort_values("tasks_per_min", ascending=False)
    if len(multi) and multi.iloc[0]["max_concurrent_models"] >= 2 and BENCH["swap_growth_gb"].max() < 2:
        SLOTS_PER_MODEL = int(multi.iloc[0]["slots_per_model"])
        log(f"concurrency chosen from benchmark: {len(W1)} model workers x {SLOTS_PER_MODEL} slots "
            f"({multi.iloc[0]['tasks_per_min']:.1f} tasks/min vs sequential {BENCH.iloc[0]['tasks_per_min']:.1f})")
    else:
        MAX_MODEL_WORKERS, SLOTS_PER_MODEL = 1, 1
        log("parallel execution did not overlap safely; falling back to sequential execution")
    PILOT_SUMMARY["benchmark"] = BENCH.to_dict("records")
""")
code("""
gate = {"validators": PILOT_SUMMARY["validator_cases_passed"] == PILOT_SUMMARY["validator_cases"]}
if RUN_PILOT and W1:
    tech = PDF_.groupby("model_id")["status"].apply(lambda s: (s == "TECHNICAL_ERROR").mean())
    gate.update(resume_dedup=bool(PILOT_SUMMARY["resume_ok"]) and PILOT_SUMMARY["final_records_unique"] == PILOT_SUMMARY["final_record_lines"],
                every_model_returned_results=set(PDF_["model_id"]) == set(W1), technical_error_rate_below_20pct=bool((tech < 0.2).all()))
PILOT_SUMMARY.update(gate=gate, gate_passed=all(gate.values()), completed_at=now_iso(), pilot_docs=PILOT_DBNS,
                     note="Invalid responses and low fixture pass rates are findings about the models, not pipeline failures; "
                          "no model is dropped or substituted on the basis of the pilot.")
write_json(PATHS["validation"] / "pilot_summary.json", PILOT_SUMMARY)
fz = read_json(FROZEN_PATH); fz.setdefault("pilot_gates", {})[RUN_STAMP] = PILOT_SUMMARY["gate"]; write_json(FROZEN_PATH, fz)
display(pd.Series(gate).to_frame("pilot gate"))
assert PILOT_SUMMARY["gate_passed"] or not RUN_PILOT, "Pilot gate failed - production execution stopped. See outputs/validation/pilot_summary.json"
for m in MODELS:   # per-model configuration frozen before its production evaluations
    if m["available"]:
        p_ = PATHS["config"] / "models" / f"{m['model_id']}.json"
        if not p_.exists():
            write_json(p_, {"frozen_at": now_iso(), **m, "inference": INFER})
""")

# ------------------------------------------------------------------------------------------------ Stage 10
md("""
## Stage 10 - Full experimental execution (cumulative waves 4 -> 7 -> 10)
For each enabled wave, newly introduced models first pass a lightweight compatibility pilot (same frozen protocol), then
run the 25-, 50- and 100-plan milestones in order. Only missing evaluation keys run; matching keys are reused. Each model
is an independent worker (bounded concurrency), plans are processed in selection order, and every attempt and final record
is appended by a single writer thread. After each milestone a cumulative report is written; after each wave an immutable
snapshot (workbook, evidence report, figures) is saved and `reports/latest` is updated. If a time budget ends a wave early,
the snapshot is labelled partial and remaining keys resume on the next run.
""")
code("""
EXEC_RUNS_PATH = PATHS["manifests"] / "execution_runs.jsonl"
def record_run(rec):
    with open(EXEC_RUNS_PATH, "a") as f: f.write(json.dumps(rec, default=str) + "\\n")
def exec_runs(): return read_jsonl(EXEC_RUNS_PATH) if EXEC_RUNS_PATH.exists() else []
STORE = PATHS["out"]           # canonical store: outputs/raw_responses + outputs/evaluation_results
REPORT_STORE = STORE           # reports read this store (falls back to the pilot store if production never ran)
if not RESUME and any((STORE / "evaluation_results").glob("*.jsonl")):
    raise RuntimeError("RESUME=False but production results exist; use a new EXPERIMENT_VERSION / output folder")
def bundle(label, out_dir, wave, html=True, B=None, workbook=True):
    return P.report_bundle(workbook=workbook, basis=globals().get("REPORT_BASIS", "production"), store=REPORT_STORE, out_dir=out_dir, label=label, wave=wave, models=MODELS, cfg=CFG, protocol=PROTOCOL,
                           units_df=UNITS_DF, manifest=MANIFEST, orig=ORIG, det=DET, packets=PACKETS, exec_runs=exec_runs(),
                           docs_quality=DOC_QUALITY, html=html, B=B, log=log, fixtures=fixture_results())
def fixture_results():
    fs = sorted(PATHS["validation"].glob(f"model_fixture_results_{EXPERIMENT_VERSION}_wave*.csv"))
    if not fs:   # fixtures not re-run this cycle: use the latest earlier cycle's results, labelled with their version
        fs = sorted(PATHS["validation"].glob("model_fixture_results_run*_wave*.csv"))
    if not fs:
        return None
    return pd.concat([pd.read_csv(f).assign(fixture_version=f.name.split("model_fixture_results_")[1].rsplit("_wave", 1)[0])
                      for f in fs], ignore_index=True)
def checkpoint_summary(study):
    write_json(PATHS["checkpoints"] / "checkpoint_summary.json", {"updated_at": now_iso(), "completed_keys": len(study.completed),
               "counters": {k: dict(v) for k, v in study.counters.items()}})
""")
code("""
WAVE_STATUS = {}
for wave in [w for w in MODEL_WAVES if RUN_FULL]:
    wave_models = [m["model_id"] for m in MODELS if m["wave"] == wave and m["available"]]
    missing = [m["model_id"] for m in MODELS if m["wave"] == wave and not m["available"]]
    budget = WAVE_TIME_BUDGET_HOURS.get(wave)
    cands = [d for d in (GLOBAL_DEADLINE, (time.time() + budget * 3600) if budget else None) if d]
    deadline = min(cands) if cands else None
    log(f"===== WAVE {wave}: models {wave_models} (unavailable: {missing}) | budget {budget} h =====")
    if GLOBAL_DEADLINE and time.time() > GLOBAL_DEADLINE:
        WAVE_STATUS[wave] = {"status": "NOT_STARTED_RUNTIME_LIMIT"}; break
    if wave > 1 and wave_models:   # lightweight compatibility pilot for newly introduced models (separate store)
        cs = make_study(PILOT_STORE, label=f"compat-pilot-wave{wave}")
        ct = cs.eval_tasks(PILOT_DBNS[:1], wave_models, METHODS, SEQUENCES,
                           unit_filter=lambda u: (u["element_id"], u["priority_id"]) in {("E02", "P1"), ("E05", "P1"), ("E10", "ATT"), ("E12", None)})
        cr = cs.run_tasks(ct, wave_models, MAX_MODEL_WORKERS, SLOTS_PER_MODEL, 10**6); cs.close()
        fx_w = run_model_fixtures(wave_models, f"fixture-wave{wave}")
        fx_w.to_csv(PATHS["validation"] / f"model_fixture_results_{EXPERIMENT_VERSION}_wave{wave}.csv", index=False)
        record_run({"run_stamp": RUN_STAMP, "wave": wave, "sample": "compat-pilot", **cr})
    study = make_study(STORE)
    study.deadline = deadline
    stopped = False
    for s in ACTIVE_SAMPLE_SIZES:
        dbns = list(MANIFEST.loc[MANIFEST[f"in_sample_{s:03d}"]].sort_values("selection_order")["dbn"])
        tasks = []
        for dbn in dbns:
            tasks += study.eval_tasks([dbn], wave_models, METHODS, SEQUENCES)
            if RUN_ROOT_CAUSE:
                tasks += study.rc_tasks([dbn], wave_models)
        res = study.run_tasks(tasks, wave_models, min(MAX_MODEL_WORKERS, len(wave_models)) if PARALLEL else 1,
                              SLOTS_PER_MODEL if PARALLEL else 1, CHECKPOINT_EVERY, on_progress=checkpoint_summary)
        checkpoint_summary(study)
        record_run({"run_stamp": RUN_STAMP, "wave": wave, "sample": s, "workers": min(MAX_MODEL_WORKERS, len(wave_models)),
                    "slots": SLOTS_PER_MODEL, **res})
        stopped = res["stopped_by_deadline"]
        if MILESTONE_REPORTS:
            ctx = bundle(f"wave{wave:02d}_sample{s:03d}", PATHS["reports"] / P.WAVE_DIRS[wave] / f"milestone_sample{s:03d}", wave,
                         html=False, B=200, workbook=False)
            display(ctx["coverage"].groupby(["sample", "model_id"])[["planned", "finalised", "scored"]].sum())
        if stopped:
            log(f"wave {wave}: time budget reached during the {s}-plan milestone; remaining keys resume next run"); break
    study.close()
    snap = PATHS["reports"] / P.WAVE_DIRS[wave] / f"snapshot_{RUN_STAMP}"
    ctx = bundle(f"wave{wave:02d}_{RUN_STAMP}", snap, wave, html=True)
    complete = not stopped and not missing and not bool((~ctx["coverage"]["complete"]).any())
    WAVE_STATUS[wave] = {"status": "COMPLETE" if complete else "PARTIAL", "snapshot": str(snap), "missing_models": missing,
                         "stopped_by_time_budget": stopped}
    log(f"wave {wave} status: {WAVE_STATUS[wave]}")
    for m in wave_models: CLI.unload(MODELS[[x['model_id'] for x in MODELS].index(m)]["ollama_tag"])   # release wave models
    if STOP_AFTER_WAVE == wave or not AUTO_ADVANCE_WAVES:
        break
    if not complete and not CONTINUE_PAST_INCOMPLETE_WAVE:
        log(f"wave {wave} incomplete: not advancing (set CONTINUE_PAST_INCOMPLETE_WAVE=True to continue with coverage flags)"); break
write_json(PATHS["manifests"] / f"wave_status_{RUN_STAMP}.json", WAVE_STATUS)
display(pd.DataFrame(WAVE_STATUS).T)
""")

# ------------------------------------------------------------------------------------------------ Stage 10R (Run 3)
md("""
## Stage 10R - Run 3: focused sections, milestones, holdout tests, master database
Runs only when `RUN3` is set (Stage 3). The scope is in `config/run3_scope.json`: the **original design** (5 sections x
all 7 priorities; 25 plans on Waves 3, 2, 1 with holdout tests, then plans 26-50; 8 conditions) and **dated updates**.
Current scope (updates U1-U4, 2026-12-15):

| Update | What changed |
|---|---|
| U1 | Priorities 1-3 only for now (15 units per plan). Ratings already made for attendance / students with disabilities are kept, outside the current scope |
| U2 | 25 plans on all 10 models first; the plans 26-50 milestones are deferred (`RUN3_SCHEDULE`) |
| U3 | Breadth stage after the 25-plan milestones: plans 1-100 in one condition (M2A) on every model; plans 1-25 reuse the 8-condition ratings (same evaluation key) |
| U4 | Within a milestone units run plan by plan (then priority, then section); the public site is rebuilt after every 5 finished plans |

Milestone order now: **25 plans - Wave 3, holdout tests - Wave 3, 25 plans - Wave 2, holdout tests - Wave 2, 25 plans -
Wave 1, holdout tests - Wave 1, breadth - Waves 3, 2, 1**. The 25-plan milestones use all 8 conditions. Completed evaluation
keys are never re-run; `CEP_RUN3_MAX_MILESTONES=1` stops after one milestone so the saved notebook shows results milestone
by milestone (`scripts/run3_driver.sh`, which rebuilds this notebook from `scripts/build_notebook.py` before each execution).

After every milestone: the master database (`outputs/master/cep_master.sqlite`) is rebuilt from the stores, the figures
are redrawn from the database, the documented workbook is rewritten, and the status file read by the website's Status tab
is updated (also every minute during a run). Plan identifiers and plan text stay in the internal database and workbook only.
""")
code("""
if RUN3:
    from utils import run003 as R3, master_db as MDB
    from utils.prompts import build_messages
    import platform
    R3_DIR = PATHS["out"] / ("run003_smoke" if RUN3_SMOKE else "run003")
    R3_STORE, R3_HOLD_STORE = R3_DIR / "store", R3_DIR / "holdout_store"
    R3_RETEST_STORE = R3_DIR / "retest" / "store"     # U6 side pilot: never read by the main analysis
    R3_DB = (R3_DIR / "cep_master_smoke.sqlite") if RUN3_SMOKE else MDB.DB
    R3_DIR.mkdir(parents=True, exist_ok=True)
    PLAN_ORDER = dict(zip(MANIFEST["dbn"], MANIFEST["selection_order"].astype(int)))
    ORDERED = list(MANIFEST.sort_values("selection_order")["dbn"])
    _flt = R3.focus_filter(FOCUS_ELEMENTS, FOCUS_PRIORITIES)
    if RUN3_SMOKE:   # 1 plan, 2 units, Wave 3, 2 holdout tests: an end-to-end check in a separate folder
        FLT = lambda u: _flt(u) and u["dbn"] == ORDERED[0] and u["priority_id"] == "P1" and u["element_id"] in ("E02", "E07")
        SCHEDULE = [(25, [3])]
    else:
        FLT, SCHEDULE = _flt, RUN3_SCHEDULE
    # plans per milestone: a larger sample adds only the plans not covered by a smaller one
    MS_DBNS, _covered = {}, set()
    for s_, waves_ in SCHEDULE:
        dl = ORDERED[:s_]          # the nested samples are prefixes of the selection order (25, 50, 100 and any other size)
        for w_ in waves_:
            MS_DBNS[f"S{s_:03d}-W{w_}"] = [d for d in dl if d not in _covered]
        _covered |= set(dl)
    # holdout documents (fictional plan): the base plus one variant per test
    HDOCS = [d for d in FX.build_holdout_docs() if not RUN3_SMOKE or d["test_id"] in (None, "H01_root_cause_omitted", "H07_strategy_omitted")]
    H_DOC = {d["dbn"]: d["doc"] for d in HDOCS}
    H_UNITS = {d["dbn"]: [u for u in plan_units(d["doc"]) if u["element_id"] in d["element_ids"] and u["element_id"] in FOCUS_ELEMENTS
                          and (not RUN3_SMOKE or u["element_id"] in ("E02", "E07"))] for d in HDOCS}
    H_PACK = {d: build_packets(H_DOC[d], H_UNITS[d], ORIG, DET, POLICY) for d in H_DOC}
    HOLD_META = {d["dbn"]: {k: d[k] for k in ("test_id", "kind", "description", "expected")} for d in HDOCS}
    N_HOLD_UNITS = sum(len(v) for v in H_UNITS.values())
    R3_MS = R3.plan_milestones(MANIFEST, UNITS, MODELS, SCHEDULE, FLT, len(METHODS) * len(SEQUENCES), N_HOLD_UNITS, RUN3_HOLDOUT_TESTS)
    # breadth stage (scope update U3): many plans, one condition; ratings already made in the 8-condition store are reused
    R3_BREADTH_STORE = R3_DIR / "breadth_store"
    if RUN3_BREADTH:
        B_CONDS = list(RUN3_BREADTH["conditions"])
        if RUN3_SMOKE:   # 2 plans, 1 unit, Wave 3: plan 1 is reused from the smoke 8-condition store, plan 2 is new
            B_DBNS = ORDERED[:2]
            BFLT = lambda u: _flt(u) and u["priority_id"] == "P1" and u["element_id"] == "E02"
        else:
            B_DBNS = ORDERED[:RUN3_BREADTH["plans"]]
            BFLT = _flt
        R3_MS += R3.plan_breadth_milestones(MANIFEST, UNITS, MODELS, RUN3_BREADTH["plans"],
                                            [3] if RUN3_SMOKE else RUN3_BREADTH["waves"], BFLT, B_CONDS, dbns=B_DBNS)
    else:
        B_CONDS, B_DBNS, BFLT = [], [], (lambda u: False)
    # test-retest side pilot (scope update U6): the first plans asked a second time with everything the same (same keys, so
    # same prompts, evidence, digests, options and seeds), in its own store and outside the analysis set. It runs after the
    # 10-plan stage on all waves (that stage keeps its timing) and shares the GPU gate, so it never evicts a running model.
    if RUN3_RETEST and not RUN3_SMOKE:
        RT_DBNS = ORDERED[:RUN3_RETEST["plans"]]
        R3_MS = R3.insert_after_first_stage(R3_MS, R3.plan_retest_milestones(UNITS, MODELS, RT_DBNS, RUN3_RETEST["waves"], FLT,
                                                                             len(METHODS) * len(SEQUENCES)))
        R3_RETEST_STORE.mkdir(parents=True, exist_ok=True)
    else:
        RT_DBNS = []
    B_SET = set(B_DBNS)
    def B_KEEP(r):       # a record that belongs to the breadth set (used to reuse 8-condition ratings)
        return r["dbn"] in B_SET and f"{r['method']}{r['sequence']}" in B_CONDS and BFLT(r)
    def IN_SCOPE(r):     # a record of the 8-condition store inside the current scope (U1: priorities 1-3)
        return FLT(r) and any(r["dbn"] in v for v in MS_DBNS.values())
    _PLAN_MS = {}
    for _mid, _dl in MS_DBNS.items():      # plan -> the sample size of the first milestone that rates it
        for _d in _dl:
            _PLAN_MS.setdefault(_d, int(_mid[1:4]))
    def milestone_of(r):
        return f"{_PLAN_MS.get(r['dbn'], '?')} plans - Wave {r.get('model_wave')}"
    def breadth_milestone_of(r):
        return f"Breadth: {len(B_DBNS)} plans - Wave {r.get('model_wave')}"
    R3_SCOPE = read_json(PATHS["config"] / "run3_scope.json")
    INFER = PROTOCOL["inference"]
    MODEL_INFO = {m["model_id"]: {"wave": m["wave"], "display_name": m.get("display_name"), "size": m.get("parameter_size"),
                                  "quantization": m.get("quantization"), "ollama_tag": m["ollama_tag"],
                                  "digest": (m.get("digest") or "")[:12]} for m in MODELS}
    R3_SETUP = {
        "experiment_version": EXPERIMENT_VERSION, "methodology_hash": PROTOCOL["methodology_hash"],
        "evidence_config_hash": PROTOCOL["evidence_config_hash"], "smoke_test": RUN3_SMOKE,
        "sections": [{"element_id": e, "name": R3.ELEMENT_TEXT[e], "group": R3.SECTION_GROUP[e]} for e in FOCUS_ELEMENTS],
        "priorities": FOCUS_PRIORITIES or R3.PRIORITY_ORDER, "priority_run_order": R3.PRIORITY_ORDER,
        "schedule": [{"plans": s_, "waves": w_} for s_, w_ in SCHEDULE],
        "breadth": ({"plans": len(B_DBNS), "conditions": B_CONDS, "waves": RUN3_BREADTH["waves"],
                     "note": "one condition over many plans; plans already rated in the 8-condition run are reused"}
                    if RUN3_BREADTH else None),
        "retest": ({"plans": len(RT_DBNS), "waves": RUN3_RETEST["waves"],
                    "note": "side pilot outside the analysis set: the first plans asked a second time with everything the same"}
                   if RT_DBNS else None),
        "original_scope": R3_SCOPE["original"], "scope_updates": R3_SCOPE["updates"],
        "conditions": [{"id": f"{m}{q}", "method": R3.METHOD_TEXT[m], "order": R3.SEQ_TEXT[q]} for m in METHODS for q in SEQUENCES],
        "models": MODEL_INFO,
        "holdout_tests": [{"id": d["test_id"], "element_id": d["element_ids"][0], "kind": d["kind"], "description": d["description"],
                           "expected": d["expected"]} for d in HDOCS if d["test_id"]],
        "holdout_version": FX.HOLDOUT_VERSION,
        "parameters": {"temperature": TEMPERATURE, "top_k": TOP_K, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT,
                       "confidence_thresholds": CONFIDENCE_THRESHOLDS, "max_reassessments": MAX_REASSESSMENTS,
                       "max_format_repairs": MAX_FORMAT_REPAIRS, "max_technical_retries": MAX_TECHNICAL_RETRIES,
                       "request_timeout_s": REQUEST_TIMEOUT_S, "seed_rule": INFER["seed_rule"],
                       "concurrency": f"{MAX_MODEL_WORKERS} model workers x {SLOTS_PER_MODEL} requests",
                       "prompt_version": PROMPT_VERSION, "score_convention": SCORE_CONVENTION},
        "hardware": {"machine": platform.machine(), "system": platform.platform(terse=True),
                     "ram_gb": round(psutil.virtual_memory().total / 1e9), "inference": "Ollama, local"},
        "eta_basis": {"benchmark_rates_per_min": RUN3_EST_RATE,
                      "note": "first ETAs use benchmark rates; each wave's measured rate replaces them after 5 minutes"},
        "privacy": "status file: no school codes or plan text"}
    STATUS = R3.Status(R3_SETUP, R3_MS, RUN3_EST_RATE, path=R3_DIR / "status.json",
                       site_builder=None if RUN3_SMOKE else WORK_DIR / "site" / "build_status.py")
    # static tables for the database and workbook: prompts, extracts, parameters
    R3_PROMPTS = R3.prompt_templates(build_messages, ORIG, DET, FOCUS_ELEMENTS, METHODS, SEQUENCES)
    _ext = []
    _plan_sets = [(d, FLT) for dl in MS_DBNS.values() for d in dl] + [(d, BFLT) for d in B_DBNS]
    for d, f_ in _plan_sets:
            for u in UNITS[d]:
                if u["applicability"] == "APPLICABLE" and f_(u) and u["unit_id"] in PACKETS[d]:
                    pk = PACKETS[d][u["unit_id"]]
                    _ext.append({"evidence_packet_id": pk["packet_id"], "unit_id": u["unit_id"], "dbn": d,
                                 "plan_ref": f"plan #{PLAN_ORDER[d]}", "element_id": u["element_id"], "priority_id": u["priority_id"],
                                 "priority_label_in_plan": u.get("source_label"), "pages": ", ".join(map(str, pk["meta"]["pages"])),
                                 "chars": pk["meta"]["chars_used"], "truncated": pk["meta"]["truncated_primary"],
                                 "primary_coverage": pk["meta"]["primary_coverage"], "extract_text": pk["text"]})
    for d, pks in H_PACK.items():
        for uid, pk in pks.items():
            _ext.append({"evidence_packet_id": pk["packet_id"], "unit_id": uid, "dbn": d, "plan_ref": f"fictional plan {d}",
                         "element_id": pk["meta"]["element_id"], "priority_id": pk["meta"]["priority_id"],
                         "priority_label_in_plan": "SYNTHETIC", "pages": ", ".join(map(str, pk["meta"]["pages"])),
                         "chars": pk["meta"]["chars_used"], "truncated": pk["meta"]["truncated_primary"],
                         "primary_coverage": pk["meta"]["primary_coverage"], "extract_text": pk["text"]})
    R3_EXTRACTS = pd.DataFrame(_ext).drop_duplicates("evidence_packet_id")
    R3_PARAMS = ([{"group": "protocol", "key": k, "value": json.dumps(v, default=str)} for k, v in
                  {"experiment_version": EXPERIMENT_VERSION, "methodology_hash": PROTOCOL["methodology_hash"],
                   "evidence_config_hash": PROTOCOL["evidence_config_hash"], "rc_spec_hash": PROTOCOL["rc_spec_hash"],
                   "frozen_protocol_file": FROZEN_PATH.name, "prompt_version": PROMPT_VERSION,
                   "validation_version": PROTOCOL["core"]["validation_version"], "score_bands": PROTOCOL["core"]["score_bands"],
                   "rubric_original_sha256": ORIG["sha256"], "rubric_detailed_sha256": DET["sha256"],
                   "tokenizer_calibration_from": CPT_FROM_VERSION, "holdout_version": FX.HOLDOUT_VERSION,
                   "focus_elements": FOCUS_ELEMENTS, "focus_priorities": FOCUS_PRIORITIES or "all 7", "schedule": SCHEDULE,
                   "breadth": RUN3_BREADTH, "scope_updates": [u["id"] + " " + u["title"] for u in R3_SCOPE["updates"]],
                   "sample_seed": SEED}.items()] +
                 [{"group": "inference", "key": k, "value": json.dumps(v, default=str)} for k, v in INFER.items()] +
                 [{"group": "run", "key": k, "value": json.dumps(v, default=str)} for k, v in R3_SETUP["parameters"].items()])
    R3_README = [
        "Run 3 - focused sections of SY 2025-26 CEPs, rated by local models. INTERNAL: contains school codes and plan text.",
        f"Experiment version {EXPERIMENT_VERSION}; methodology hash {PROTOCOL['methodology_hash']}; evidence hash {PROTOCOL['evidence_config_hash']}.",
        "Results: one row per evaluation. 'what_this_row_is' and 'nuances' explain each row; the Columns sheet defines every column.",
        "Held_Out: evaluations without a score (invalid after one repair, abstained, technical error). Never zero-filled.",
        "Holdout_Tests: fictional-plan tests (omitted / conflicting evidence, formatting controls) paired with the base rating.",
        "Prompts: exact prompt text per section x method x order (evidence replaced by a marker). Extracts: the evidence each row assessed.",
        "Parameters and Milestones: the protocol, inference settings and run status at the time of writing.",
        "Scope: the original design and dated updates are in config/run3_scope.json. Results cover the current scope only "
        "(priorities 1-3); ratings made earlier outside it are kept in the database under 'run003 focus - outside current scope'.",
        "Breadth: one condition over many plans (scope update U3); 'reused_from_8_condition_run' marks ratings taken from the 8-condition run.",
        "Scores follow the study convention (L1 0-24, L2 25-49, L3 50-74, L4 75-100). Not official NYCPS ratings; no human reference scores.",
        "Full method: docs/METHODOLOGY.md. Changes: docs/CHANGELOG.md and config/cicp_changes.json."]
    # Run 3 scope is recorded in the frozen protocol (scope changes are logged, never silent)
    fz = read_json(FROZEN_PATH)
    scope_now = {"focus_elements": FOCUS_ELEMENTS, "focus_priorities": FOCUS_PRIORITIES, "schedule": SCHEDULE,
                 "breadth": RUN3_BREADTH, "retest": RUN3_RETEST if RT_DBNS else None, "run_order": "plan, priority, section",
                 "holdout_version": FX.HOLDOUT_VERSION, "smoke": RUN3_SMOKE}
    hist = fz.setdefault("run3_scope_history", [])
    if not hist or {k: v for k, v in hist[-1].items() if k != "at"} != json.loads(json.dumps(scope_now)):
        hist.append({"at": now_iso(), **scope_now}); write_json(FROZEN_PATH, fz)
    display(pd.DataFrame(R3_MS)[["id", "label", "models", "plans_new", "units", "conditions", "planned", "note"]])
    display(Markdown(f"**Planned:** {sum(m['planned'] for m in R3_MS):,} evaluations in {len(R3_MS)} milestones; "
                     f"{len(R3_EXTRACTS):,} evidence extracts; {len(R3_PROMPTS)} prompt templates; "
                     f"{len(HDOCS) - 1} holdout tests on {N_HOLD_UNITS} fictional units."))
""")
code("""
if RUN3:
    def holdout_summary(mids):
        pr = pd.DataFrame(FX.score_holdout_tests([r for r in R3.load_store(R3_HOLD_STORE) if r["model_id"] in mids]))
        if pr.empty:
            return {}
        rate = lambda g: {k.lower(): round(float((g["result"] == k).mean()), 3) for k in ("PASS", "PARTIAL", "FAIL", "NOT_EVALUABLE")} | {"n": int(len(g))}
        return {"tests": int(len(pr)), "by_kind": {k: rate(g) for k, g in pr.groupby("kind")},
                "by_model": {m: rate(g) for m, g in pr.groupby("model_id")}}

    def r3_publish():
        t0 = time.time()
        pairs = pd.DataFrame(FX.score_holdout_tests(R3.load_store(R3_HOLD_STORE)))
        if not pairs.empty:
            pairs.to_csv(R3_DIR / "holdout_tests.csv", index=False)
        sources = [{"run_label": "run003 focus", "store": R3_STORE, "experiment_version": EXPERIMENT_VERSION, "kind": "main",
                    "filter": IN_SCOPE},
                   {"run_label": "run003 focus - outside current scope", "store": R3_STORE, "experiment_version": EXPERIMENT_VERSION,
                    "kind": "main", "filter": lambda r: not IN_SCOPE(r)},          # kept (e.g. attendance/SWD before U1), not analysed
                   {"run_label": "run003 holdout", "store": R3_HOLD_STORE, "experiment_version": EXPERIMENT_VERSION, "kind": "holdout"}]
        if RUN3_BREADTH:
            sources.append({"run_label": "run003 breadth", "store": R3_BREADTH_STORE, "experiment_version": EXPERIMENT_VERSION,
                            "kind": "breadth", "reuse": {"store": R3_STORE, "keep": B_KEEP},
                            "row_label": "Breadth evaluation (real plan, one condition)", "milestone_of": breadth_milestone_of})
        if RT_DBNS:          # U6 side pilot: its own run label, never part of 'run003 focus'
            sources.append({"run_label": "run003 retest", "store": R3_RETEST_STORE, "experiment_version": EXPERIMENT_VERSION,
                            "kind": "retest", "row_label": "Test-retest side pilot (a main-run rating asked again)"})
        if not RUN3_SMOKE:
            sources += [{"run_label": "run002-v1 pilot", "store": PATHS["pilot"] / "store", "experiment_version": "run002-v1", "kind": "pilot"},
                        {"run_label": "run002-v2 pilot", "store": PATHS["pilot"] / "store_run002-v2", "experiment_version": "run002-v2", "kind": "pilot"},
                        {"run_label": "run002-v2 breadth", "store": PATHS["out"] / "breadth" / "store", "experiment_version": "run002-v2", "kind": "breadth"}]
        snap = STATUS.snapshot()
        MDB.update(sources, plan_order=PLAN_ORDER, models=MODELS, holdout_meta=HOLD_META, prompts=R3_PROMPTS, extracts=R3_EXTRACTS,
                   params=R3_PARAMS, milestones=snap["milestones"], holdout_pairs=pairs, db=R3_DB, milestone_of=milestone_of)
        figs = MDB.figures(db=R3_DB, out=R3_DIR / "figures")
        brows = pd.DataFrame()
        if RUN3_BREADTH:
            figs += MDB.breadth_figures(db=R3_DB, out=R3_DIR / "figures")
            brows = MDB.read("SELECT * FROM evaluations WHERE run_label = 'run003 breadth'", R3_DB)
            if len(brows):
                brows.to_csv(R3_DIR / "run003_breadth.csv.gz", index=False)
        rows = MDB.read("SELECT * FROM evaluations WHERE run_label IN ('run003 focus', 'run003 holdout')", R3_DB)
        R3.write_workbook(R3_DIR / "run003_results.xlsx", rows=rows, holdout_pairs=pairs, prompts=R3_PROMPTS, extracts=R3_EXTRACTS,
                          params=R3_PARAMS, milestones=snap["milestones"], readme=R3_README, breadth=brows)
        rows.to_csv(R3_DIR / "run003_results.csv.gz", index=False)
        if RT_DBNS:
            try:                 # pairs each retest rating with its original (outputs/run003/retest/); never stops the run
                from utils import retest as RT
                RT.report(log=log)
            except Exception as e:
                log(f"run3: retest report failed (ignored): {e!r}")
        log(f"run3 published: {len(rows):,} rows, {len(figs)} figures, database {R3_DB.name} ({time.time() - t0:.0f}s)")
        return rows, pairs, figs

    from utils.model_runner import FINAL_STATUSES
    def r3_tasks(M):
        # (study, tasks, store, plan_of) for one milestone; breadth reuses finished 8-condition keys
        mids, plan_of = M["models"], None
        if M["kind"] == "main":
            st = make_study(R3_STORE, label=f"run003:{M['id']}")
            tasks = st.eval_tasks(MS_DBNS[M["id"]], mids, METHODS, SEQUENCES, unit_filter=FLT)
            tasks.sort(key=lambda t: (R3.unit_sort_key(t["unit"], PLAN_ORDER), t["method"], t["sequence"]))
            store_ = R3_STORE
            plan_of = {t["eval_id"]: PLAN_ORDER[t["unit"]["dbn"]] for t in tasks}
        elif M["kind"] == "breadth":
            st = make_study(R3_BREADTH_STORE, label=f"run003:{M['id']}")
            tasks = [t for t in st.eval_tasks(B_DBNS, mids, sorted({c[:2] for c in B_CONDS}), sorted({c[2:] for c in B_CONDS}),
                                              unit_filter=BFLT) if f"{t['method']}{t['sequence']}" in B_CONDS]
            tasks.sort(key=lambda t: (R3.unit_sort_key(t["unit"], PLAN_ORDER), t["method"], t["sequence"]))
            _main_done = {r["eval_id"] for r in R3.load_store(R3_STORE) if r["status"] in FINAL_STATUSES}
            st.completed |= {t["eval_id"] for t in tasks} & _main_done
            store_ = R3_BREADTH_STORE
            plan_of = {t["eval_id"]: PLAN_ORDER[t["unit"]["dbn"]] for t in tasks}
        elif M["kind"] == "retest":            # U6: same keys as the main run, in the side-pilot store
            st = make_study(R3_RETEST_STORE, label=f"run003:{M['id']}")
            tasks = st.eval_tasks(RT_DBNS, mids, METHODS, SEQUENCES, unit_filter=FLT)
            tasks.sort(key=lambda t: (R3.unit_sort_key(t["unit"], PLAN_ORDER), t["method"], t["sequence"]))
            store_ = R3_RETEST_STORE
            plan_of = {t["eval_id"]: PLAN_ORDER[t["unit"]["dbn"]] for t in tasks}
        else:
            st = make_study(R3_HOLD_STORE, H_DOC, H_UNITS, H_PACK, label=f"run003:{M['id']}")
            tasks = st.eval_tasks(list(H_DOC), mids, METHODS, SEQUENCES)
            store_ = R3_HOLD_STORE
        return st, tasks, store_, plan_of

    # every milestone not yet started shows what is already done (e.g. after a schedule change, or reusable breadth keys)
    for M_ in R3_MS:
        x_ = STATUS.m(M_["id"])
        if x_["status"] != "complete":
            st_, t_, _, po_ = r3_tasks(M_)
            x_["done"] = len({t["eval_id"] for t in t_} & st_.completed)
            if po_:                              # finished plans, from the stores (not from an older status entry)
                by_ = {}
                for t in t_:
                    by_.setdefault(po_[t["eval_id"]], []).append(t["eval_id"] in st_.completed)
                fin_ = sorted(k for k, v in by_.items() if all(v))
                x_["plans_planned"], x_["plans_done"], x_["plans_finished"] = len(by_), len(fin_), fin_
            else:
                for k_ in ("plans_planned", "plans_done", "plans_finished"):
                    x_.pop(k_, None)
            st_.close()
            if x_["status"] == "running":       # left over from an execution that was stopped
                x_["status"] = "partial" if x_["done"] else "pending"

    import threading
    _PUB_LOCK = threading.Lock()
    def r3_push_site(reason):
        # rebuild and push the public site (site/push_status.py: builders, privacy scan, commit, push); never blocks the run
        if RUN3_SMOKE or not RUN3_PUSH_SITE:
            return
        try:
            (R3_DIR / "logs").mkdir(parents=True, exist_ok=True)
            subprocess.Popen([str(WORK_DIR / ".venv" / "bin" / "python"), str(WORK_DIR / "site" / "push_status.py"), "--once",
                              "--reason", reason], cwd=str(WORK_DIR), stdout=open(R3_DIR / "logs" / "site_push.log", "a"),
                             stderr=subprocess.STDOUT)
            log(f"run3: site push requested ({reason})")
        except Exception as e:
            log(f"run3: site push not started (ignored): {e!r}")
    def r3_progress(study):
        # status every minute; every RUN3_PUBLISH_EVERY_PLANS finished plans in any running milestone, refresh the database,
        # figures and workbook, then push the site (the pusher waits for results_plans_done)
        STATUS.tick(study)
        if not RUN3_PUBLISH_EVERY_PLANS:
            return
        N_ = RUN3_PUBLISH_EVERY_PLANS
        due = [x for x in (STATUS.m(i) for i in STATUS.running())
               if x.get("plans_planned") and (x.get("plans_done") or 0) // N_ > (x.get("results_plans_done") or 0) // N_]
        if due and _PUB_LOCK.acquire(blocking=False):
            try:
                got = {x["id"]: x.get("plans_done") or 0 for x in due}
                log("run3: " + "; ".join(f"{got[x['id']]} of {x['plans_planned']} plans finished in {x['id']}" for x in due)
                    + "; refreshing results")
                r3_publish()
                for x in due:
                    x["results_plans_done"], x["results_at"] = got[x["id"]], now_iso()
                STATUS.write(force=True)
                r3_push_site("; ".join(f"{x['label']}: {got[x['id']]} of {x['plans_planned']} plans" for x in due))
            except Exception as e:      # a reporting problem never stops the run
                log(f"run3: results refresh failed (ignored): {e!r}")
            finally:
                _PUB_LOCK.release()

    STATUS.write(force=True)
    try:                                    # results current at the start of every execution (the site reads the database)
        r3_publish()
        if STATUS._cur is None:
            for x_ in STATUS.ms:
                if x_["status"] != "pending":
                    x_["results_plans_done"], x_["results_at"] = x_.get("plans_done"), now_iso()
            STATUS.write(force=True)
    except Exception as e:
        log(f"run3: start-of-execution publish failed (ignored): {e!r}")
    TAILS = {R3_STORE: R3.StoreTail(R3_STORE), R3_HOLD_STORE: R3.StoreTail(R3_HOLD_STORE)}   # one incremental reader per store
    TAILS[R3_BREADTH_STORE] = R3.MultiTail(R3.StoreTail(R3_BREADTH_STORE), TAILS[R3_STORE])  # breadth counts reused rows too
    TAILS[R3_RETEST_STORE] = R3.StoreTail(R3_RETEST_STORE)
    from utils.model_runner import ModelGate
    from utils.common import JsonlWriter
    _WAVE_OF = {m["model_id"]: m["wave"] for m in MODELS}
    _ran = 0
    while True:
        # the window: the earliest unfinished milestone (the head) and the next ones, up to RUN3_OVERLAP
        window = []
        for M in R3_MS:
            st, tasks, store_, plan_of = r3_tasks(M)
            ids = [t["eval_id"] for t in tasks]
            done0 = len(set(ids) & st.completed)
            if done0 >= len(ids):                       # finished earlier: record it (once) and move on
                if (STATUS.m(M["id"])["status"] != "complete" or STATUS.m(M["id"])["planned"] != len(ids)
                        or (plan_of and STATUS.m(M["id"]).get("plans_done") is None)):
                    STATUS.start(M["id"], ids, TAILS[store_], done0, plan_of, study=st)
                    STATUS.finish(M["id"], st, {"stopped_by_deadline": False}, holdout_summary(M["models"]) if M["kind"] == "holdout" else None)
                STATUS.m(M["id"])["results_complete"] = True
                st.close(); continue
            # breadth reuses the 8-condition ratings, so it never runs beside an unfinished 8-condition milestone of its wave
            if window and M["kind"] == "breadth" and any(w["M"]["kind"] == "main" and w["M"]["wave"] == M["wave"] for w in window):
                st.close(); break
            window.append({"M": M, "st": st, "tasks": tasks, "store": store_, "plan_of": plan_of, "ids": ids, "done0": done0})
            if len(window) >= max(1, RUN3_OVERLAP):
                break
        if not window or (RUN3_MAX_MILESTONES is not None and _ran >= RUN3_MAX_MILESTONES):
            for w in window:
                w["st"].close()
            break
        head = window[0]
        GATE = ModelGate(RUN3_GPU_BUDGET, MAX_MODEL_WORKERS, {m: RUN3_GPU_WEIGHT.get(_WAVE_OF[m], 1.0) for m in _WAVE_OF})
        WRITER = JsonlWriter()                          # one writer for every store file of the window
        for w in window:
            _w0, w["st"].writer = w["st"].writer, WRITER
            _w0.close()
            w["st"].deadline = GLOBAL_DEADLINE
            STATUS.start(w["M"]["id"], w["ids"], TAILS[w["store"]], w["done0"], w["plan_of"], study=w["st"])
        log(f"===== Run 3 milestone {head['M']['label']}: {len(head['ids']) - head['done0']:,} of {len(head['ids']):,} "
            f"evaluations to run =====" + ("" if len(window) == 1 else
            "; overlapping with " + ", ".join(f"{w['M']['label']} ({len(w['ids']) - w['done0']:,} to run)" for w in window[1:])
            + f"; GPU budget {RUN3_GPU_BUDGET:g}"))
        RES = {}
        def _run_one(rank, w):
            try:
                RES[w["M"]["id"]] = w["st"].run_tasks(w["tasks"], w["M"]["models"], MAX_MODEL_WORKERS, SLOTS_PER_MODEL, 50,
                                                      on_progress=r3_progress, gate=GATE, gate_rank=rank)
            except Exception as e:
                log(f"run3: {w['M']['id']} stopped by an error: {e!r}")
                RES[w["M"]["id"]] = {"error": repr(e), "stopped_by_deadline": False}
            finally:
                if rank == 0:       # the head is done: the others take no new work and finish what they hold
                    for o in window[1:]:
                        o["st"].stop_flag.set()
        THS = [threading.Thread(target=_run_one, args=(r_, w), name=f"milestone-{w['M']['id']}") for r_, w in enumerate(window)]
        for th in THS:
            th.start()
        _t_reg = time.time()
        while GATE.runs < len(window) and time.time() - _t_reg < 120 and any(th.is_alive() for th in THS):
            time.sleep(0.2)                              # every milestone has registered its models: then open the gate
        GATE.open()
        for th in THS:
            th.join()
        WRITER.close()
        log("run3: model starts in this window: " + "; ".join(
            f"{time.strftime('%H:%M', time.localtime(t_))} {m_} ({window[k_[0]]['M']['id']})" for t_, m_, k_ in GATE.history))
        for w in window:
            res = RES.get(w["M"]["id"], {"stopped_by_deadline": False})
            STATUS.finish(w["M"]["id"], w["st"], res, holdout_summary(w["M"]["models"]) if w["M"]["kind"] == "holdout" else None)
            record_run({"run_stamp": RUN_STAMP, "run3_milestone": w["M"]["id"], "models": w["M"]["models"],
                        "overlap_rank": window.index(w), **{k: v for k, v in res.items()}})
        # release models that the next milestones do not use (Ollama also unloads idle models when it needs room)
        _i = R3_MS.index(head["M"])
        _keep = {m_ for M_ in R3_MS[_i + 1:_i + 1 + max(1, RUN3_OVERLAP)] for m_ in M_["models"]}
        for m_ in head["M"]["models"]:
            if m_ not in _keep:
                CLI.unload(MODELS[[x["model_id"] for x in MODELS].index(m_)]["ollama_tag"])
        with _PUB_LOCK:
            r3_publish()
        for w in window:
            _x = STATUS.m(w["M"]["id"])
            _x["results_complete"] = _x["status"] == "complete"
            _x["results_plans_done"], _x["results_at"] = _x.get("plans_done"), now_iso()
        STATUS.write(force=True)
        _hx = STATUS.m(head["M"]["id"])
        r3_push_site(f"{head['M']['label']} {_hx['status']}")
        _ran += 1
        if RES.get(head["M"]["id"], {}).get("stopped_by_deadline"):
            log("Run 3: time budget reached; the remaining keys resume on the next execution"); break
""")
code("""
if RUN3:
    ROWS, PAIRS, FIGS = r3_publish()
    SNAP = STATUS.snapshot()
    ov = SNAP["overall"]
    display(Markdown(f"### Run 3 status ({SNAP['updated_at'][:16]} UTC)\\n"
                     f"**{ov['done']:,} of {ov['planned']:,} evaluations done ({100 * ov['progress']:.1f}%)**; "
                     f"{ov['remaining']:,} remaining; runtime so far {ov['runtime_min'] / 60:.1f} h; "
                     f"estimated time left {ov['eta_min'] / 60:.1f} h (finish about {ov['eta_finish']})."))
    display(pd.DataFrame(SNAP["milestones"])[["label", "status", "planned", "done", "remaining", "progress", "runtime_min",
                                              "rate_per_min", "eta_min", "eta_basis"]].round(3))
    MAIN = ROWS[ROWS["source_kind"] == "main"].copy()
    if len(MAIN):
        MAIN["held_out"] = MAIN["held_out"].astype(bool)
        MAIN["condition"] = MAIN["method"] + MAIN["sequence"]
        SC = MAIN[~MAIN["held_out"]]
        display(Markdown("**Mean level (1-4) by model and condition** (scored evaluations)"))
        display(SC.pivot_table(index=["wave", "model_id"], columns="condition", values="level", aggfunc="mean").round(2))
        display(Markdown("**Mean level by section and model**"))
        display(SC.pivot_table(index=["section_group", "element_id", "element"], columns="model_id", values="level", aggfunc="mean").round(2))
        display(Markdown("**Mean level by priority and model**"))
        display(SC.pivot_table(index="priority", columns="model_id", values="level", aggfunc="mean").round(2))
        display(Markdown("**Held out (no score) and why**"))
        ho = MAIN[MAIN["held_out"]]
        display(ho.groupby(["model_id", "held_out_reason"]).size().rename("evaluations").to_frame() if len(ho) else
                pd.DataFrame({"held out": [0]}))
        display(Markdown("**Evidence, second looks and runtime by model**"))
        display(MAIN.groupby(["wave", "model_id"]).agg(
            evaluations=("eval_id", "size"), scored=("held_out", lambda s: int((~s).sum())),
            quotes_offered=("quotes_offered", "sum"), quotes_verified=("quotes_verified_verbatim", "sum"),
            second_looks=("second_looks", lambda s: int((s.fillna(0) > 0).sum())),
            format_repairs=("format_repairs", lambda s: int((s.fillna(0) > 0).sum())),
            mean_model_s=("model_seconds", "mean"), model_hours=("model_seconds", lambda s: s.sum() / 3600),
            output_tokens=("output_tokens", "sum")).round(2))
        EVR = A.evals_table([r for r in R3.load_store(R3_STORE) if IN_SCOPE(r)])   # current scope only (U1)
        CON = A.contrasts(EVR, B=BOOTSTRAP_B)
        AGR = A.model_agreement(EVR)
        CON.to_csv(R3_DIR / "contrasts.csv", index=False); AGR.to_csv(R3_DIR / "model_agreement.csv", index=False)
        with MDB._con(R3_DB) as _c:
            MDB._replace(_c, "contrasts", CON); MDB._replace(_c, "model_agreement", AGR)
        if not CON.empty:
            display(Markdown("**Primary contrasts, pooled** (same model and unit; 95% CI from a plan-clustered bootstrap, "
                             f"B={BOOTSTRAP_B}, seed {BOOTSTRAP_SEED})"))
            _cols = [c for c in ("contrast", "n_pairs", "n_schools", "exact_agreement", "adjacent_agreement", "weighted_kappa",
                                 "weighted_kappa_ci95", "mean_level_diff_r_minus_l", "mean_level_diff_ci95") if c in CON]
            display(CON[CON["description"].str.endswith("pooled")][_cols].round(3))
        if not AGR.empty:
            display(Markdown("**Agreement among models** (Krippendorff's alpha, ordinal; 1 = perfect, 0 = chance)")); display(AGR.round(3))
        display(Markdown("**Example documented rows** (the full set is in the workbook and the master database)"))
        display(MAIN[["what_this_row_is", "level", "score_0_100", "rationale", "nuances", "model_seconds"]].head(8))
    if len(PAIRS):
        display(Markdown("**Holdout tests** (PASS = rating moved in the expected direction; for conflicting evidence a flagged "
                         "contradiction also counts; PARTIAL = score lower but level unchanged)"))
        display(PAIRS.pivot_table(index=["kind", "test_id", "expected"], columns="model_id", values="result",
                                  aggfunc=lambda s: f"{(s == 'PASS').sum()}/{len(s)}"))
    BR = MDB.read("SELECT * FROM evaluations WHERE run_label = 'run003 breadth'", R3_DB) if RUN3_BREADTH else pd.DataFrame()
    if len(BR):
        BR["held_out"] = BR["held_out"].astype(bool)
        BSC = BR[~BR["held_out"]]
        display(Markdown(f"### Breadth stage: {BR['dbn'].nunique()} plans so far, one condition ({', '.join(B_CONDS)})\\n"
                         f"{len(BR):,} ratings ({int(BR['reused_from_8_condition_run'].astype(bool).sum()):,} reused from the "
                         f"8-condition run), {len(BSC):,} with a score, {int(BR['held_out'].sum()):,} held out."))
        display(Markdown("**Breadth: mean level by model and section**"))
        display(BSC.pivot_table(index=["wave", "model_id"], columns="element_id", values="level", aggfunc="mean").round(2))
        display(Markdown("**Breadth: mean level by priority and model**"))
        display(BSC.pivot_table(index="priority", columns="model_id", values="level", aggfunc="mean").round(2))
        _brecs = R3.load_store(R3_BREADTH_STORE)
        _have = {r["eval_id"] for r in _brecs}
        _brecs += [r for r in R3.load_store(R3_STORE) if B_KEEP(r) and r["eval_id"] not in _have]
        BAGR = A.model_agreement(A.evals_table(_brecs))
        BAGR.to_csv(R3_DIR / "breadth_model_agreement.csv", index=False)
        with MDB._con(R3_DB) as _c:
            MDB._replace(_c, "breadth_model_agreement", BAGR)
        if not BAGR.empty:
            display(Markdown("**Breadth: agreement among models** (Krippendorff's alpha, ordinal)")); display(BAGR.round(3))
    for f in FIGS:
        display(Markdown(f"**{f['figure']}** - {f['caption']}")); display(Image(filename=f["png"], width=760))
    display(Markdown(f"Master database: `{R3_DB}` (tables: runs, evaluations, holdout_tests, prompts, extracts, parameters, "
                     "models, milestones, changes). Workbook: `" + str(R3_DIR / "run003_results.xlsx") + "`."))
    display(MDB.read("SELECT run_label, kind, experiment_version, evaluations, scored, held_out, updated_at FROM runs", R3_DB))
    if RT_DBNS:              # U6 side pilot, outside the analysis set: the same rating asked twice
        from utils import retest as RT
        _rt = read_json(RT.OUT / "retest_summary.json") if (RT.OUT / "retest_summary.json").exists() else {}
        if _rt.get("pairs", (_rt.get("overall") or {}).get("pairs", 0)):
            display(Markdown("### Test-retest side pilot (outside the analysis set)\\n" + (RT.OUT / "retest_report.md").read_text()
                             .split("\\n", 1)[1]))
        else:
            display(Markdown(f"### Test-retest side pilot\\nNo retest ratings yet: plans 1-{len(RT_DBNS)} are asked again after "
                             "the 10-plan stage finishes on all waves."))
""")
code("""
if RUN3:
    _recs = R3.load_store(R3_STORE) + R3.load_store(R3_HOLD_STORE) + R3.load_store(R3_BREADTH_STORE)   # breadth never re-runs a key
    _ids = [r["eval_id"] for r in _recs]
    _sc = [r for r in _recs if r["status"] in R3.SCORED]
    _v2 = PATHS["config"] / "frozen_protocol_run002-v2.json"
    R3_QA = {"rubric_files_unchanged": RUBRIC_HASHES_BEFORE == {"original": sha256_file(ORIGINAL_RUBRIC), "detailed": sha256_file(DETAILED_RUBRIC)},
             "raw_corpus_unchanged": P.corpus_signature(RAW_PDF_DIR) == read_json(PATHS["manifests"] / "corpus_inventory.meta.json")["signature"],
             "samples_nested_unique_hash_verified": bool(NEST["nested"] and NEST["unique_dbn"] and COPIES["hash_verified"].all()),
             "registry_10_models_3_waves": len(MODELS) == 10 and [m["wave"] for m in MODELS] == [1] * 4 + [2] * 3 + [3] * 3,
             "no_duplicate_final_keys": len(_ids) == len(set(_ids)),
             "all_records_this_protocol": all(r.get("methodology_hash") == PROTOCOL["methodology_hash"] for r in _recs),
             "evidence_config_same_as_run2": _v2.exists() and read_json(_v2)["evidence_config_hash"] == PROTOCOL["evidence_config_hash"],
             "levels_scores_bands_valid": all(r["final"]["level"] in (1, 2, 3, 4) and 0 <= r["final"]["score"] <= 100
                                              and r["final"].get("band_ok", True) for r in _sc),
             "completed_milestones_have_every_key": all(m["done"] >= m["planned"] for m in SNAP["milestones"] if m["status"] == "complete"),
             "status_file_has_no_school_codes": not any(d in (R3_DIR / "status.json").read_text() for d in ORDERED),
             "holdout_version": FX.HOLDOUT_VERSION, "pytest": P.run_pytest(WORK_DIR)}
    write_json(R3_DIR / "qa_run003.json", R3_QA)
    display(pd.Series({k: (v if not isinstance(v, dict) else json.dumps(v)[:120]) for k, v in R3_QA.items()}).to_frame("Run 3 QA"))
    MONITOR.close()
""")
md("""
Stages 11-14 below build the Run 2 reports (deck, Run 2 workbook, ZIP). In Run 3 mode they are skipped; Run 3's
results are in Stage 10R, the master database and the website's Status tab.
""")

GATE["legacy"] = True

# ------------------------------------------------------------------------------------------------ Stage 11
md("""
## Stage 11 - Confidence-based reassessment and attempt-level diagnostics
M3/M4 ask for a 0-100 self-reported confidence **after** the evaluation; Python compares it with the threshold (75 or 90,
never shown to the model). Below threshold, the model receives its previous answer and is asked for a fresh, independent
review - at most two reassessments. The final attempt is the first that meets the threshold, otherwise the last valid
attempt (status UNRESOLVED_LOW_CONFIDENCE, score kept and reported separately). Technical retries (timeouts, empty output)
are counted separately and never count as reassessments.
""")
code("""
# Without production results (e.g. a time-boxed cycle), analysis and reports use the pilot store and say so.
REPORT_STORE = STORE if any((STORE / "evaluation_results").glob("*.jsonl")) else PILOT_STORE
REPORT_BASIS = "production" if REPORT_STORE == STORE else "pilot (Wave 1, 2 plans; production not run this cycle)"
log(f"analysis and reports built from: {REPORT_BASIS}")
EV_ALL, RC_ALL = A.load_records(REPORT_STORE)
EVDF = A.evals_table(EV_ALL)
ATT = pd.DataFrame([{k: a.get(k) for k in ("attempt_id", "eval_id", "model_id", "kind", "substantive_kind", "attempt_index",
                                             "technical_retry_index", "done_reason", "prompt_eval_count", "eval_count",
                                             "total_duration_s", "wall_s", "error", "run_label")}
                    for a in iter_jsonl_dir(REPORT_STORE / "raw_responses")])
if not ATT.empty:
    ATT.to_csv(PATHS["reassessment_logs"] / "attempts.csv", index=False)
    display(ATT.groupby(["model_id", "kind"]).agg(calls=("attempt_id", "size"), errors=("error", lambda s: s.notna().sum()),
                                                  mean_output_tokens=("eval_count", "mean"), mean_seconds=("total_duration_s", "mean")).round(2))
REAS = A.reassessment_contrast(EVDF, B=200) if not EVDF.empty else pd.DataFrame()
if not REAS.empty:
    REAS.to_csv(PATHS["reassessment_logs"] / "reassessment_summary.csv", index=False)
    display(REAS.round(3))
    hist = []
    for r in EV_ALL:
        if r["method"] in ("M3", "M4"):
            for i, a in enumerate(r.get("attempt_validations") or []):
                hist.append({"eval_id": r["eval_id"], "model_id": r["model_id"], "method": r["method"], "sequence": r["sequence"],
                             "attempt": i, "level": a.get("level"), "score": a.get("score"), "confidence": a.get("confidence"),
                             "verified_quotes": (a.get("evidence") or {}).get("n_verified"), "status": r["status"]})
    pd.DataFrame(hist).to_csv(PATHS["reassessment_logs"] / "reassessment_history.csv", index=False)
""")

# ------------------------------------------------------------------------------------------------ Stage 12
md("""
## Stage 12 - Comparative statistical analysis
*Plain-language guide.* **Exact agreement**: share of matched units given the same level under two conditions.
**Adjacent agreement**: same level or one level apart. **Weighted kappa** (quadratic): agreement beyond chance, penalising
large disagreements more (1 = perfect, 0 = chance). **Krippendorff's alpha** (ordinal): agreement among several models at
once. **Mean level shift**: average change in level from the first to the second condition. **95% CI**: school-clustered
bootstrap (schools resampled with replacement, seed recorded) - repeated evaluations of the same school are not treated as
independent. Primary contrasts are predefined (M1 vs M2, A vs B, M2 vs M3/M4 final, M3 vs M4); breakdowns by model,
element and priority are exploratory. Agreement is consistency, not accuracy.
""")
code("""
LATEST_WAVE = max([w for w in MODEL_WAVES if any(m["wave"] == w for m in MODELS)]) if REPORT_STORE == STORE else 1
LATEST = bundle("latest", PATHS["reports"] / "latest", LATEST_WAVE, html=True)
KF = LATEST["key_facts"]
for name in ("coverage", "quality", "contrasts", "agreement", "reassess", "compute"):
    if LATEST[name] is not None and not LATEST[name].empty:
        LATEST[name].to_csv(PATHS["statistics"] / f"{name}.csv", index=False)
cv = LATEST["coverage"].groupby(["sample", "model_id"])[["planned", "finalised", "scored", "invalid", "unresolved"]].sum()
display(Markdown("**Coverage (all conditions per model)**")); display(cv)
if not LATEST["contrasts"].empty:
    display(Markdown("**Primary contrasts (pooled rows)**"))
    display(LATEST["contrasts"][LATEST["contrasts"]["description"].str.endswith("pooled")][
        ["contrast", "n_pairs", "n_schools", "exact_agreement", "adjacent_agreement", "weighted_kappa", "weighted_kappa_ci95",
         "mean_level_diff_r_minus_l", "mean_level_diff_ci95", "mean_abs_score_diff"]].round(3))
    display(Markdown("**Multi-model agreement (Krippendorff's alpha, ordinal)**")); display(LATEST["agreement"].round(3))
""")

# ------------------------------------------------------------------------------------------------ Stage 13
md("""
## Stage 13 - Results visualisations and interpretation
Figures are regenerated from the cumulative dataset after every milestone; each is saved as PNG + SVG with its data
table (CSV). Titles carry a **PRELIMINARY** label whenever any planned key is missing.
""")
code("""
for f in LATEST.get("figure_registry", []):
    display(Markdown(f"**{f['figure']}** - {f['caption']}")); display(Image(filename=f["png"], width=760))
# copy latest figures to outputs/visualizations for a stable location
for f in LATEST.get("figure_registry", []):
    for ext in ("png", "svg", "csv"):
        src = Path(f[ext if ext != "csv" else "data"]); shutil.copy2(src, PATHS["visualizations"] / src.name)
display(Markdown(f"Interpretation guardrails: {KF['n_scored']:,} scored evaluations from {len(KF['models_with_results'])} models "
                 f"on {KF['n_docs_with_results']} plans. Status: {'PRELIMINARY' if KF['preliminary'] else 'complete'}."))
""")

# ------------------------------------------------------------------------------------------------ Stage 14
md("""
## Stage 14 - Report generation and artifact export
Writes the cumulative workbook and HTML evidence report (Stage 12), the slide deck with speaker notes, final QA checks, a deliverables manifest with hashes, a completion report, and a ZIP package
(code, configuration, documentation and study outputs; no model weights, virtual environment or PDF copies).
""")
code("""
REP = PATHS["reports"] / "latest"
DECK = D.write_pptx(LATEST, KF, LATEST["figures"], REP / "presentation_run002.pptx")
log(f"deck: {DECK['slides']} slides")
# keep the report context so later add-ons (e.g. the 25-plan breadth check) can regenerate the deck exactly
import pickle
try:
    with open(PATHS["out"] / "execution_logs" / "latest_report_ctx.pkl", "wb") as fh:
        pickle.dump({"ctx": LATEST, "kf": KF}, fh)
except Exception as e:
    log(f"report context not saved: {e}")
# ---- final QA
ev_ids = [r["eval_id"] for r in EV_ALL]
sc = EVDF[EVDF["scored"]] if not EVDF.empty else EVDF
wb_cols = {}
for w, d in P.WAVE_DIRS.items():
    snaps = sorted((PATHS["reports"] / d).glob("snapshot_*/cep_results_*.xlsx"))
    if snaps:
        cols = pd.read_excel(snaps[-1], sheet_name="School_Wide", header=1, nrows=1).columns
        wb_cols[w] = sum(str(c).startswith("pct|") for c in cols)
QA = {"rubric_files_unchanged": RUBRIC_HASHES_BEFORE == {"original": sha256_file(ORIGINAL_RUBRIC), "detailed": sha256_file(DETAILED_RUBRIC)},
      "raw_corpus_unchanged": P.corpus_signature(RAW_PDF_DIR) == read_json(PATHS["manifests"] / "corpus_inventory.meta.json")["signature"],
      "samples_nested_unique_hash_verified": bool(NEST["nested"] and NEST["unique_dbn"] and COPIES["hash_verified"].all()),
      "wave1_models_exact": [m["ollama_tag"] for m in MODELS if m["wave"] == 1] == ["qwen2.5:1.5b-instruct-q4_K_M", "smollm2:1.7b-instruct-q4_K_M", "falcon3:1b-instruct-q4_K_M", "granite3.3:2b"],
      "registry_10_models_3_waves": len(MODELS) == 10 and [m["wave"] for m in MODELS] == [1]*4 + [2]*3 + [3]*3,
      "no_duplicate_final_keys": len(ev_ids) == len(set(ev_ids)),
      "levels_and_scores_valid": bool(sc.empty or (sc["final_level"].isin([1, 2, 3, 4]).all() and sc["final_score"].between(0, 100).all())),
      "every_applicable_unit_has_keys": int((UNITS_DF["applicability"] == "APPLICABLE").sum()) * len(METHODS) * len(SEQUENCES) * sum(m["available"] for m in MODELS if m["wave"] <= LATEST_WAVE)
                                        == int(LATEST["coverage"].query(f"sample == {max(SAMPLE_SIZES)}")["planned"].sum()),
      "workbook_condition_columns_by_wave": wb_cols,
      "workbook_columns_32_56_80": all(wb_cols.get(w) == {1: 32, 2: 56, 3: 80}[w] for w in wb_cols),
      "pytest": P.run_pytest(WORK_DIR), "deck_slides": DECK["slides"]}
write_json(PATHS["validation"] / "final_qa.json", QA)
display(pd.Series({k: (v if not isinstance(v, dict) else json.dumps(v)) for k, v in QA.items()}).to_frame("final QA"))
""")
md("""
### Accuracy verification and continuous-improvement cycle (CICP)
Each run is one improvement cycle. Five independent checks recompute published numbers by a different code path
(record counts, a sample of quotations re-verified against freshly extracted PDF text, kappa via scikit-learn, workbook
reconciliation, known-answer fixtures). The cycle then snapshots the answers to RQ1-RQ9 and writes
`outputs/cicp/cicp_report.md`, which lists what changed in each run and whether the answers changed.
""")
code("""
from utils import accuracy as ACC, cicp as CICP
XL = LATEST.get("workbook")
ACCURACY = ACC.run_all(REPORT_STORE, KF, MANIFEST, Path(XL) if XL else None, PATHS["validation"], version=EXPERIMENT_VERSION)
write_json(PATHS["validation"] / "accuracy_checks.json", ACCURACY)
display(pd.DataFrame([{"check": c["check"], "pass": c["pass"], **{k: json.dumps(v, default=str)[:120] for k, v in c.items()
                       if k not in ("check", "pass", "disagreements")}} for c in ACCURACY["checks"]]))
CICP_DIR = WORK_DIR / "outputs" / "cicp"
RUN_ID = f"{EXPERIMENT_VERSION}_{RUN_STAMP}"
base_info = {"experiment_version": EXPERIMENT_VERSION, "methodology_hash": PROTOCOL["methodology_hash"],
             "accuracy": ACCURACY["summary"]}
def _uns(ctx):
    d = ctx.get("evals")
    if d is None or d.empty:
        return {}
    return {"n_invalid": int((d["status"] == "INVALID_RESPONSE").sum()), "n_abstained": int(d["abstained"].sum()),
            "n_technical": int((d["status"] == "TECHNICAL_ERROR").sum()),
            "n_below_threshold": int((d["status"] == "UNRESOLVED_LOW_CONFIDENCE").sum())}
if RUN_PILOT and any((PILOT_STORE / "evaluation_results").glob("*.jsonl")):
    PCTX = P.report_bundle(basis="pilot (Wave 1, 2 plans)", store=PILOT_STORE, out_dir=PATHS["pilot"] / "report", label="pilot", wave=LATEST_WAVE, models=MODELS,
                           cfg=CFG, protocol=PROTOCOL, units_df=UNITS_DF, manifest=MANIFEST, orig=ORIG, det=DET, packets=PACKETS,
                           exec_runs=[], docs_quality=DOC_QUALITY, html=False, workbook=True, B=200, log=log,
                           fixtures=fixture_results())
    PKF = PCTX["key_facts"]
    PACC = ACC.run_all(PILOT_STORE, PKF, MANIFEST, Path(PCTX["workbook"]) if PCTX.get("workbook") else None, PATHS["validation"],
                       version=EXPERIMENT_VERSION)
    write_json(PATHS["pilot"] / "report" / "accuracy_checks.json", PACC)
    CICP.snapshot(CICP_DIR, f"{EXPERIMENT_VERSION}_pilot", PKF, {**base_info, **_uns(PCTX), "accuracy": PACC["summary"],
                  "band_consistency": round(float(PKF.get("band_consistency") or float("nan")), 3),
                  "scope": "pilot: 2 plans x Wave 1",
                  "n_evals": PKF["n_evals"], "n_scored": PKF["n_scored"], "n_docs": PKF["n_docs_with_results"],
                  "n_models": len(PKF["models_with_results"])})
if KF["n_evals"] and REPORT_STORE == STORE:
    CICP.snapshot(CICP_DIR, RUN_ID, KF, {**base_info, **_uns(LATEST), "band_consistency": round(float(KF.get("band_consistency") or float("nan")), 3),
                  "scope": "production " + ", ".join(f"wave {w}: {s['status']}" for w, s in WAVE_STATUS.items()),
                  "n_evals": KF["n_evals"], "n_scored": KF["n_scored"], "n_docs": KF["n_docs_with_results"],
                  "n_models": len(KF["models_with_results"])})
CICP.write_report(CICP_DIR, WORK_DIR / "config" / "cicp_changes.json", CICP_DIR / "cicp_report.md")
display(Markdown(open(CICP_DIR / "cicp_report.md").read()))
""")
code("""
MONITOR.close()
resources = read_jsonl(PATHS["execution_logs"] / f"resources_{RUN_STAMP}.jsonl")
res_df = pd.DataFrame(resources)
runs = pd.DataFrame(exec_runs())
cov = LATEST["coverage"]
cov_md = cov.groupby(["sample", "model_wave", "model_id"]).agg(planned=("planned", "sum"), finalised=("finalised", "sum"),
            scored=("scored", "sum"), invalid=("invalid", "sum"), unresolved=("unresolved", "sum")).reset_index()
cov_md["pct"] = (100 * cov_md["finalised"] / cov_md["planned"]).round(1)
cov.to_csv(REP / "coverage_by_condition.csv", index=False)
def _md(df):
    return "| " + " | ".join(map(str, df.columns)) + " |\\n|" + "---|" * len(df.columns) + "\\n" + "\\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.values)
runs_md = _md(runs[[c for c in ("run_stamp", "wave", "sample", "planned", "reused", "ran", "remaining", "elapsed_s", "max_inflight_observed", "stopped_by_deadline") if c in runs]]) if not runs.empty else "(no production runs yet)"
blockers = BLOCKERS + [f"Wave {w}: {s['status']}" + (" (time budget reached)" if s.get("stopped_by_time_budget") else "") for w, s in WAVE_STATUS.items() if s["status"] != "COMPLETE"]
not_started = [w for w in MODEL_WAVES if w not in WAVE_STATUS]
blockers += [f"Wave {w}: not started in this session" for w in not_started]
info = {"generated_at": now_iso(), "status": "PRELIMINARY - incomplete" if KF["preliminary"] else "COMPLETE",
        "notebook": str(WORK_DIR / "run_experiment.ipynb"),
        "command": "cd <WORK_DIR> && .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 run_experiment.ipynb",
        "experiment_version": EXPERIMENT_VERSION, "methodology_hash": PROTOCOL["methodology_hash"],
        "session_hours": (time.time() - SESSION_T0) / 3600, "concurrency": f"{MAX_MODEL_WORKERS} model workers x {SLOTS_PER_MODEL} slots; "
        f"observed max {LATEST['overlap'].get('max_concurrent_calls')} calls / {LATEST['overlap'].get('max_concurrent_models')} models in flight",
        "coverage_md": _md(cov_md), "runs_md": runs_md, "blockers": blockers or ["none"],
        "unscored": [r["summary"] for r in KF.get("unscored_by_model", [])],
        "resume": "Re-run the same notebook (Run All or the nbconvert command). Completed keys are read from "
                  "outputs/evaluation_results/*.jsonl and skipped; only missing keys run. Remove CEP_* time-budget variables "
                  "to run to completion. Do not change prompts, rubrics or settings without a new EXPERIMENT_VERSION.",
        "resources_md": (f"Peak memory used {res_df['mem_percent'].max():.0f}% of {res_df['mem_total_gb'].iloc[0]:.0f} GB; min available "
                         f"{res_df['mem_available_gb'].min():.1f} GB; swap max {res_df['swap_used_gb'].max():.1f} GB; "
                         f"samples {len(res_df)} (every 30 s)") if not res_df.empty else "n/a"}
P.write_completion_report(REP / "completion_report.md", info)
write_json(REP / "completion_report.json", {**info, "coverage": cov_md.to_dict("records"), "wave_status": WAVE_STATUS, "key_facts": KF})
MAN = D.deliverables_manifest(WORK_DIR, {"outputs/reports/latest": "latest cumulative (preliminary)" if KF["preliminary"] else "latest cumulative",
                                          "outputs/pilot": "pilot (not in production dataset)", "outputs/validation": "validation"})
MAN.to_csv(PATHS["manifests"] / "deliverables_manifest.csv", index=False)
ZIP = D.make_zip(WORK_DIR, WORK_DIR / "outputs" / "package" / f"cep_run002_{RUN_STAMP}.zip")
write_json(PATHS["manifests"] / "package_manifest.json", ZIP)
log(f"package: {ZIP['zip']} ({ZIP['files']} files, {ZIP['zip_bytes']/1e6:.1f} MB)")
display(Markdown(open(REP / "completion_report.md").read()))
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "cep-run002", "display_name": "Python 3.12 (CEP Run 002)", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "<WORK_DIR>/run_experiment.ipynb")
print("cells:", len(C))
