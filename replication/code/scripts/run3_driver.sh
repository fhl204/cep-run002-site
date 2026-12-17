#!/bin/zsh
# Run 3 driver: executes run_experiment.ipynb once per milestone (CEP_RUN3_MAX_MILESTONES=1) until every milestone is
# complete. Each execution resumes from the stored evaluation keys, finishes one milestone, publishes the master
# database, workbook, figures and status, and saves the notebook with its outputs. Safe to stop (Ctrl-C) and restart.
# A failed execution is retried after 5 minutes (it resumes from the stored keys); 3 failures in a row stop the driver.
# The executed notebook (all results, database refreshed) is kept as outputs/run003/notebooks/run_experiment_latest.ipynb
# and one copy per execution; run_experiment.ipynb itself is rebuilt without outputs at the start of each execution.
# Usage:  nohup scripts/run3_driver.sh >> outputs/run003/logs/driver.log 2>&1 &
#         Scope defaults (priorities 1-3, 25 plans, breadth 100 plans M2A) are set in scripts/build_notebook.py and
#         config/run3_scope.json; CEP_RUN3_PRIORITIES / CEP_RUN3_SCHEDULE / CEP_RUN3_BREADTH (JSON) override them.
set -u
cd "<WORK_DIR>" || exit 1
mkdir -p outputs/run003/notebooks outputs/run003/logs
export CEP_EXPERIMENT_VERSION=run003 CEP_RUN3_MAX_MILESTONES=1
fails=0
for i in $(seq 1 40); do
  stamp=$(date +%Y%m%d-%H%M%S)
  echo "$(date '+%F %T') execution $i starting (log outputs/run003/logs/exec_$stamp.log)"
  # regenerate the notebook from its builder, so builder changes made during a long run apply from the next milestone
  # (each execution saves the notebook in place, with the cells it started with)
  .venv/bin/python scripts/build_notebook.py > /dev/null || { echo "$(date '+%F %T') notebook build FAILED"; exit 1; }
  caffeinate -i .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
      --ExecutePreprocessor.kernel_name=cep-run002 run_experiment.ipynb > "outputs/run003/logs/exec_$stamp.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    fails=$((fails + 1))
    echo "$(date '+%F %T') execution $i FAILED (exit $rc, consecutive failures $fails); see outputs/run003/logs/exec_$stamp.log"
    # finished evaluations are stored by key, so a retry resumes where the failed execution stopped
    [ $fails -ge 3 ] && { echo "Stopping after 3 consecutive failures."; exit $rc; }
    sleep 300; continue
  fi
  fails=0
  cp run_experiment.ipynb "outputs/run003/notebooks/run_experiment_$stamp.ipynb"
  cp run_experiment.ipynb outputs/run003/notebooks/run_experiment_latest.ipynb   # the newest notebook with all its results
  remaining=$(.venv/bin/python -c "import json; print(json.load(open('outputs/run003/status.json'))['overall']['remaining'])")
  echo "$(date '+%F %T') execution $i done; evaluations remaining: $remaining"
  [ "$remaining" = "0" ] && { echo "Run 3 complete."; exit 0; }
done
