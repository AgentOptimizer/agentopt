#!/bin/bash
# Submit with --account, --chdir and --output paths for the isolated deployment.
#SBATCH --job-name=issue123-qwen-cpu
#SBATCH --array=0-3%4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail
: "${MACSQL_RUN_ROOT:?Set the isolated run root}"
: "${MACSQL_SOURCE:?Set the source snapshot directory}"
root="$MACSQL_RUN_ROOT"
python="$root/env/bin/python"
if [[ -f "$root/bundle/question_ids.txt" ]]; then
    mapfile -t questions < "$root/bundle/question_ids.txt"
else
    questions=(4 55 126 171)
fi
question="${questions[$SLURM_ARRAY_TASK_ID]}"
question="${question%$'\r'}"
tag="q${question}-job${SLURM_JOB_ID}-r${SLURM_RESTART_COUNT:-0}"
export PATH="$root/ollama/bin:$PATH"
export OLLAMA_MODELS="$root/models"
export OLLAMA_NO_CLOUD=1
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_KEEP_ALIVE=5m
export LANGSMITH_TRACING=false
export LANGCHAIN_TRACING_V2=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export HIP_VISIBLE_DEVICES=""
export ROCR_VISIBLE_DEVICES=""
export OLLAMA_VULKAN=0
mkdir -p "$root/runs" "$root/logs"
export PYTHONPATH="$MACSQL_SOURCE/src:$MACSQL_SOURCE"
cd "$MACSQL_SOURCE"
staging_report="$root/logs/database-$tag.json"
server_pid=""
cleanup() {
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    if [[ -f "$staging_report" ]]; then
        "$python" -m examples.selection.macsql.hpc.local_database cleanup --report "$staging_report" || true
    fi
}
trap cleanup EXIT
local_data="$("$python" -m examples.selection.macsql.hpc.local_database stage \
    --data-dir "$root/data" --question-id "$question" --report "$staging_report")"
port="$($python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
export OLLAMA_HOST="127.0.0.1:$port"
ollama serve >"$root/logs/ollama-$tag.log" 2>&1 &
server_pid=$!
export MACSQL_PILOT_TAG="$tag"
export MACSQL_PILOT_PORT="$port"
"$python" - <<'PY'
import json, os, pathlib, platform, time, urllib.request
root=pathlib.Path(os.environ['MACSQL_RUN_ROOT'])
tag=os.environ['MACSQL_PILOT_TAG']
metadata={'job_id':os.environ['SLURM_JOB_ID'], 'array_task':os.environ['SLURM_ARRAY_TASK_ID'],
          'host':platform.node(), 'cpus':os.environ['SLURM_CPUS_PER_TASK'],
          'memory_mb':os.environ.get('SLURM_MEM_PER_NODE'), 'cpu_affinity':sorted(os.sched_getaffinity(0)),
          'python':platform.python_version(), 'port':int(os.environ['MACSQL_PILOT_PORT']),
          'started_unix':time.time()}
(root/'logs'/f'allocation-{tag}.json').write_text(json.dumps(metadata,indent=2))
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
for _ in range(60):
    try:
        with opener.open(f'http://127.0.0.1:{metadata["port"]}/api/version',timeout=2) as r:
            print('Ollama health:',r.read().decode(),flush=True)
        break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit('Local Ollama server did not become ready')
PY
kill -0 "$server_pid"
cd "$MACSQL_SOURCE"
set +e
"$python" -m examples.selection.macsql.run_local \
    --data-dir "$local_data" --staging-report "$staging_report" --metadata "$root/bundle/column-metadata.json" \
    --output-dir "$root/runs/$tag" --question-id "$question" \
    --model qwen3:4b-instruct --context-window 16384 --input-budget 14000 \
    --port "$port" --num-threads 8 --cpu-only --request-timeout 600
run_status=$?
set -e
ollama ps >"$root/logs/model-placement-$tag.txt" 2>&1 || true
if [[ -f "$root/bundle/collect_results.py" ]]; then
    "$python" "$root/bundle/collect_results.py" >"$root/logs/summary-$tag.json" 2>&1 || true
fi
exit "$run_status"
