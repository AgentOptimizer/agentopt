#!/bin/bash
# Environment preparation only; never starts a model or submits a job.
set -euo pipefail
root="$1"
source_dir="$2"
export PIP_CACHE_DIR="$root/cache/pip"
export LANGSMITH_TRACING=false
export LANGCHAIN_TRACING_V2=false
trap 'echo "SETUP_FAILED line=$LINENO" >"$root/setup-status.txt"' ERR
echo INSTALLING_ENVIRONMENT >"$root/setup-status.txt"
python3 -m venv "$root/env"
"$root/env/bin/python" -m pip install --only-binary=:all: \
    -c "$root/bundle/constraints.txt" -e "$source_dir[macsql,plot,dev]" >"$root/logs/pip-install.log" 2>&1
"$root/env/bin/python" -m pip freeze >"$root/environment.txt"
echo DOWNLOADING_OLLAMA >"$root/setup-status.txt"
python3 - "$root" <<'PY'
import hashlib,json,pathlib,subprocess,sys,urllib.request
root=pathlib.Path(sys.argv[1])
deployment=json.loads((root/'bundle/deployment.json').read_text())
version=deployment['ollama_version']
release=json.load(urllib.request.urlopen(f'https://api.github.com/repos/ollama/ollama/releases/tags/v{version}',timeout=60))
asset=next(a for a in release['assets'] if a['name']=='ollama-linux-amd64.tar.zst')
target=root/'downloads'/asset['name']
with urllib.request.urlopen(asset['browser_download_url'],timeout=180) as response, target.open('xb') as output:
    while chunk:=response.read(1024*1024):
        output.write(chunk)
with target.open('rb') as handle:
    digest=hashlib.file_digest(handle,'sha256').hexdigest()
if asset.get('digest','').startswith('sha256:') and asset['digest']!='sha256:'+digest:
    raise ValueError('Ollama release checksum mismatch')
(root/'ollama-release.json').write_text(json.dumps({'version':version,'url':asset['browser_download_url'],
    'download_sha256':digest,'github_digest':asset.get('digest')},indent=2))
(root/'ollama').mkdir()
subprocess.run(['tar','--zstd','-xf',str(target),'-C',str(root/'ollama')],check=True)
PY
echo DOWNLOADING_PINNED_MODEL_AND_DATA >"$root/setup-status.txt"
cd "$source_dir"
"$root/env/bin/python" -m examples.selection.macsql.hpc.prepare_assets --root "$root"
echo RUNNING_OFFLINE_TESTS >"$root/setup-status.txt"
"$root/env/bin/python" -m pytest tests/test_macsql_local.py tests/test_macsql_reference_baseline.py \
    tests/test_bird_preflight.py -q \
    --basetemp "$root/test-temp" >"$root/logs/tests.log" 2>&1
"$root/env/bin/python" -c 'import agentopt; from agentopt import ModelSelector; from agentopt.visualization import LiveParetoPlot; print(agentopt.__file__)'
echo READY >"$root/setup-status.txt"
