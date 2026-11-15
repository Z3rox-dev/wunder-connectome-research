#!/bin/bash
set -euo pipefail
lit_env=/workspace/cx_lit_dae_nov09_env
export LD_LIBRARY_PATH="$lit_env/lib"
export PYTHONNOUSERSITE=1
"$lit_env/bin/python" -m pip install --no-index --no-deps "$lit_env/provenance/supervisor-4.3.0-py2.py3-none-any.whl"
mkdir -p "$lit_env/supervisor/conf.d" "$lit_env/supervisor/logs"
cp "$lit_env/provenance/supervisord.conf" "$lit_env/supervisor/supervisord.conf"
"$lit_env/bin/python" -m supervisor.supervisord -c "$lit_env/supervisor/supervisord.conf"
"$lit_env/bin/python" -m supervisor.supervisorctl -c "$lit_env/supervisor/supervisord.conf" status
