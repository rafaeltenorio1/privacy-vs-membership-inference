#!/usr/bin/env bash
# Calibra o learning rate do DP-SGD separadamente em cada ε finito do config (grade `per_eps_grids`).
# Critério: acurácia nos não membros do modelo 0 (os ataques não são usados). Os valores escolhidos
# são copiados à mão para `dp_per_eps` no config.
#
#   nice -n 19 bash scripts/tune_per_eps.sh purchase100 2   # dataset, combinações em paralelo
#
# Resultado: results/tables/tuning_<dataset>_eps<ε>_per_eps_grids.csv, um por ε.
set -euo pipefail
DATASET=$1
JOBS=${2:-1}
CONFIG=configs/full.yaml
for EPS in $(uv run python -c "import yaml; print(*[e for e in yaml.safe_load(open('$CONFIG'))['epsilons'] if str(e) != 'inf'])"); do
    echo "=== $DATASET, ε = $EPS"
    uv run scripts/tune_dp.py --config "$CONFIG" --dataset "$DATASET" --eps "$EPS" --grid per_eps_grids --jobs "$JOBS"
done
