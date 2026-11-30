#!/usr/bin/env bash
# Lista e encerra qualquer processo deste experimento que ainda esteja rodando
# (treino, calibração, inclusive o loop de tune_per_eps.sh, ou extração de features). O progresso salvo em disco não se perde:
# rodar o mesmo comando de novo retoma de onde parou.
#
#   bash scripts/stop_all.sh          # encerra
#   bash scripts/stop_all.sh --list   # só lista
PATTERN='python.*(scripts/(run_all|run_defenses|tune_dp)\.py|load_cifar10_scatter)|bash.*scripts/tune_per_eps\.sh'
# Processos auxiliares do Python (tune_dp.py --jobs) só deste projeto: o caminho do .venv identifica o projeto.
VENV_PY="$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/python"
PATTERN="$PATTERN|${VENV_PY//./\\.} -c from multiprocessing"

# PIDs que casam com o padrão, exceto este script e o shell que o chamou.
PIDS=$(pgrep -f "$PATTERN" | grep -vx -e "$$" -e "$PPID" | paste -sd, -)

if [[ -z "$PIDS" ]]; then
    echo "Nenhum processo do experimento rodando."
    exit 0
fi

echo "Processos do experimento:"
ps -o pid,etime,rss,args -p "$PIDS" | cut -c1-120

if [[ "${1:-}" != "--list" ]]; then
    kill -TERM ${PIDS//,/ } 2>/dev/null
    sleep 3
    kill -KILL ${PIDS//,/ } 2>/dev/null
    echo "Encerrados."
fi
