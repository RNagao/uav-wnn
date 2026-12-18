#!/bin/bash
# Treino de 50 M + campanha para pontos da grade `mapeamento` (Na 2), por id:
#   - lê T, σ, n, m, φ e a semente do mapeamento do artefato da grade;
#   - adota um treino do mesmo ponto já em curso; pula o treino se ele já terminou;
#     senão lança (runs/spec06-50M-mapeamento/p<id>-T<T>-a2s12-24-36);
#   - assim que CADA treino termina: avalia o `final` no teste e roda a campanha
#     completa daquele modelo (atestados RF-05, limpo + σ 10 e 25, sem/com KF,
#     vizinho divulgado), sem esperar os outros.
#
#     nohup bash scripts/spec06_longo_e_campanha.sh 1801 1625 1983 > /home/rnagao/mestrado/fusao/reports/spec06-longo-e-campanha.log 2>&1 &
#
# Se o WSL cair: rode de novo com os mesmos ids e --retomar no fim — treinos com
# checkpoint retomam de `checkpoints/ultimo`; os terminados vão direto à campanha.
set -u
cd "$(dirname "$0")/.."
export RAIZ_DADOS=${RAIZ_DADOS:-/home/rnagao/mestrado/fusao}
export UAVWNN_REFERENCE_ROOT=${UAVWNN_REFERENCE_ROOT:-$RAIZ_DADOS/vendor/gradys-data-collection}
export RUNS=spec06-50M-mapeamento
export GRADE="$RAIZ_DADOS/reports/spec06-busca-mapeamento-a2s12-24-36.json"
R="$RAIZ_DADOS/reports"
RETOMAR=0
IDS=()
for a in "$@"; do [ "$a" = "--retomar" ] && RETOMAR=1 || IDS+=("$a"); done
[ ${#IDS[@]} -gt 0 ] || { echo "uso: $0 ID [ID ...] [--retomar]"; exit 1; }
ts() { date '+%F %T'; }

params() {   # id -> "T σ n m φ mapeamento"
  python3 - "$1" "$GRADE" <<'PY'
import json, sys
i, g = int(sys.argv[1]), sys.argv[2]
p = next(p for p in json.load(open(g))["pontos"] if p["id"] == i)
print(p["resolucao"], p["sigma"], p["tupla"], p["passos_m"], p["critico"], p["seed_mapeamento"])
PY
}

PENDENTES=()
for id in "${IDS[@]}"; do
  read -r T sg n m phi sm <<< "$(params "$id")"
  rot="p$id-T$T-a2s12-24-36"
  d="$RAIZ_DADOS/runs/$RUNS/$rot"
  echo "[$(ts)] p$id: T $T σ $sg n $n m $m φ $phi mapeamento $sm"
  if pgrep -f -- "--saida $d( |\$)" >/dev/null; then
    echo "[$(ts)]   treino já em curso — adotado"
  elif [ -d "$d/checkpoints/deploy" ]; then
    echo "[$(ts)]   treino já terminado — vai direto à campanha"
  else
    EXTRA=()
    if [ "$RETOMAR" = 1 ] && [ -f "$d/checkpoints/ultimo/procedencia.json" ]; then
      EXTRA=(--retomar "$d/checkpoints/ultimo")
    fi
    ROTULO="$rot" bash scripts/spec06_treino_celula.sh 2 "$T" \
      --passo 8e-4 --sigma "$sg" --tupla "$n" --m "$m" --phi "$phi" \
      --seed-mapeamento "$sm" --c-max none "${EXTRA[@]}" || { echo "[$(ts)]   p$id NÃO lançado"; continue; }
  fi
  PENDENTES+=("$id:$d")
done

while [ ${#PENDENTES[@]} -gt 0 ]; do
  resta=()
  for item in "${PENDENTES[@]}"; do
    id=${item%%:*}; d=${item#*:}
    if pgrep -f -- "--saida $d( |\$)" >/dev/null; then resta+=("$item"); continue; fi
    if [ ! -d "$d/checkpoints/deploy" ]; then
      echo "[$(ts)] treino de p$id parou SEM checkpoints/deploy — ver $R/$RUNS-$(basename "$d").log; campanha não lançada"
      continue
    fi
    echo "[$(ts)] treino de p$id terminou — avaliação do final no teste e campanha"
    ft="$R/spec06-50M-mapeamento-final-test/$(basename "$d").json"
    [ -f "$ft" ] || uv run python scripts/spec06_avaliar_final.py "$d" --saida "$ft" 2>&1 | tail -1
    IDS="$id" COM_MADDPG=0 PARALELO=6 nohup bash scripts/spec06_campanha_mapeamento.sh \
      > "$R/campanha/logs/_mapeamento-p$id.log" 2>&1 &
    echo "[$(ts)] campanha de p$id lançada (log $R/campanha/logs/_mapeamento-p$id.log)"
  done
  PENDENTES=("${resta[@]}")
  [ ${#PENDENTES[@]} -gt 0 ] && sleep 600
done
wait
echo "[$(ts)] FIM — ${IDS[*]}: treinos e campanhas concluídos"
