#!/bin/bash
# Depois da extensão T 48/64 da grade `mapeamento` (Na 2), sem intervenção:
#   1. espera a grade terminar e confere que ela FECHOU (artefato gravado);
#   2. compara os pontos novos com os T 16/32 (`spec06_comparar_extensao.py`) e
#      seleciona até 3 pontos novos melhores que o p918 (SR médio; empate → CT);
#   3. treina os selecionados a 50 M, em paralelo (runs/spec06-50M-mapeamento/p<id>-…);
#   4. assim que UM termina: avalia o `final` no teste e roda a campanha completa
#      dele (atestados RF-05, limpo + σ 10 e 25, sem/com KF, vizinho divulgado),
#      sem esperar os outros. O MADDPG de Na 2 já foi refeito em 2026-11-30.
#
#     nohup bash scripts/spec06_pos_extensao.sh > /home/rnagao/mestrado/fusao/reports/spec06-pos-extensao.log 2>&1 &
#     tail -f /home/rnagao/mestrado/fusao/reports/spec06-pos-extensao.log
#
# Se o WSL cair: os treinos retomam com `spec06_treino_celula.sh … --retomar
# …/checkpoints/ultimo` e a campanha de um modelo com
# `IDS=<id> COM_MADDPG=0 bash scripts/spec06_campanha_mapeamento.sh` (pula o que existe).
set -u
cd "$(dirname "$0")/.."
export RAIZ_DADOS=${RAIZ_DADOS:-/home/rnagao/mestrado/fusao}
export UAVWNN_REFERENCE_ROOT=${UAVWNN_REFERENCE_ROOT:-$RAIZ_DADOS/vendor/gradys-data-collection}
R="$RAIZ_DADOS/reports"
LOG_GRADE="$R/spec06-busca-mapeamento-a2s12-24-36.log"
SEL="$R/spec06-extensao-T48-64-selecao.json"
export RUNS=spec06-50M-mapeamento
export GRADE="$R/spec06-busca-mapeamento-a2s12-24-36.json"
ts() { date '+%F %T'; }

# -- 1. esperar a grade -------------------------------------------------------
echo "[$(ts)] esperando a grade mapeamento terminar"
while pgrep -f "spec06_busca.py --modo grade --niveis mapeamento" >/dev/null; do sleep 300; done
ini=$(grep -n "RETOMANDO" "$LOG_GRADE" | tail -1 | cut -d: -f1)
if ! tail -n +"${ini:-1}" "$LOG_GRADE" | grep -q "artefato:"; then
  echo "[$(ts)] a grade parou SEM fechar (sem 'artefato:' depois do último RETOMANDO) — nada lançado"
  exit 1
fi
echo "[$(ts)] grade fechada"

# -- 2. comparar e selecionar -------------------------------------------------
uv run python scripts/spec06_comparar_extensao.py || { echo "[$(ts)] comparação falhou"; exit 1; }
mapfile -t SELS < <(python3 -c "
import json
for p in json.load(open('$SEL'))['selecionados']:
    print(p['id'], p['resolucao'], p['sigma'], p['tupla'], p['passos_m'], p['phi'], p['seed_mapeamento'])")
if [ ${#SELS[@]} -eq 0 ]; then
  echo "[$(ts)] nenhum ponto novo supera o p918 — nenhum treino de 50 M. Relatório: $R/spec06-extensao-T48-64.md"
  exit 0
fi

# -- 3. treinos de 50 M -------------------------------------------------------
PENDENTES=()
for l in "${SELS[@]}"; do
  read -r id T sg n m phi sm <<< "$l"
  echo "[$(ts)] treino 50 M de p$id: T $T σ $sg n $n m $m φ $phi mapeamento $sm"
  ROTULO="p$id-T$T-a2s12-24-36" bash scripts/spec06_treino_celula.sh 2 "$T" \
    --passo 8e-4 --sigma "$sg" --tupla "$n" --m "$m" --phi "$phi" \
    --seed-mapeamento "$sm" --c-max none && PENDENTES+=("$id")
done

# -- 4. campanha de cada um assim que terminar --------------------------------
while [ ${#PENDENTES[@]} -gt 0 ]; do
  sleep 600
  resta=()
  for id in "${PENDENTES[@]}"; do
    d=$(ls -d "$RAIZ_DADOS/runs/$RUNS"/p"$id"-T*-a2s12-24-36 2>/dev/null | head -1)
    if pgrep -f -- "--saida $d( |\$)" >/dev/null; then resta+=("$id"); continue; fi
    if [ ! -d "$d/checkpoints/deploy" ]; then
      echo "[$(ts)] treino de p$id parou SEM checkpoints/deploy — ver $R/$RUNS-$(basename "$d").log; campanha não lançada"
      continue
    fi
    echo "[$(ts)] treino de p$id terminou — avaliação do final no teste e campanha"
    uv run python scripts/spec06_avaliar_final.py "$d" \
      --saida "$R/spec06-50M-mapeamento-final-test/$(basename "$d").json" 2>&1 | tail -1
    IDS="$id" COM_MADDPG=0 PARALELO=6 nohup bash scripts/spec06_campanha_mapeamento.sh \
      > "$R/campanha/logs/_mapeamento-p$id.log" 2>&1 &
    echo "[$(ts)] campanha de p$id lançada (log $R/campanha/logs/_mapeamento-p$id.log)"
  done
  PENDENTES=("${resta[@]}")
done
wait
echo "[$(ts)] FIM — treinos e campanhas dos selecionados concluídos"
