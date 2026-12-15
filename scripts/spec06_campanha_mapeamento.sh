#!/bin/bash
# Campanha completa dos 5 modelos de 50 M da grade `mapeamento` (Na = 2) e refeita
# do MADDPG em Na = 2 — já com o VIZINHO DIVULGADO (commit f263c77, reaplicado em
# 2026-11-30): sob ruído, a observação do vizinho traz a posição que o outro drone
# divulga (medida crua no sem-kf, estimativa do KF no com-kf), não a verdadeira.
#
#   1. arquiva o que o MADDPG de Na 2 tinha sob ruído com o vizinho EXATO (CSVs,
#      logs, manifestos e atestados de σ 10 e 25) em `_vizinho-exato-ate-2026-11-30/`;
#      nada é apagado. O `limpo` não muda (σ = 0 é bit-idêntico) e fica;
#   2. atestados RF-05 dos 5 modelos e do MADDPG nas 3 células (a2s12/24/36) — o
#      atestado vale sob a mobilidade da política, que muda com o que o vizinho vê;
#      reprovado na grade padrão é refeito numa grade fina;
#   3. campanha: limpo + σ 10 e 25 (sem-kf, com-kf), 100 runs por corrida.
#
# Modelos: o `checkpoints/deploy` de cada corrida (o artefato podado e verificado
# que o treinador grava a partir do `final`), como nas campanhas dos modelos novos.
#
#     nohup bash scripts/spec06_campanha_mapeamento.sh > /home/rnagao/mestrado/fusao/reports/campanha/logs/_mapeamento.log 2>&1 &
#     tail -f /home/rnagao/mestrado/fusao/reports/campanha/logs/_mapeamento.log
set -u
cd "$(dirname "$0")/.."
RAIZ=$(pwd)
export RAIZ_DADOS=${RAIZ_DADOS:-/home/rnagao/mestrado/fusao}
export UAVWNN_REFERENCE_ROOT=${UAVWNN_REFERENCE_ROOT:-$RAIZ_DADOS/vendor/gradys-data-collection}
SIGMAS=${SIGMAS:-10 25}
PARALELO=${PARALELO:-12}
C="$RAIZ_DADOS/reports/campanha"
G="$RAIZ_DADOS/results/etapa2"
ARQ="$C/_vizinho-exato-ate-2026-11-30"
ARQG="$G/_vizinho-exato-ate-2026-11-30"
RUNS="$RAIZ_DADOS/runs/spec06-50M-mapeamento"
# IDS e COM_MADDPG por ambiente: para um modelo novo depois do primeiro lote,
#   IDS="1693" COM_MADDPG=0 bash scripts/spec06_campanha_mapeamento.sh
# roda só ele — o MADDPG de Na 2 já foi refeito com o vizinho divulgado.
read -r -a IDS <<< "${IDS:-906 371 611 918 544}"
COM_MADDPG=${COM_MADDPG:-1}
ts() { date '+%F %T'; }

ckpt() { ls -d "$RUNS"/p"$1"-T*-a2s12-24-36/checkpoints/deploy; }

# -- 1. arquivar o MADDPG de Na 2 sob ruído com vizinho exato ----------------
if [ "$COM_MADDPG" != 1 ]; then
  echo "[$(ts)] COM_MADDPG=0 — MADDPG e arquivamento pulados"
elif [ ! -d "$ARQ" ]; then
  mkdir -p "$ARQ/logs" "$ARQG"
  n=0
  for f in "$C"/maddpg-a2s*-sigma10-*.csv "$C"/maddpg-a2s*-sigma25-*.csv \
           "$C"/logs/maddpg-a2s*-sigma10-* "$C"/logs/maddpg-a2s*-sigma25-*; do
    [ -e "$f" ] || continue
    case "$f" in "$C"/logs/*) mv "$f" "$ARQ/logs/" ;; *) mv "$f" "$ARQ/" ;; esac
    n=$((n+1))
  done
  for f in "$G"/gate_rf05-maddpg-a2s*.json "$C"/logs/gate-maddpg-a2s*.log; do
    [ -e "$f" ] || continue
    case "$f" in *.json) mv "$f" "$ARQG/" ;; *) mv "$f" "$ARQ/logs/" ;; esac
    n=$((n+1))
  done
  echo "[$(ts)] arquivados $n arquivos do MADDPG Na 2 (vizinho exato) em $ARQ e $ARQG"
else
  echo "[$(ts)] $ARQ já existe — não arquivo de novo"
fi

# -- 2. atestados RF-05 -------------------------------------------------------
gate() {   # $1=rótulo $2=Ns $3=checkpoint|-
  local R=$1 NS=$2 CKPT=$3
  local OUT="$G/gate_rf05-$R-a2s${NS}.json" LOG="$C/logs/gate-$R-a2s${NS}.log"
  [ -f "$OUT" ] && { echo "já existe: $OUT"; return 0; }
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  cd "$RAIZ"
  for GRADE in 0,0.25,1,4,8,16,32,64 0,0.25,0.5,1,2,3,4,5,6,8,12,16,32,64; do
    if [ "$CKPT" = "-" ]; then
      uv run --group baseline python scripts/spec08_gate_rf05.py --maddpg --na 2 --ns "$NS" \
        --episodios 100 --q-w-grade "$GRADE" --saida "$OUT" > "$LOG" 2>&1
    else
      uv run python scripts/spec08_gate_rf05.py --checkpoint "$CKPT" --aproximador ntupla_dissertacao \
        --na 2 --ns "$NS" --episodios 100 --q-w-grade "$GRADE" --saida "$OUT" > "$LOG" 2>&1
    fi
    if grep -qE "=== APROVADO ===" "$LOG"; then
      echo "OK  $R a2s${NS} · $(grep -oE 'melhor q_w=[0-9.]+' "$LOG" | tail -1) · grade $GRADE"; return 0
    fi
    echo "reprovado na grade $GRADE: $R a2s${NS} — tentando grade fina"
    rm -f "$OUT"
  done
  echo "REPROVADO  $R a2s${NS} — ver $LOG"
}
export -f gate; export RAIZ G C
mkdir -p "$C/logs"
echo "[$(ts)] atestados RF-05 (vizinho divulgado) · 5 modelos + MADDPG · a2s12/24/36"
{
  for NS in 12 24 36; do
    [ "$COM_MADDPG" = 1 ] && echo "maddpg $NS -"
    for id in "${IDS[@]}"; do echo "wnn-map-p$id $NS $(ckpt "$id")"; done
  done
} | xargs -d '\n' -P "$PARALELO" -I{} bash -c 'gate $1 $2 $3' _ {}

# -- 3. campanha --------------------------------------------------------------
MODELOS=""
for id in "${IDS[@]}"; do MODELOS="$MODELOS,wnn-map-p$id=$(ckpt "$id")"; done
MODELOS="${MODELOS#,}"
[ "$COM_MADDPG" = 1 ] && MODELOS="$MODELOS,maddpg"
fila() {
  uv run python scripts/spec06_campanha_fila.py --modelos "$MODELOS" --celulas 2:12,24,36 \
    --paralelo "$PARALELO" --gates "$G" --dir-saida "$C" "$@"
}
echo "[$(ts)] campanha · limpo"
fila --regimes limpo --sigmas 10
for S in $SIGMAS; do
  echo "[$(ts)] campanha · σ=$S · sem-kf, com-kf"
  fila --regimes sem-kf,com-kf --sigmas "$S"
done
echo "[$(ts)] FIM (${IDS[*]}) — CSVs em $C/wnn-map-p*-a2s*.csv"
