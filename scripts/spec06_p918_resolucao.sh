#!/bin/bash
# O termômetro maior ajuda? A config do p918 (melhor modelo de 2 drones da grade de
# mapeamento: n 8, m 8, σ 0,50, φ 0,70, semente do mapeamento 0, passo 8e-4) treinada a
# 50 M com T = 48 e T = 64 em vez de 32, e depois a MESMA campanha dos modelos wnn-map
# (a2s12/24/36 · limpo + σ 10 e 25, sem e com filtro, vizinho divulgado).
#
# Roda com o CÓDIGO do worktree da grade de mapeamento (o que treinou e avaliou o p918:
# tem `--seed-mapeamento` e o vizinho divulgado); este arquivo só orquestra.
#   1. lança os treinos que não estiverem rodando; retoma de checkpoints/ultimo se morreram;
#   2. espera os dois;
#   3. atestados RF-05 dos dois modelos nas 3 células;
#   4. campanha, rótulos `wnn-map-p918-T48` e `wnn-map-p918-T64`.
#
#     nohup bash scripts/spec06_p918_resolucao.sh >> /home/rnagao/mestrado/fusao/reports/spec06-p918-resolucao.log 2>&1 &
#     tail -n 2 -f /home/rnagao/mestrado/fusao/reports/spec06-p918-resolucao.log \
#         /home/rnagao/mestrado/fusao/reports/spec06-50M-mapeamento-p918-T48-a2s12-24-36.log \
#         /home/rnagao/mestrado/fusao/reports/spec06-50M-mapeamento-p918-T64-a2s12-24-36.log
set -u
export RAIZ_DADOS=${RAIZ_DADOS:-/home/rnagao/mestrado/fusao}
CODIGO=${CODIGO:-$RAIZ_DADOS/.claude/worktrees/grade-seed-mapeamento}
export UAVWNN_REFERENCE_ROOT=${UAVWNN_REFERENCE_ROOT:-$RAIZ_DADOS/vendor/gradys-data-collection}
export RUNS=spec06-50M-mapeamento
export GRADE="$RAIZ_DADOS/reports/spec06-busca-mapeamento-a2s12-24-36.json"
TS=( ${TS:-48 64} )
SIGMAS=${SIGMAS:-10 25}
PARALELO=${PARALELO:-6}
C="$RAIZ_DADOS/reports/campanha"; G="$RAIZ_DADOS/results/etapa2"
ts() { date '+%F %T'; }
cd "$CODIGO" || exit 1

PIDS=()
for T in "${TS[@]}"; do
  export ROTULO="p918-T$T-a2s12-24-36"
  d="$RAIZ_DADOS/runs/$RUNS/$ROTULO"
  [ -d "$d/checkpoints/deploy" ] && { echo "[$(ts)] $ROTULO já tem deploy — não treino de novo"; continue; }
  pid=$(pgrep -f -- "--saida $d( |\$)" | head -1 || true)
  if [ -n "$pid" ]; then echo "[$(ts)] treino $ROTULO já em curso (pid $pid) — adotado"; PIDS+=("$pid"); continue; fi
  RET=""
  [ -f "$d/checkpoints/ultimo/procedencia.json" ] && { RET="--retomar $d/checkpoints/ultimo"; echo "[$(ts)] $ROTULO: retomando do último checkpoint"; }
  # Direto no treinador, sem `--config-de`: a grade não tem pontos com T 48/64, então
  # todos os hiperparâmetros vão explícitos (os do p918).
  LOG="$RAIZ_DADOS/reports/$RUNS-$ROTULO.log"
  mkdir -p "$RAIZ_DADOS/runs/$RUNS"
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  echo "[$(ts)] lançando treino $ROTULO · log $LOG"
  # shellcheck disable=SC2086
  nohup uv run python scripts/spec06_treino_multiagente.py --na 2 --ns 12,24,36 --resolucao "$T" \
    --b-max 50000000 --val-n 100 --saida "$d" \
    --passo 8e-4 --sigma 0.50 --tupla 8 --m 8 --phi 0.70 --seed-mapeamento 0 --c-max none $RET >> "$LOG" 2>&1 &
  pid=$!
  sleep 30
  if ! kill -0 "$pid" 2>/dev/null; then echo "[$(ts)] $ROTULO MORREU na inicialização:"; tail -5 "$LOG"; continue; fi
  PIDS+=("$pid")
done

if [ ${#PIDS[@]} -gt 0 ]; then
  echo "[$(ts)] esperando pids ${PIDS[*]} (checagem a cada 10 min)"
  while :; do
    vivos=0
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && vivos=$((vivos+1)); done
    [ "$vivos" -eq 0 ] && break
    sleep 600
  done
fi

MODELOS=""
for T in "${TS[@]}"; do
  d="$RAIZ_DADOS/runs/$RUNS/p918-T$T-a2s12-24-36"
  if [ -d "$d/checkpoints/deploy" ]; then
    echo "[$(ts)] p918-T$T com deploy · $(grep -E '^Na=2' "$RAIZ_DADOS/reports/$RUNS-p918-T$T-a2s12-24-36.log" | tail -1)"
    MODELOS="$MODELOS,wnn-map-p918-T$T=$d/checkpoints/deploy"
  else
    echo "[$(ts)] p918-T$T SEM checkpoints/deploy — fora da campanha; ver $RAIZ_DADOS/reports/$RUNS-p918-T$T-a2s12-24-36.log"
  fi
done
MODELOS="${MODELOS#,}"
[ -z "$MODELOS" ] && { echo "[$(ts)] nenhum modelo com deploy — sem campanha"; exit 1; }

gate() {   # $1=rótulo $2=Ns $3=checkpoint — grade padrão e, se reprovar, grade fina
  local R=$1 NS=$2 CKPT=$3
  local OUT="$G/gate_rf05-$R-a2s${NS}.json" LOG="$C/logs/gate-$R-a2s${NS}.log"
  [ -f "$OUT" ] && { echo "já existe: $OUT"; return 0; }
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  cd "$CODIGO"
  for GR in 0,0.25,1,4,8,16,32,64 0,0.25,0.5,1,2,3,4,5,6,8,12,16,32,64; do
    uv run python scripts/spec08_gate_rf05.py --checkpoint "$CKPT" --aproximador ntupla_dissertacao \
      --na 2 --ns "$NS" --episodios 100 --q-w-grade "$GR" --saida "$OUT" > "$LOG" 2>&1
    if grep -qE "=== APROVADO ===" "$LOG"; then
      echo "OK  $R a2s${NS} · $(grep -oE 'melhor q_w=[0-9.]+' "$LOG" | tail -1) · grade $GR"; return 0
    fi
    echo "reprovado na grade $GR: $R a2s${NS} — tentando grade fina"; rm -f "$OUT"
  done
  echo "REPROVADO  $R a2s${NS} — ver $LOG"
}
export -f gate; export CODIGO G C
mkdir -p "$C/logs"
echo "[$(ts)] atestados RF-05"
{ for NS in 12 24 36; do for par in ${MODELOS//,/ }; do echo "${par%%=*} $NS ${par#*=}"; done; done; } \
  | xargs -d '\n' -P "$PARALELO" -I{} bash -c 'gate $1 $2 $3' _ {}

fila() { uv run python scripts/spec06_campanha_fila.py --modelos "$MODELOS" --celulas 2:12,24,36 \
           --paralelo "$PARALELO" --gates "$G" --dir-saida "$C" "$@"; }
echo "[$(ts)] campanha · limpo"; fila --regimes limpo --sigmas 10
for S in $SIGMAS; do echo "[$(ts)] campanha · σ=$S · sem-kf, com-kf"; fila --regimes sem-kf,com-kf --sigmas "$S"; done
echo "[$(ts)] FIM — CSVs em $C/wnn-map-p918-T*-a2s*.csv"
