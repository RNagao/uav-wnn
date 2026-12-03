#!/bin/bash
# Treino LONGO (50 M) dos 5 melhores pontos da grade `mapeamento` de Na = 2
# (reports/spec06-busca-mapeamento-a2s12-24-36.json), escolhidos por SR médio nas
# 3 sementes de treino — a 500 mil passos a cobertura satura em ~98 % e não separa.
#
# Cada modelo vai para runs/spec06-50M-mapeamento/p<id>-T<T>-a2s12-24-36, com a
# SUA semente do mapeamento. `--c-max none` como nos 50 M anteriores de Na = 2
# (a asserção derrubou dois deles por picos isolados); a guarda de colapso e a
# curva de validação seguem ligadas.
#
#     bash scripts/spec06_treino_mapeamento.sh             # lança os que não estão rodando
#     bash scripts/spec06_treino_mapeamento.sh --retomar   # retoma de checkpoints/ultimo
#     tail -f /home/rnagao/mestrado/fusao/reports/spec06-50M-mapeamento-p906-T32-a2s12-24-36.log
set -u
cd "$(dirname "$0")/.."
export RAIZ_DADOS=${RAIZ_DADOS:-/home/rnagao/mestrado/fusao}
export RUNS=spec06-50M-mapeamento
export GRADE="$RAIZ_DADOS/reports/spec06-busca-mapeamento-a2s12-24-36.json"
RETOMAR=${1:-}

#        id   T   σ     n   m  φ     mapeamento
PONTOS=("906 32 0.50  8  4 0.85 7920"
        "371 16 0.35  8  4 0.90 7920"
        "611 32 0.35 12  4 0.90 7920"
        "918 32 0.50  8  8 0.70 0"
        "544 32 0.35  8  4 0.70 42")

for p in "${PONTOS[@]}"; do
  read -r id T sg n m phi sm <<< "$p"
  export ROTULO="p$id-T$T-a2s12-24-36"
  EXTRA=()
  ult="$RAIZ_DADOS/runs/$RUNS/$ROTULO/checkpoints/ultimo"
  if [ "$RETOMAR" = "--retomar" ] && [ -f "$ult/procedencia.json" ] \
     && [ ! -d "$RAIZ_DADOS/runs/$RUNS/$ROTULO/checkpoints/deploy" ]; then
    EXTRA=(--retomar "$ult")
  fi
  bash scripts/spec06_treino_celula.sh 2 "$T" \
    --passo 8e-4 --sigma "$sg" --tupla "$n" --m "$m" --phi "$phi" \
    --seed-mapeamento "$sm" --c-max none "${EXTRA[@]}" \
    || echo "  (p$id não lançado)"
done
