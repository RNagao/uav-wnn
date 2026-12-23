"""Grade de hiperparâmetros da rede da DISSERTAÇÃO — `Na` fixo ou REVEZADO, sem ruído.

Algoritmo 4.4 (§4.3): gradiente funcional no ator, regressão com esquecimento no
crítico. Três modos:

    grade       fatorial completo num dos níveis de `GRADE`
    aleatoria   sorteio sobre todos os eixos, para orçamento pequeno
    longa       lista explícita de pontos, para corridas de orçamento grande

`Na` E `Ns` SÃO PARÂMETROS, E PODEM SER LISTAS

`--na 1 --ns 12` (padrão) é a grade de sempre. `--na 1,2,4` e/ou `--ns 12,24` treinam
CADA ponto com uma rede só, revezando a célula `(Na, Ns)` a cada episódio —
round-robin sobre o produto das listas, na ordem dada, `Na` por fora —, e validam e
testam em cada célula; a métrica de seleção é a MÉDIA da cobertura entre elas. Três
consequências, todas declaradas:

    observação     `state_num_closest_drones = max(Na) − 1` em TODAS as células,
                   senão a rede não tem como ler os dois tamanhos. É o padrão de
                   Lamenza só para o maior `Na`; nos menores os slots que sobram
                   chegam com `−1`, o mesmo padding dos sensores. `Ns` não muda a
                   largura: entram sempre os 12 sensores mais próximos, e a
                   recompensa da eq. 5-6 já é normalizada por `Ns`.
    treino         uma trajetória de ator-crítico POR DRONE compartilhando a rede,
                   e recompensa de time dividida por `Na` — o laço (e o motivo) do
                   `spec06_treino_multiagente.py`. O laço single-agente registrava
                   uma transição por passo e treinava só o último drone.
    protocolo      Lamenza treina uma rede por célula `(Na, Ns)`. Uma rede para
                   várias é experimento à parte, não substituto da campanha
                   comparável, e vai no relatório como tal.

    uv run python scripts/spec06_busca.py --na 1,2,4 --ns 12,24 --niveis reduzido

O BRAÇO `anbubus` SAIU DAQUI, e a razão é de método

A rede do `anbubus` é um aproximador de função **para PPO** — o `experiment.py` das
oito tarefas publicadas roda `tune.run("PPO", …)`. Rodá-la sob o Algoritmo 4.4 a
deixa sem o recorte do objetivo (`clip_param = 0,3`), sem GAE, com 125× mais
atualizações e com σ fixa em vez de aprendida. Media a rede fora do algoritmo para o
qual foi feita.

O resultado disso está medido, e é claro: na corrida de 10 M, **6 abortos de 6**
contra 0 de 6 da dissertação — mas o ponto "seguro" dela chegou a 77,6 % de cobertura
e SR 55 % antes de divergir. A rede aprende; ela não sustenta sob este algoritmo.

O braço dela vive em `spec06_grid_ppo.py`, com os hiperparâmetros pareados com os
desta grade onde eles transferem. As 720 corridas da grade `desempate`, que rodaram
os dois braços aqui, continuam válidas e reprodutíveis: `--modelos ntupla_anbubus`
ainda funciona, só deixou de ser padrão.

A CONVERSÃO DA TAXA É POR AMOSTRA — e é o eixo `n` que obriga

Somar `passo` às `N` posições endereçadas muda `f` em `passo` na convenção de média
(eq. 4.12) e em `passo·N` na de soma. Como `N = ⌈25·T/n⌉` e a busca varia `T` e `n`,
**`N` varia de 12 a 200** no espaço amostrado. Uma tabela fixa de taxas equivalentes
seria válida para um único `(T, n)`.

Então o que se sorteia é o **passo efetivo em `f`** — a grandeza com o mesmo
significado nas duas convenções — e cada família recebe a taxa que o produz:

    média:  α = passo_efetivo          (dissertação)
    soma:   α = passo_efetivo / N      (anbubus, quando pedido explicitamente)

POR QUE ALEATÓRIA E NÃO COORDENADA, no modo `aleatoria`

A T-06.4 prescreve descida coordenada. O desvio é declarado, e tem três razões: a
coordenada não vê interação (e medimos interação — `σ` mudou o resultado por 20×
enquanto `α` mudou por 15×); a aleatória cobre todos os eixos com qualquer orçamento
(Bergstra e Bengio, 2012); e o melhor ponto daqui é o ponto de partida da coordenada,
que fica mais curta por começar mais perto.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from spec06_treinar import REPLICAS, _cfgs, _ctx, avaliar, corpus_de_observacoes, \
    rodar_episodios_de_treino  # noqa: E402
from uavwnn.agents import APROXIMADORES  # noqa: E402
from uavwnn.agents.ac_continuo import AtorCriticoContinuo  # noqa: E402
from uavwnn.agents.base import Observacao  # noqa: E402
from uavwnn.agents.politica_continua import NormalProjetada  # noqa: E402
from uavwnn.campanha import (  # noqa: E402
    FAIXA_PADRONIZADA,
    RECOMPENSAS,
    Corrida,
    NormalizadorMovel,
    PapeisDeSemente,
    carregar_bancos,
)
from uavwnn.campanha.treino import ParadaAntecipada  # noqa: E402
from uavwnn.encoding import TermometroQuantil  # noqa: E402
from uavwnn.refenv import make_env  # noqa: E402
from uavwnn.refenv.runner import EnvConfig  # noqa: E402

# --- o espaço de busca ------------------------------------------------------

PASSO_EFETIVO = (5e-5, 4e-3)
"""Faixa log-uniforme do **passo em `f`**, não da taxa nominal.

Bracketa o vencedor da primeira grade (5e-4 na convenção de média, que É o passo
efetivo) com uma ordem de grandeza para cada lado. O limite superior fica em 4e-3
porque 8e-3 falhou em todas as sementes e 2e-3 falhou em `σ = 0,10`."""

SIGMA = (0.15, 0.60)
"""Uniforme. A primeira grade mediu um **degrau** entre 0,10 (3 %) e 0,20 (72 %), com
0,20 no teto da faixa — evidência de que o ótimo está acima. Sobe até 0,60."""

RESOLUCAO = (16, 32, 64)
"""`T` do termômetro. A T-06.4 pede `{8, 32, 128}`; 8 é grosseiro demais para 25
dimensões e 128 dá `B = 3200` bits, cujo custo por decisão não cabe no orçamento."""

TUPLA = (8, 12, 16, 24, 32)
"""`n`. Cobre a faixa do PRD (`{8,10,12}`) **e** a do Katopodis em tarefa contínua
(`{16,32,64}`), que a pergunta aberta 2 pedia para unir."""

PASSOS_M = (4, 8, 16, 32)
"""`m` do retorno de `m` passos. Faixa própria: o apêndice A não reporta `m` para as
tarefas contínuas."""

PHI = (0.70, 0.85, 0.99, 1.0, 0.90)
"""Esquecimento do crítico da dissertação. `1,0` é o controle sem esquecimento.

FORA DE ORDEM DE PROPÓSITO: `idx_critico` é um ÍNDICE nesta tupla, e as corridas já
gravadas guardam o índice. O `0,90` entrou depois, para a grade `mapeamento`, e por
isso vai no FIM (índice 4) — inseri-lo na posição ordenada trocaria o φ de todo
registro antigo com `idx_critico ≥ 2`."""

N_PHI_SORTEIO = 4
"""Quantos φ o modo `aleatoria` sorteia: os quatro originais. Fixo, e não
`len(PHI)`, porque mudar o limite de `g.integers` mudaria os sorteios de uma
`--seed-busca` já usada."""

RAZAO_CRITICO = (1.0,)
"""Vestígio: o eixo de crítico da família `anbubus`, que NÃO é mais braço deste
script.

A rede do `anbubus` é um aproximador para PPO, e o braço dela mudou para
`spec06_grid_ppo.py`. Rodá-la sob o Algoritmo 4.4 media a rede fora do algoritmo
para o qual foi feita, e o resultado disso está medido: 6 abortos de 6 na corrida de
10 M, contra 0 de 6 da dissertação.

A tupla fica com um elemento em vez de sumir porque `_montar` ainda aceita a família
— quem passar `--modelos ntupla_anbubus` explicitamente continua rodando, e os 720
pontos da grade `desempate` foram gerados assim. Apagar o caminho tornaria aqueles
dados irreproduzíveis."""


SEED_MAPEAMENTO = (7919, 7920, 7921, 0, 42)
"""Sementes CRUAS do mapeamento da n-tupla, eixo só da grade `mapeamento`.

O valor vai sem deslocamento para `default_rng(seed).permutation(B)`:

    7919, 7920, 7921   os três ladrilhamentos que as grades anteriores usaram
                       (`7919 + seed_train`, com `seed_train` em 0..2)
    0                  o do treino multiagente, que cria a rede com `seed=0`
    42                 um ladrilhamento novo, nunca medido

Nos demais níveis e modos a chave não existe na amostra e o ladrilhamento segue
amarrado a `seed_train` pela D-06.1."""


# --- a grade fatorial, em dois níveis de cardinalidade ---------------------
#
# O custo é aritmética, e ele decide o desenho (12 núcleos, ~6,5 min/corrida a
# 200 mil passos):
#
#   completo  passo(3)×σ(3)×T(3)×n(5)×m(4)×crítico(4) = 2 160 pontos
#             × 2 modelos × 1 semente =  4 320 corridas ->   39 h
#             × 2 modelos × 3 sementes = 12 960 corridas ->  117 h
#   reduzido  passo(3)×σ(3)×T(2)×n(3)×m(2)×crítico(2) =   216 pontos
#             × 2 modelos × 1 semente =    432 corridas ->  3,9 h
#             × 2 modelos × 3 sementes =  1 296 corridas -> 11,7 h
#
# Os dois são **fatoriais completos** — o reduzido não é uma amostra do completo,
# é o mesmo cruzamento com menos níveis por eixo. A diferença é resolução, não
# cobertura, e é isso que o torna uma escolha de orçamento em vez de um atalho.

GRADE = {
    # --- grade de MAPEAMENTO: a semente do ladrilhamento vira hiperparâmetro ---
    #
    # `passo` fixo em 8e-4 (o dos dois melhores pontos da corrida longa) e
    # `normalizar` fixo em False (medido: piora). O que se varre é a arquitetura
    # (`σ`, `T`, `n`, `m`, `φ`) cruzada com o eixo NOVO:
    #
    # `seed_mapeamento` é a semente do mapeamento da n-tupla. Nos outros níveis ela
    #   não é eixo — fica amarrada a `seed_train` pela D-06.1, e o sorteio do
    #   ladrilhamento se confunde com o do ruído de exploração. Aqui os dois se
    #   cruzam: cada ladrilhamento roda com todas as `--sementes`, e dá para
    #   separar "este mapeamento é melhor" de "esta semente de treino teve sorte".
    #   O valor é a semente crua do sorteio — ver `SEED_MAPEAMENTO`.
    #
    # `T = 64` e `n = 24` SAÍRAM, por custo: em Na = 2 a grade com eles foi
    #   estimada em 18–25 dias, e `T64/n24` passava de 0,9 GB por worker já em 64
    #   mil passos. `n = 16` entra no lugar do 24: ficam `T ∈ {16, 32}` e
    #   `n ∈ {8, 12, 16}`.
    #
    #   1 × 3 × 2 × 3 × 4 × 3 × 1 × 5 = 1 080 pontos, a 500 mil passos por corrida
    #   (`B_SWEEP_POR_NIVEL`)
    "mapeamento": {
        "passo_efetivo": (8e-4,),
        "sigma": (0.20, 0.35, 0.50),
        "resolucao": (16, 32),
        "tupla": (8, 12, 16),
        "passos_m": (4, 8, 16, 32),
        # φ = 0,70, 0,85 e 0,90 — o 0,90 no lugar do 0,99 do `desempate`
        "idx_critico": (0, 1, 4),
        "normalizar": (False,),
        "seed_mapeamento": SEED_MAPEAMENTO,
    },
    # --- grade de DESEMPATE: a decisão não decidiu, e disse por quê ---------
    #
    # A grade `decisao` (108 corridas) deu Δ = +0,7 pp com IC [-2,9; +3,8] — inclui
    # zero. Mas separando por regime de estabilidade o quadro é nítido:
    #
    #   estável   (passo ≤ 5e-4)   Δ = +4,3 pp  IC [+2,0; +6,3]  11/12 pontos
    #   instável  (passo = 1,5e-3) Δ = -6,7 pp  IC [-12,3; -1,3]  1/6 pontos
    #
    # e o instável não é média comparável: morreram 13/18 corridas da dissertação
    # contra 8/18 do anbubus, e as mortas entram com a cobertura do momento da
    # morte. Cada eixo abaixo responde a um achado daquela grade.
    #
    # O QUE ENTRA, E POR QUÊ
    #
    # `passo` de 3e-4 a 3e-3, cinco níveis. É o eixo da INTERAÇÃO: a dissertação
    #   pica em 5e-4 e cai; o anbubus sobe monotonicamente (7,7 -> 15,9 -> 18,5 %)
    #   e ainda estava subindo no topo da faixa. Bracketa os dois ótimos em vez de
    #   um só — foi exatamente esse viés que fez as 192 corridas antigas (passo =
    #   2e-4, o único nível onde a dissertação domina os seis pontos) parecerem
    #   veredito geral.
    #
    # `crítico` volta com três níveis, e é o eixo que mais importa aqui: é o único
    #   em que as duas famílias diferem por construção (φ acumulativo contra taxa
    #   de descida), nunca foi variado, e é o suspeito da mortalidade. O crítico da
    #   dissertação acumula pela eq. (4.8), o que produz picos de δ maiores — e é
    #   δ·∇log π que a assertiva mede. Se for isso, φ = 0,70 estabiliza.
    #
    # `T` e `n` voltam com dois níveis. Fixá-los em (16, 12) na grade de decisão
    #   limitou o melhor ponto a 31 % de cobertura, contra 77,5 % que a grade de
    #   dois eixos tinha alcançado com outro (T, n).
    #
    # O QUE SAI, E A ECONOMIA É MERECIDA
    #
    # `normalizar` sai, fixado em False: medido, ele PIORA os dois (dissertação
    #   15,8 -> 13,5 %, anbubus 14,9 -> 13,2 %). A hipótese de que a estagnação do
    #   anbubus era artefato do nosso codificador está refutada — era o passo. Sair
    #   corta a grade pela metade, e essa é a economia paga pela medição.
    #
    # `m` fica fixo em 8 e isso é uma LIMITAÇÃO DECLARADA, não uma conclusão: ele
    #   entra em δ, que é o que dispara a assertiva, então poderia interagir com a
    #   mortalidade. Cruzá-lo dobraria para 27 h. Fica para a coordenada da T-06.4.
    #
    # ORÇAMENTO: 200 mil passos, não 75 mil. Na grade de decisão o SR foi 0 % nas
    # 108 corridas — ninguém completou um episódio, então ela mediu "quem chega
    # mais longe antes de desistir", não quem resolve a tarefa. A grade de dois
    # eixos chegou a 34 % de SR com 200 mil.
    #
    #   5 × 2 × 2 × 2 × 3 = 120 pontos × 2 modelos × 3 sementes = 720 corridas
    #   a 13 min/corrida medidos em 12 processos -> ~13,5 h
    "desempate": {
        "passo_efetivo": (3e-4, 5e-4, 8e-4, 1.5e-3, 3e-3),
        "sigma": (0.20, 0.35),
        "resolucao": (16, 32),
        "tupla": (12, 24),
        "passos_m": (8,),
        "idx_critico": (0, 1, 2),
        "normalizar": (False,),
    },
    # --- grade de DECISÃO: só para escolher entre os dois modelos -----------
    #
    # Não é triagem de hiperparâmetro; é um teste pareado com um objetivo único.
    # Por isso varre apenas os eixos em que a evidência anterior era fina ou
    # confundida, e **fixa** os demais em valores defensáveis:
    #
    #   varridos   passo (3) × σ (3) × normalizar (2) = 18 pontos
    #   fixos      T = 16, n = 12 (N = 34, custo médio-baixo)
    #              m = 8  (o mais barato dos dois níveis)
    #              crítico: φ = 0,85 (o melhor nas 4 tarefas do apêndice A) e
    #                       razão = 1,0 (crítico na mesma taxa do ator, o default)
    #
    # POR QUE ESTES TRÊS EIXOS
    #
    # `passo` e `σ` são os dominantes medidos, e as 192 corridas anteriores
    # cobriam **um único nível de cada** (2e-4 e 0,20) — o resultado pareado
    # valia para um canto do espaço. `normalizar` entra porque a estagnação do
    # anbubus pode ser artefato do nosso codificador, e sem cruzá-lo com passo e
    # σ não há como separar "saturou" de "pipeline errado".
    #
    # RESSALVA REGISTRADA: `α` e `σ` continuam **confundidos** — o passo efetivo é
    # `~α·δ/σ`, então variar `σ` muda exploração E tamanho do passo. Para ESTA
    # pergunta isso é tolerável, porque o confundimento é idêntico nos dois braços
    # (mesma política, mesmo σ) e portanto não favorece nenhum. Para concluir qual
    # `σ` é melhor, seria preciso reparametrizar.
    "decisao": {
        "passo_efetivo": (2e-4, 5e-4, 1.5e-3),
        "sigma": (0.20, 0.35, 0.50),
        "resolucao": (16,),
        "tupla": (12,),
        "passos_m": (8,),
        "idx_critico": (1,),
        "normalizar": (False, True),
    },
    "reduzido": {
        "passo_efetivo": (2e-4, 5e-4, 1.5e-3),
        "sigma": (0.20, 0.35, 0.50),
        "resolucao": (16, 32),
        "tupla": (8, 12, 24),
        "passos_m": (8, 16),
        "idx_critico": (1, 2),
        "normalizar": (False, True),
    },
    "completo": {
        # `passo` centrado no vencedor da primeira grade (5e-4 efetivo)
        "passo_efetivo": (2e-4, 5e-4, 1.5e-3),
        # `σ` a partir de 0,20, que era o TETO da faixa anterior e onde estava o
        # degrau — a faixa antiga já foi medida como estrangulada
        "sigma": (0.20, 0.35, 0.50),
        "resolucao": (16, 32, 64),
        "tupla": (8, 12, 16, 24, 32),
        "passos_m": (4, 8, 16, 32),
        "idx_critico": (0, 1, 2, 3),
        "normalizar": (False, True),
    },
}
"""O eixo `normalizar` carrega o **par coerente** de cada pipeline, e não a
normalização isolada — ver `campanha.normalizacao` para por que isolar não é
possível:

    False   `TermometroQuantil` ajustado ao corpus cru        (nosso)
    True    normalização móvel + termômetro de faixa fixa     (do `anbubus`)

Ele existe porque o braço `ntupla_anbubus` **estagnou** em ~37 % de cobertura (+0,8
pontos ao dobrar o orçamento, contra +14 do outro braço) usando o nosso codificador,
enquanto todas as configurações dos autores usam `MeanStdFilter`. Sem este eixo, não
há como distinguir "saturou" de "codificador errado"."""


B_SWEEP_PADRAO = 400_000
B_SWEEP_POR_NIVEL = {"mapeamento": 500_000}
"""Orçamento padrão por nível, quando `--b-sweep` não é passado. A grade
`mapeamento` roda a 500 mil passos; os demais níveis e modos ficam nos 400 mil de
sempre, para o padrão deles não mudar debaixo de quem os reproduz."""


def b_sweep_padrao(modo: str, nivel: str) -> int:
    """O orçamento por corrida quando `--b-sweep` é omitido."""
    if modo == "grade":
        return B_SWEEP_POR_NIVEL.get(nivel, B_SWEEP_PADRAO)
    return B_SWEEP_PADRAO


_PHI070 = {"sigma": (0.35, 0.50), "idx_critico": (0,), "seed_mapeamento": (0, 42, 7920)}
"""O que os três blocos de φ = 0,70 têm em comum."""

GRADE_EXTENSAO = {
    # T = 48 e 64 na grade `mapeamento` (2026-12-03). O motivo de `T = 64` ter saído
    # era o par `T64/n24` (0,9 GB por worker); sem `n = 24`, e com `n = 8` vencendo
    # (256 posições por RAM), a resolução alta ficou barata — e a pergunta "um
    # termômetro maior ajuda?" pede o eixo. Entra como EXTENSÃO, e não no eixo do
    # nível, para os 1 080 pontos já feitos manterem o `id` (p918, p544, …).
    #
    # Três blocos de 2026-12-22, com φ FIXO em 0,70 (nos 11 treinos de 50 M, os
    # quatro melhores têm φ = 0,70; a vantagem não aparece a 500 mil passos). Novos:
    # `T = 128`, `n = 6` e `m = 2` — `m` porque o SR sobe sem parar de 32 a 4 (27 →
    # 81 % com φ 0,70, T ≥ 32, n 8/12) e 4 era a ponta da faixa. Saem σ = 0,20 (94 %
    # de abortos) e m ≥ 8. Três sementes do mapeamento, não cinco, por custo. Os
    # blocos não se sobrepõem entre si nem aos pontos antigos: 72 + 18 + 18 = 108.
    "mapeamento": (
        {"resolucao": (48, 64)},
        {**_PHI070, "resolucao": (32, 48, 64, 128), "tupla": (6, 8, 12), "passos_m": (2,)},
        {**_PHI070, "resolucao": (128,), "tupla": (6, 8, 12), "passos_m": (4,)},
        {**_PHI070, "resolucao": (32, 48, 64), "tupla": (6,), "passos_m": (4,)},
    ),
}
"""Blocos acrescentados DEPOIS do produto do nível, com `id` continuando a contagem.

Acrescentar um valor no meio de um eixo renumera todo o produto cartesiano; a
extensão troca os eixos indicados, faz o produto do bloco novo e o anexa — os pontos
antigos ficam onde estavam e o `--retomar` (que casa por eixos) não refaz nenhum.
"""


def grade(nivel: str) -> list[dict]:
    """Produto cartesiano dos eixos — a grade **completa** naquele nível, seguida das
    extensões de `GRADE_EXTENSAO`.

    Os pontos são **compartilhados** pelos dois modelos, como na busca aleatória:
    cada configuração tem par exato no outro modelo, e a comparação é pareada por
    configuração e não só por orçamento.
    """
    import itertools
    fora = []
    for troca in ({}, *GRADE_EXTENSAO.get(nivel, ())):
        eixos = {**GRADE[nivel], **troca}
        chaves = list(eixos)
        for combo in itertools.product(*(eixos[k] for k in chaves)):
            fora.append({"id": len(fora), **dict(zip(chaves, combo))})
    return fora


def amostrar(n: int, seed: int = 20260921) -> list[dict]:
    """Sorteia `n` configurações, **compartilhadas** pelos dois modelos.

    Semente fixa: a busca precisa ser reproduzível como qualquer outra corrida, e um
    sorteio irreproduzível transformaria o vencedor em anedota.
    """
    g = np.random.default_rng(seed)
    fora = []
    for i in range(n):
        fora.append({
            "id": i,
            # log-uniforme: a escala de um passo de gradiente é multiplicativa
            "passo_efetivo": float(np.exp(g.uniform(*np.log(PASSO_EFETIVO)))),
            "sigma": float(g.uniform(*SIGMA)),
            "resolucao": int(g.choice(RESOLUCAO)),
            "tupla": int(g.choice(TUPLA)),
            "passos_m": int(g.choice(PASSOS_M)),
            # os índices do eixo de crítico são compartilhados; cada família traduz
            "idx_critico": int(g.integers(N_PHI_SORTEIO)),
            "normalizar": bool(g.integers(2)),
        })
    return fora


def _montar(aprox: str, cfg: EnvConfig, sem: PapeisDeSemente, amostra: dict,
            corpus: np.ndarray | None = None):
    """Instancia o modelo, convertendo a taxa para a convenção da família.

    `corpus` pronto é para o revezamento de `Na`: o termômetro quantil tem de ver
    observações de TODAS as células, senão os limiares ficam calibrados num `Na` e
    os outros caem fora de faixa.
    """
    d_obs = cfg.observation_size
    if corpus is None:
        corpus = corpus_de_observacoes(cfg)
    normaliza = bool(amostra.get("normalizar", False))
    if normaliza:
        # Pipeline do `anbubus`: normalização móvel + faixa FIXA. O normalizador é
        # semeado no corpus para não começar de estatística vazia — com `n = 1` o
        # desvio é 1 por convenção e as primeiras observações sairiam sem escala.
        nz = NormalizadorMovel(d_obs)
        for v in corpus:
            nz.atualizar(v)
        termo = TermometroQuantil(amostra["resolucao"]).ajustar(
            np.tile(np.linspace(*FAIXA_PADRONIZADA, 512)[:, None], (1, d_obs)))
    else:
        nz = None
        termo = TermometroQuantil(amostra["resolucao"]).ajustar(corpus)
    comum = dict(n_bits=termo.n_bits, tamanho_tupla=amostra["tupla"],
                 seed=sem.seed_tuple, n_dims_codificador=d_obs,
                 limiares_por_dim=amostra["resolucao"])

    # `N` depende de (T, n), então a conversão é POR AMOSTRA — ver o cabeçalho.
    from uavwnn.wnn.redes import RedeGradienteFuncional
    n_ram = RedeGradienteFuncional(termo.n_bits, amostra["tupla"], seed=0).n_ram
    passo = amostra["passo_efetivo"]

    if aprox == "ntupla_dissertacao":
        ap = APROXIMADORES[aprox](taxa_ator=passo, phi=PHI[amostra["idx_critico"]],
                                  **comum)
        detalhe = {"phi": PHI[amostra["idx_critico"]], "taxa_ator": passo}
    else:
        taxa = passo / n_ram
        # `min(...)`: `RAZAO_CRITICO` virou tupla de um elemento quando o anbubus
        # deixou de ser braço, e os `idx_critico` da grade `desempate` vão até 2.
        razao = RAZAO_CRITICO[min(amostra["idx_critico"], len(RAZAO_CRITICO) - 1)]
        ap = APROXIMADORES[aprox](taxa_ator=taxa, taxa_critico=taxa * razao, **comum)
        detalhe = {"razao_critico": razao, "taxa_ator": taxa}

    if nz is None:
        codificar = lambda v: termo.codificar(np.asarray(v, float)[None, :])[0]  # noqa: E731
    else:
        # `atualizar` segue a fase: no treino a estatística acompanha a deriva; na
        # avaliação ela congela, senão o agente se calibraria nos episódios de
        # avaliação — vazamento.
        def codificar(v, _t=termo, _n=nz):
            return _t.codificar(_n.aplicar(v, atualizar=not _n.congelado)[None, :])[0]

    pol = AtorCriticoContinuo(aproximador=ap, codificar=codificar,
                              politica=NormalProjetada(amostra["sigma"], None),
                              passos=amostra["passos_m"], id=f"busca_{aprox}",
                              treinando=True)
    return ap, termo, pol, {**detalhe, "n_ram": n_ram, "n_bits": termo.n_bits,
                            "normalizador": nz}


def _rotulo(na: int, ns: int) -> str:
    return f"a{na}s{ns}"


def _celulas(replica: str, nas: tuple[int, ...], nss: tuple[int, ...],
             raiz_bancos=None) -> dict:
    """Uma célula por `(Na, Ns)` do produto das listas, todas com a MESMA largura
    de observação. A ORDEM do dicionário é a ordem do revezamento: `Na` por fora,
    `Ns` por dentro, como as listas vieram.

    `state_num_closest_drones = max(Na) − 1` em todas: é o que deixa uma única rede
    ver qualquer `Na` da lista. Para o maior `Na` é exatamente o padrão de Lamenza
    (`Na − 1`); para os menores, os slots que sobram chegam com `−1` do
    `environment.py` — o mesmo padding dos sensores, que `Observacao.decodificar`
    já trata. Com um só `Na` nada muda: `max(Na) − 1 = Na − 1`. `Ns` não entra na
    largura: são sempre os 12 sensores mais próximos.
    """
    n_viz = max(nas) - 1
    out = {}
    for na in nas:
        for ns in nss:
            cfg_tr, cfg_av = _cfgs(replica, na, ns, n_vizinhos=n_viz)
            out[(na, ns)] = {"na": na, "ns": ns, "cfg_tr": cfg_tr, "cfg_av": cfg_av,
                             "ctx_tr": _ctx(cfg_tr), "ctx_av": _ctx(cfg_av),
                             "bancos": carregar_bancos(na, ns, raiz=raiz_bancos)}
    larguras = {c["cfg_tr"].observation_size for c in out.values()}
    assert len(larguras) == 1, f"larguras de observação diferentes: {larguras}"
    return out


def rodar_episodios_revezando(celulas: dict, acs: list,
                              recompensa, rng_cen, orcamento: int,
                              escala: float = 1.0, ep0: int = 0) -> dict:
    """Treina até gastar `orcamento` passos, REVEZANDO a célula a cada episódio.

    Round-robin sobre `celulas` (na ordem do dicionário) a partir do episódio
    `ep0`: com três células o episódio `k` roda a `k mod 3`-ésima. Uma rede,
    `max(Na)` trajetórias de ator-crítico — uma por drone, como no
    `spec06_treino_multiagente.py` —, e o episódio com `Na` drones usa as `Na`
    primeiras.

    A recompensa de time é dividida por `Na`, pelo motivo medido lá: sem isso o
    sinal total na rede compartilhada escala com `Na`, os retornos inflam e o δ
    estoura o `c_max`. É escalar positivo, não muda a política ótima. Com `Na = 1`
    este laço é o `rodar_episodios_de_treino` de sempre.
    """
    passos, ep = 0, ep0
    retornos: list[float] = []
    chaves = list(celulas)
    por_celula = {k: 0 for k in chaves}
    while passos < orcamento:
        chave = chaves[ep % len(chaves)]
        c = celulas[chave]
        na, cfg, ctx = c["na"], c["cfg_tr"], c["ctx_tr"]
        passos_max = int(cfg.max_episode_length / cfg.algorithm_iteration_interval) + 2
        s = int(rng_cen.integers(2_000_000_000, 4_000_000_000))
        env = make_env(cfg)
        random.seed(s)
        np.random.seed(s)
        obs, _ = env.reset()
        agentes = list(env.agents)
        assert len(agentes) == na <= len(acs)
        for i in range(na):
            # Mantém o gerador entre episódios (como o laço single-agente); o
            # deslocamento por drone é o do treinador multiagente.
            acs[i].reset(ctx, acs[i]._rng or np.random.default_rng(s + 7919 * i))
        antes, total = 0, 0.0
        for _ in range(passos_max):
            acoes = {a: acs[i].act(Observacao.decodificar(obs[a], ctx)).como_array()
                     for i, a in enumerate(agentes)}
            obs, _, term, trunc, _ = env.step(acoes)
            colhidos = int(env.sensors_collected)
            r_time = escala * recompensa(colhidos, antes, cfg.num_sensors)
            antes = colhidos
            total += r_time
            for i in range(na):                      # CADA drone fecha sua transição
                acs[i].registrar(r_time / na)
            passos += 1                              # passo de AMBIENTE
            if any(term.values()) or any(trunc.values()):
                break
            for i, a in enumerate(agentes):
                acs[i].passo_intermediario(Observacao.decodificar(obs[a], ctx))
            if passos >= orcamento:
                break
        for i in range(na):
            acs[i].fim_de_episodio()
        por_celula[chave] += 1
        ep += 1
        retornos.append(total)
        try:
            env.close()
        except Exception:  # pragma: no cover
            pass
    return {"passos": passos, "episodios": ep - ep0,
            "episodios_por_celula": por_celula,
            "recompensa_media": float(np.mean(retornos))}


def _registro(vals: tuple[int, ...]):
    """`1` para um valor só, `[1, 2, 4]` para o revezamento.

    O escalar preserva o `config_hash` (e as pastas) das 720 corridas já feitas
    com `Na = 1, Ns = 12`; a lista só aparece quando o experimento é outro."""
    return vals[0] if len(vals) == 1 else list(vals)


def _lista_de(rec: dict, campo: str, padrao: int) -> tuple[int, ...]:
    """Inverso de `_registro`; registros antigos, sem o campo, eram `Na=1, Ns=12`."""
    v = rec.get(campo, padrao)
    return tuple(v) if isinstance(v, list) else (int(v),)


def uma(args: tuple) -> dict:
    aprox, amostra, seed_train, replica, b, n_val, n_test, raiz, nas, nss = args
    nas, nss = tuple(nas), tuple(nss)
    r = REPLICAS[replica]
    celulas = _celulas(replica, nas, nss)
    reveza = len(celulas) > 1
    primeira = next(iter(celulas.values()))
    cfg_ref, cfg_av_ref = primeira["cfg_tr"], primeira["cfg_av"]   # mesma largura
    val = {k: c["bancos"].val.sementes[:n_val] for k, c in celulas.items()}
    test = {k: c["bancos"].test.sementes[:n_test] for k, c in celulas.items()}
    # `seed_mapeamento` só existe na amostra da grade `mapeamento`; sem ela, `None`
    # mantém o ladrilhamento amarrado a `seed_train` (D-06.1), como sempre foi.
    sem = PapeisDeSemente(seed_train=seed_train,
                          seed_mapeamento=amostra.get("seed_mapeamento"))
    base = {"aproximador": aprox, **amostra, "seed_train": seed_train,
            "b_sweep": b, "na": _registro(nas), "ns": _registro(nss)}

    try:
        corpus = np.concatenate([corpus_de_observacoes(c["cfg_tr"])
                                 for c in celulas.values()])
        ap, termo, pol, det = _montar(aprox, cfg_ref, sem, amostra, corpus=corpus)
        nz = det.pop("normalizador", None)
    except Exception as e:
        return {**base, "abortou": f"montagem: {type(e).__name__}: {e}",
                "cobertura": 0.0, "sr": 0.0,
                "ct_cens": float(cfg_av_ref.max_episode_length),
                "val_cobertura": 0.0, "passos": 0, "parede_s": 0.0}

    # Uma trajetória de ator-crítico POR DRONE, todas sobre o MESMO aproximador e
    # o mesmo codificador. `pol` é a primeira (e a única, com `Na = 1`); é ela que
    # avalia, porque o ator é compartilhado e a avaliação é determinística.
    acs = [pol] + [AtorCriticoContinuo(
        aproximador=ap, codificar=pol.codificar,
        politica=NormalProjetada(amostra["sigma"], None),
        passos=amostra["passos_m"], id=f"busca_{aprox}_a{i}", treinando=True)
        for i in range(1, max(nas))]

    cfg_corrida = {"busca": True, "replica": replica, "aproximador": aprox,
                   "na": _registro(nas), "ns": _registro(nss), "b_sweep": b,
                   **amostra, **det}
    if reveza:
        cfg_corrida["n_vizinhos_obs"] = max(nas) - 1
        cfg_corrida["bancos_por_celula"] = {
            _rotulo(*k): {"val": c["bancos"].val.hash, "test": c["bancos"].test.hash}
            for k, c in celulas.items()}
    corrida = Corrida(experimento=f"spec06-busca-{replica}", config=cfg_corrida,
                      sementes=sem, bancos=primeira["bancos"], raiz=Path(raiz))
    corrida.preparar()

    def salvar_checkpoint(rotulo: str) -> None:
        """Grava ator, crítico, termômetro **e** normalizador.

        Os três últimos são estado **treinado**, não configuração: os limiares do
        termômetro quantil vêm de um corpus, e a estatística do normalizador vem do
        treino. Um checkpoint sem eles carregaria o modelo com a entrada em outra
        escala — erro silencioso, com predições fora de faixa e nenhuma exceção.
        """
        dest = corrida.dir / "checkpoints" / rotulo
        dest.mkdir(parents=True, exist_ok=True)
        ap.salvar(dest)
        termo.salvar(dest / "termometro.npz")
        if nz is not None:
            nz.salvar(dest / "normalizador.npz")

    def avaliar_todas(sementes_por_celula: dict) -> dict:
        """Avalia em CADA célula; o agregado é a MÉDIA entre elas.

        Média simples, e não ponderada por episódios: cada célula é um problema, e
        a seleção não deve pender para a que por acaso tem mais sementes."""
        por = {}
        for k, c in celulas.items():
            m = avaliar(c["cfg_av"], pol, c["ctx_av"], sementes_por_celula[k])
            for linha in m["por_episodio"]:
                linha["na"], linha["ns"] = c["na"], c["ns"]
            por[k] = m
        if not reveza:
            return next(iter(por.values()))
        agg = {k: float(np.mean([m[k] for m in por.values()]))
               for k in ("sr", "ct_cens", "cobertura", "recompensa_media")}
        succ = [m["ct_succ"] for m in por.values() if not np.isnan(m["ct_succ"])]
        agg["ct_succ"] = float(np.mean(succ)) if succ else float("nan")
        agg["por_episodio"] = [l for m in por.values() for l in m["por_episodio"]]
        agg["por_celula"] = {_rotulo(*k): {j: m[j] for j in
                                           ("sr", "ct_cens", "ct_succ", "cobertura")}
                             for k, m in por.items()}
        return agg

    rng_cen = sem.rng_cenarios_treino()
    recompensa = RECOMPENSAS[r["recompensa"]]
    # `// 40` e não `// 20`: com 20 avaliações a guarda de MINIMO_AVALIACOES=20
    # tornava a parada antecipada impossível — ela só poderia disparar quando o
    # orçamento já tivesse acabado. Medido na primeira grade: nenhuma corrida parou.
    intervalo = max(1, b // 40)
    parada = ParadaAntecipada(maior_e_melhor=True)
    melhor, passos, ep, abortou = 0.0, 0, 0, None
    ep_por_celula = {k: 0 for k in celulas}
    t0 = time.perf_counter()
    try:
        while passos < b:
            info = rodar_episodios_revezando(
                celulas, acs, recompensa, rng_cen,
                min(intervalo, b - passos), r["escala_recompensa"], ep0=ep)
            passos += int(info["passos"])
            ep += int(info["episodios"])
            for k, n in info["episodios_por_celula"].items():
                ep_por_celula[k] += n
            if nz is not None:
                nz.congelar()
            m = avaliar_todas(val)
            if nz is not None:
                nz.descongelar()
            if m["cobertura"] > melhor:
                melhor = m["cobertura"]
                # Checkpoint de MELHOR validação, como a §4.4 manda — não o último.
                # Sem isto a grade produzia métricas e nenhum modelo, e escolher o
                # vencedor obrigaria a retreinar cada finalista do zero.
                salvar_checkpoint("melhor")
            # A curva por avaliação, que a primeira grade NÃO gravava — eu escrevi
            # um laço próprio e esqueci o `registrar`. Sem ela não há como
            # distinguir "estabilizou baixo" de "ainda subia quando o orçamento
            # acabou", que é exatamente o que se precisa saber de um ponto ruim.
            from uavwnn.campanha import Avaliacao
            corrida.registrar(Avaliacao(
                passo=passos, recompensa_media=float(m.get("recompensa_media", 0.0)),
                sr=float(m["sr"]), ct_cens=float(m["ct_cens"]),
                ct_succ=float(m["ct_succ"]), cobertura=float(m["cobertura"]),
                ocupadas=int(ap.ator.entradas_ocupadas()),
                parede_s=time.perf_counter() - t0,
                passos_por_s=passos / max(1e-9, time.perf_counter() - t0)))
            if parada.registrar(m["cobertura"]):
                break
    except Exception as e:
        # Aborto é INFORMAÇÃO sobre o ponto (aquele passo é instável), não perda da
        # busca. É o que faz a fronteira de estabilidade aparecer no resultado.
        abortou = f"{type(e).__name__}: {e}"

    if nz is not None:
        nz.congelar()
    salvar_checkpoint("final")
    # Poda pós-treino padrão — SÓ em corrida de orçamento real: um ponto de
    # grade a 200 mil passos não vira artefato de implantação, e a verificação
    # (100 episódios de val) custaria mais que o ponto inteiro.
    #
    # No revezamento o deploy é verificado na célula de MAIOR `Na` (e maior `Ns`):
    # o `deploy_pos_treino` monta o ambiente com os `Na − 1` vizinhos de Lamenza,
    # e só nesse `Na` isso coincide com a largura fixa em que a rede foi treinada.
    if b >= 1_000_000:
        try:
            from spec06_exportar_deploy import deploy_pos_treino
            na_dep, ns_dep = max(nas), max(nss)
            dep = deploy_pos_treino(corrida.dir / "checkpoints" / "final",
                                    na_dep, ns_dep,
                                    sementes=celulas[(na_dep, ns_dep)]["bancos"]
                                    .val.sementes[:100])
            print(f"  deploy podado ({dep.get('poda', 0):.0%}): "
                  f"{dep['deploy_kb']:.0f} KB · SR {dep['sr_cheio']:.1%}"
                  f"→{dep['sr_podado']:.1%} (val)"
                  + (f" · {dep['motivo']}" if "motivo" in dep else ""), flush=True)
        except Exception as e:                                # noqa: BLE001
            print(f"  aviso: deploy pós-treino falhou ({e})", flush=True)

    # AVALIA O CHECKPOINT DE MELHOR VALIDAÇÃO, não a rede viva — e a diferença foi
    # medida, não presumida.
    #
    # A rede viva é o estado FINAL. Salvávamos `melhor` (o comentário acima diz "como
    # a §4.4 manda") e reportávamos o final, que são redes diferentes. Medido na
    # melhor corrida do anbubus, as duas no banco `test`:
    #
    #     melhor  cobertura 80,2 %  SR 69,0 %  CT 193,0 s
    #     final   cobertura 79,4 %  SR 55,0 %  CT 250,8 s   <- o que era reportado
    #
    # Catorze pontos de SR subestimados, e SR é a métrica que Lamenza reporta. O
    # viés não é simétrico entre os braços: quem aborta mais tem o estado final mais
    # próximo da divergência, então era penalizado duas vezes.
    #
    # `melhor` pode não existir se a corrida abortou antes da primeira melhora; aí o
    # final é tudo que há, e é o que se avalia.
    dir_melhor = corrida.dir / "checkpoints" / "melhor"
    if dir_melhor.exists():
        try:
            ap.ator = type(ap.ator).carregar(next(dir_melhor.glob("*ator.npz")))
            ap.critico = type(ap.critico).carregar(
                next(dir_melhor.glob("*critico.npz")))
            termo_m = TermometroQuantil.carregar(dir_melhor / "termometro.npz")
            pol.codificar = lambda v, _t=termo_m: _t.codificar(
                np.asarray(v, float)[None, :])[0]
        except Exception as e:      # noqa: BLE001
            # Falha ao reler não pode custar a corrida inteira: registra e avalia o
            # que está em memória, que é o comportamento anterior.
            print(f"  aviso: não reli o checkpoint melhor ({e}); avaliando o final",
                  flush=True)
    final = avaliar_todas(test)
    corrida.gravar_eval_test(final["por_episodio"])
    extra = {"por_celula": final["por_celula"], "episodios_por_celula":
             {_rotulo(*k): v for k, v in ep_por_celula.items()}} if reveza else {}
    return {**base, **det,
            "passos": passos, "episodios": ep, "val_cobertura": float(melhor),
            "cobertura": final["cobertura"], "sr": final["sr"],
            "ct_cens": final["ct_cens"], "ct_succ": final["ct_succ"], **extra,
            "abortou": abortou, "parede_s": time.perf_counter() - t0,
            "dir": str(corrida.dir),
            "checkpoint_mb": round(sum(
                f.stat().st_size for f in (corrida.dir / "checkpoints").rglob("*")
                if f.is_file()) / 1e6, 3)}

PONTOS_LONGA = [
    # --- dissertação: os 3 melhores por média de 3 sementes, todos sem aborto ---
    ("ntupla_dissertacao", 8e-4, 0.35, 32, 12, 1),   # 50,1 % cob · SR 21,3 % · 0/3
    ("ntupla_dissertacao", 5e-4, 0.20, 32, 12, 1),   # 49,3 % cob · SR 12,7 % · 0/3
    ("ntupla_dissertacao", 8e-4, 0.35, 16, 12, 1),   # 46,0 % cob · SR  0,7 % · 0/3
]
"""Pontos da corrida longa: `(modelo, passo, σ, T, n, idx_critico)`.

`m = 8` e `normalizar = False` em todos, como na grade que os elegeu.

POR QUE O ANBUBUS NÃO ENTRA COM OS TRÊS "SEM ABORTO"

Porque os sem aborto dele não são os melhores dele. Ordenando por média de três
sementes, com abortos incluídos:

    46,6 % cob · SR méd 10,3 % (máx 30,0 %) · 2/3 abortos · passo 1,5e-3 σ 0,35
    30,1 %                                  · 1/3         · passo 1,5e-3 σ 0,35 T16
    29,0 % cob · SR méd  0,7 %              · 1/3         · passo 1,5e-3 σ 0,35 crit1
    ...
    19,2 % cob · SR      0,0 %              · 0/3         · passo 5e-4 σ 0,20  <- o melhor "seguro"

As QUATRO corridas do anbubus com SR > 0 na grade inteira estão em `passo 1,5e-3`
com `σ 0,35`, e uma delas COMPLETOU, com SR 30 % e cobertura 64,3 %. Eu havia
declarado esse nível "território morto" por contagem de abortos e estava errado: é
o ótimo dele. Comparar 19,2 % contra os 50,1 % da dissertação seria comparar o
ótimo de uma com um ponto seguro da outra.

Então o braço dele leva dois pontos do ótimo — que provavelmente vão abortar, e o
aborto é a resposta: "não sustenta o próprio ótimo" — e um seguro, para medir se os
19,2 % melhoram com 50× de orçamento.

DOIS SEEDS, NÃO TRÊS. 6 pontos × 2 sementes = 12 corridas, e 12 corridas em 12
workers dá contenção IDÊNTICA para todas. Com 3 sementes seriam 18 em duas ondas,
e a segunda rodaria com a máquina mais livre — o que contaminaria justamente a
comparação "pelo mesmo tempo" que esta corrida existe para fazer.
"""


_EIXOS = frozenset({"passo_efetivo", "sigma", "resolucao", "tupla",
                    "passos_m", "idx_critico", "normalizar", "seed_mapeamento"})
"""Os eixos que identificam uma corrida, e **só** eles.

DUAS EXCLUSÕES, POR MOTIVOS DIFERENTES

`phi`, `taxa_ator`, `n_ram` e as métricas estão no registro de progresso e **não**
podem entrar: os três primeiros são **derivados** do eixo de crítico e do passo por
família, então incluí-los faria a chave depender do modelo, e duas corridas do mesmo
ponto nunca casariam.

`seed_mapeamento` entra, e só pesa onde existe: a chave usa `rec.keys() & _EIXOS`,
então os registros dos níveis que não têm o eixo continuam casando como antes.

`id` fica fora porque ele é o índice do produto cartesiano, e **o índice muda com o
nível da grade**: a configuração `passo 5e-4, σ 0,20, T 16, n 12, crit 1` é `id=6` no
nível `decisao` e `id=25` no `desempate`. Com `id` na chave, dois níveis que
compartilham configurações e orçamento refariam o trabalho — o que importa quando a
descida coordenada da T-06.4 rodar no mesmo orçamento do desempate e sobrepor com
ele. Os eixos já determinam o ponto; o `id` só numera.

Na busca aleatória o `id` numera sorteios, mas dois sorteios com valores idênticos
**são** a mesma configuração — reaproveitar um pelo outro é inócuo, não é confusão.
"""


def _chave(rec: dict, eixos) -> tuple:
    """Identidade de uma corrida: modelo × semente × eixos.

    Ordena os eixos para que a chave não dependa da ordem de inserção do dict — em
    Python ela é estável, mas o JSON de um arquivo escrito por outra versão do
    script não precisa preservá-la.
    """
    return (rec["aproximador"], rec["seed_train"],
            tuple(sorted((k, rec[k]) for k in eixos)))


def _retomar(progresso, tarefas, b_sweep: int, nas: tuple[int, ...] = (1,),
             nss: tuple[int, ...] = (12,)) -> tuple[list[dict], str]:
    """Lê o progresso existente e devolve só o que serve para ESTA grade.

    Quatro filtros, e cada um evita um jeito diferente de contaminar o resultado:

    1. **Orçamento.** Um registro treinado por outro `b_sweep` é outra corrida —
       o `config_hash` da §4.7 já separa as pastas por isso. Registros sem o campo
       `b_sweep` vêm de uma versão anterior do script, que não o gravava; são
       recusados em vez de presumidos, porque presumir aqui misturaria corridas de
       75 mil passos com as de 200 mil e o comparativo cairia por terra.
    2. **Pertinência.** Um registro cuja chave não está nas tarefas desta grade
       sobrou de outra e não entra no relatório final.
    3. **Duplicidade.** Se o arquivo tem a mesma corrida duas vezes (retomada de
       retomada), vale a última.
    4. **Célula.** Um registro treinado com outra lista de `Na` ou de `Ns` é
       outra rede, mesmo nos mesmos eixos. Registros sem os campos são da
       versão que só fazia `Na = 1, Ns = 12`, e é assim que são lidos.

    Corridas ABORTADAS contam como concluídas e **não** são refeitas: o aborto é
    determinação, não falha de infraestrutura — mesma semente, mesmo ponto, mesmo
    estouro da assertiva de estabilidade.
    """
    alvos = {_chave({"aproximador": t[0], **t[1], "seed_train": t[2]},
                    t[1].keys() & _EIXOS)
             for t in tarefas}
    bons, notas = {}, []
    sem_campo = fora_orc = alheios = outra_cel = 0
    for linha in progresso.read_text().splitlines():
        if not linha.strip():
            continue
        try:
            x = json.loads(linha)
        except json.JSONDecodeError:
            continue          # última linha truncada por um Ctrl-C no meio da escrita
        if "b_sweep" not in x:
            sem_campo += 1
            continue
        if x["b_sweep"] != b_sweep:
            fora_orc += 1
            continue
        if (_lista_de(x, "na", 1) != tuple(nas)
                or _lista_de(x, "ns", 12) != tuple(nss)):
            outra_cel += 1
            continue
        k = _chave(x, x.keys() & _EIXOS)
        if k not in alvos:
            alheios += 1
            continue
        bons[k] = x
    if sem_campo:
        notas.append(f"{sem_campo} sem campo b_sweep (versão antiga) descartadas")
    if fora_orc:
        notas.append(f"{fora_orc} de outro orçamento descartadas")
    if alheios:
        notas.append(f"{alheios} de outra grade descartadas")
    if outra_cel:
        notas.append(f"{outra_cel} de outra célula (Na/Ns) descartadas")
    return list(bons.values()), " · ".join(notas)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replica", choices=sorted(REPLICAS), default="1b")
    ap.add_argument("--modelos", default="ntupla_dissertacao",
                    help="O `ntupla_anbubus` SAIU do padrão: a rede dele é um "
                         "aproximador para PPO, e o braço dela vive em "
                         "`spec06_grid_ppo.py`. Rodá-la sob o Algoritmo 4.4 media a "
                         "rede fora do algoritmo para o qual foi feita — e foi o que "
                         "produziu 6 abortos de 6 na corrida de 10 M.")
    ap.add_argument("--modo", choices=("grade", "aleatoria", "longa"), default="grade",
                    help="`grade` = fatorial completo; `aleatoria` = sorteio")
    ap.add_argument("--niveis", choices=tuple(GRADE), default="reduzido",
                    help="cardinalidade da grade fatorial — ver o custo impresso")
    ap.add_argument("--amostras", type=int, default=24,
                    help="só no modo `aleatoria`: sorteios COMPARTILHADOS")
    ap.add_argument("--na", default="1",
                    help="número de drones, ou LISTA separada por vírgula "
                         "(`1,2,4`): cada ponto treina UMA rede revezando os "
                         "valores por episódio, e valida/testa em cada um — ver "
                         "o cabeçalho")
    ap.add_argument("--ns", default="12",
                    help="número de sensores, ou LISTA (`12,24`): reveza como o "
                         "`--na`; com as duas listas, reveza o produto delas")
    ap.add_argument("--sementes", type=int, default=3)
    ap.add_argument("--b-sweep", type=int, default=None,
                    help="passos por corrida; padrão 500 000 na grade `mapeamento` "
                         "e 400 000 nos demais níveis e modos")
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--processos", type=int, default=12)
    ap.add_argument("--seed-busca", type=int, default=20260921)
    ap.add_argument("--raiz", default="runs")
    ap.add_argument("--saida", default="reports/spec06-busca.json")
    ap.add_argument("--retomar", action="store_true",
                    help="pula corridas já concluídas no .progresso.jsonl "
                         "existente, em vez de truncá-lo e refazer tudo")
    a = ap.parse_args()
    if a.b_sweep is None:
        a.b_sweep = b_sweep_padrao(a.modo, a.niveis)

    # Deduplica PRESERVANDO a ordem: ela é a ordem do revezamento.
    nas = tuple(dict.fromkeys(int(v) for v in a.na.split(",") if v.strip()))
    nss = tuple(dict.fromkeys(int(v) for v in a.ns.split(",") if v.strip()))
    if not nas or min(nas) < 1:
        ap.error(f"--na inválido: {a.na!r}")
    if not nss or min(nss) < 1:
        ap.error(f"--ns inválido: {a.ns!r}")
    n_cel = len(nas) * len(nss)

    modelos = a.modelos.split(",")
    if a.modo == "longa":
        # Pontos explícitos, um por modelo — NÃO é produto cartesiano, porque os
        # melhores de cada família não coincidem. Ver `PONTOS_LONGA`.
        amostras = None
        tarefas = [(mod, {"id": i, "passo_efetivo": pe, "sigma": sg,
                          "resolucao": T, "tupla": n, "passos_m": 8,
                          "idx_critico": ic, "normalizar": False},
                    sd, a.replica, a.b_sweep, a.n_val, a.n_test, a.raiz, nas, nss)
                   for i, (mod, pe, sg, T, n, ic) in enumerate(PONTOS_LONGA)
                   for sd in range(a.sementes)]
    elif a.modo == "grade":
        amostras = grade(a.niveis)
    else:
        amostras = amostrar(a.amostras, a.seed_busca)
    # MODELO NO LAÇO INTERNO: o `pool` despacha em ordem, então com o modelo no
    # laço externo a primeira rede rodaria inteira antes de a segunda começar. O
    # total seria o mesmo, mas nenhuma leitura parcial seria comparativa —
    # medido: 15 corridas concluídas, 15 da mesma rede. `chunksize` não resolve:
    # ele muda o lote, não a ordem.
    if amostras is not None:
        tarefas = [(m, s, sd, a.replica, a.b_sweep, a.n_val, a.n_test, a.raiz,
                    nas, nss)
                   for s in amostras for sd in range(a.sementes) for m in modelos]
    # EMBARALHA com semente fixa, e a razão foi medida.
    #
    # O produto cartesiano deixa os eixos em blocos: `resolucao` é o 3º, então `T`
    # alterna a cada 144 corridas. Com 12 workers, os 12 ficam quase sempre na
    # MESMA configuração de `T` — e aí o tempo por corrida mede **autocontenção do
    # bloco**, não o custo daquele ponto. Medido: `T=32` pareceu **18× mais lento**
    # que `T=16`, quando isolado é **1,7×**, e eu quase recomendei cortar um eixo
    # com base nisso.
    #
    # Pior que a medição errada: um parcial lido no meio do caminho fica enviesado
    # para o bloco corrente, e a leitura comparativa deixa de valer. Semente fixa
    # preserva a reprodutibilidade.
    import random as _r

    _r.Random(a.seed_busca).shuffle(tarefas)

    rot = ("corrida LONGA sobre os melhores pontos de cada modelo"
           if a.modo == "longa"
           else f"grade fatorial COMPLETA ({a.niveis})" if a.modo == "grade"
           else f"busca aleatória ({a.amostras} sorteios)")
    cel_txt = (f"Na={'/'.join(map(str, nas))} Ns={'/'.join(map(str, nss))}"
               + (f" ({n_cel} células revezando por episódio, "
                  f"{max(nas) - 1} vizinhos na observação)" if n_cel > 1 else ""))
    print(f"{rot} · réplica {a.replica} · {cel_txt} · sem ruído")
    if a.modo == "longa":
        print(f"{len(PONTOS_LONGA)} pontos ESPECÍFICOS por modelo × {a.sementes} "
              f"sementes = {len(tarefas)} corridas")
        for mod, pe, sg, T, n, ic in PONTOS_LONGA:
            print(f"  {mod:>19} passo {pe:.1e} σ {sg:.2f} T{T} n{n} crit {ic}")
    else:
        print(f"{len(amostras)} pontos COMPARTILHADOS × {len(modelos)} modelos "
              f"× {a.sementes} sementes = {len(tarefas)} corridas")
    print(f"B_sweep = {a.b_sweep:,} · {a.processos} processos")
    if a.modo == "grade":
        print("eixos: " + " × ".join(f"{k}({len(v)})" for k, v in
                                     GRADE[a.niveis].items()))
    # ESTIMATIVA a partir do custo MEDIDO, não de uma constante herdada.
    #
    # 1,80 ms por passo com os workers reciclados e 12 em paralelo (mediana sobre 72
    # corridas de T32/n12 da grade de desempate). O total de passos por corrida não
    # é só `b_sweep`: a avaliação intercalada roda 40 × `n_val` episódios e o teste
    # final `n_test`, a ~76 passos por episódio (medido em 8 900 episódios reais — o
    # `max_seconds_stalled = 30` trunca bem antes do teto de 1 000).
    #
    # A constante anterior (6,5 min/corrida a 200 mil passos) subestimava por 2× e
    # ignorava `n_val`/`n_test` por completo.
    #
    # Com revezamento, cada passo de ambiente custa `Na` decisões — a média da
    # lista no treino, e a avaliação roda uma vez por célula.
    MS_POR_PASSO, PASSOS_POR_EP = 1.80 * float(np.mean(nas)), 76
    _passos = (a.b_sweep + (40 * a.n_val + a.n_test) * PASSOS_POR_EP * n_cel)
    _lotes = -(-len(tarefas) // a.processos)     # ondas de `processos` corridas
    est = _lotes * _passos * MS_POR_PASSO / 1000 / 3600
    print(f"estimativa: ~{est:.1f} h de parede")
    print(f"progresso ao vivo: {Path(a.saida).with_suffix('.progresso.jsonl')}\n")

    # `imap_unordered` e não `map`: os resultados chegam **à medida que terminam**,
    # em vez de só no fim. É o que permite gravar o progresso e ler parciais sem
    # esperar as horas todas.
    progresso = Path(a.saida).with_suffix(".progresso.jsonl")
    progresso.parent.mkdir(parents=True, exist_ok=True)
    res = []
    if a.retomar and progresso.exists():
        res, desc = _retomar(progresso, tarefas, a.b_sweep, nas, nss)
        feitas = {_chave(x, x.keys() & _EIXOS) for x in res}
        antes = len(tarefas)
        tarefas = [t for t in tarefas
                   if _chave({"aproximador": t[0], **t[1], "seed_train": t[2]},
                             t[1].keys() & _EIXOS) not in feitas]
        print(f"RETOMANDO: {len(res)} corridas aproveitadas de "
              f"{antes} · {len(tarefas)} a fazer" + (f" · {desc}" if desc else ""))
        if not tarefas:
            print("nada a fazer — a grade já está completa.")
    else:
        progresso.write_text("")
    t0 = time.perf_counter()
    # `maxtasksperchild`: RECICLA o worker a cada N corridas, e a razão foi medida.
    #
    # Sem isso o processo do worker degrada — não a máquina, não a grade. Medido na
    # execução de 753 min: composição idêntica (44 % de abortos nas 25 primeiras
    # corridas, 40 % nas últimas; `N` e tamanho de checkpoint estáveis), memória sem
    # pressão, swap zerado, `espera-io` zero, CPU a 99 % — e ainda assim
    #
    #     ms/passo:  2,1 -> 2,8 -> 4,0 -> 6,9 -> 11,6 -> 20,0 -> 34,0 -> 51,6
    #     duração:   3,2 min nas 25 primeiras -> 120,6 min nas 25 últimas
    #
    # O teste que isolou a causa: um worker RECÉM-CRIADO, disputando as mesmas 12
    # threads, faz **4,3 ms/passo** enquanto os antigos fazem **51,6**. Doze vezes.
    # A degradação está no processo, não no ambiente compartilhado.
    #
    # A vazão despencou de 97,6 para 3,8 corridas/h, o que levaria a grade a 134 h.
    #
    # Eu havia atribuído isso a viés de fila ("os rápidos terminam primeiro") e
    # estava errado: aquilo explica a MÉDIA das concluídas subir, não a mesma
    # configuração ficar 12× mais lenta. Também testei vazamento por construção de
    # ambiente e não achei — mas o teste ia a 2 400 ambientes, e cada worker cria
    # ~50 mil (≈2 900 episódios por corrida × 17 corridas).
    #
    # NÃO É a construção de ambiente: medi a curva até 40 mil ambientes num só
    # processo e ela é PLANA (0,47 -> 0,27 ms/passo, RSS de 44 para 47 MB). O que
    # acumula é outra coisa — cada corrida constrói e descarta centenas de MB de
    # tabelas hash, e a assinatura (RSS estável, sem swap, sem I/O, buscas 12× mais
    # lentas) é de fragmentação de heap, que degrada localidade sem crescer memória.
    #
    # `1` e não `2`: a degradação medida é de **1,55× POR TAREFA**, geométrica —
    #
    #     tarefa 1 do worker:  2,0 ms/passo      tarefa 6: 13,9
    #     tarefa 2:            2,5               tarefa 7: 21,9
    #     tarefa 3:            3,7               tarefa 8: 34,1
    #     tarefa 4:            5,8               tarefa 9: 50,8
    #     tarefa 5:            9,0
    #
    # então `2` deixaria a segunda corrida de cada worker 1,55× mais lenta, 27 % de
    # penalidade média. E reciclar é barato de um jeito que eu havia estimado errado:
    # o `Pool` usa `fork`, o filho HERDA a memória do pai e não reimporta nada — é um
    # fork, da ordem de milissegundos, não os ~6 s de importação que eu supus.
    #
    # SEGURANÇA: o `maxtasks` do `multiprocessing` é checado DEPOIS de `completed +=
    # 1`, então o worker só sai ENTRE corridas — nenhuma é interrompida no meio.
    # Verifiquei também que o resultado não depende do estado do processo: a mesma
    # tarefa rodada como 1ª e como 4ª devolve `cobertura`, `sr`, `ct_cens`,
    # `val_cobertura` e `passos` idênticos.
    with mp.Pool(a.processos, maxtasksperchild=1) as pool:
        for i, x in enumerate(pool.imap_unordered(uma, tarefas, chunksize=1), 1):
            res.append(x)
            with open(progresso, "a") as f:
                f.write(json.dumps(x) + "\n")
            if i % 5 == 0 or i == len(tarefas):
                dec = time.perf_counter() - t0
                resta = dec / i * (len(tarefas) - i)
                print(f"  [{i:>5}/{len(tarefas)}] {i/len(tarefas):>5.1%} · "
                      f"decorrido {dec/60:>5.1f} min · resta ~{resta/60:>5.1f} min",
                      flush=True)
    parede = time.perf_counter() - t0

    import collections
    # O `id` de cada registro passa a ser o da TAREFA desta grade, pelo casamento de
    # eixos — não o que estava gravado. Registros reaproveitados de uma versão
    # anterior do nível trazem o `id` do produto cartesiano DAQUELA versão, e agrupar
    # por ele partia um ponto em dois ou fundia dois pontos diferentes (medido na
    # grade `mapeamento` de 2026-11: 1 084 "pontos" para 1 080 configurações, com
    # grupos de 1, 2 e 4 corridas em vez de 3).
    if a.modo == "grade":
        id_de = {tuple(sorted((k, s_[k]) for k in s_.keys() & _EIXOS)): s_["id"] for s_ in amostras}
        for x in res:
            x["id"] = id_de.get(tuple(sorted((k, x[k]) for k in x.keys() & _EIXOS)), x["id"])
    por = collections.defaultdict(list)
    for x in res:
        por[(x["aproximador"], x["id"])].append(x)

    print(f"{'modelo':>18} {'id':>3} {'passo':>8} {'σ':>5} {'T':>4} {'n':>3} "
          f"{'m':>3} {'crít':>6} {'map':>4} {'N':>4} {'cob':>7} {'SR':>6} {'ab':>4}")
    linhas = []
    for (m, i), g in sorted(por.items(),
                            key=lambda kv: -float(np.mean([x["cobertura"]
                                                           for x in kv[1]]))):
        a0 = g[0]
        cob = float(np.mean([x["cobertura"] for x in g]))
        sr = float(np.mean([x["sr"] for x in g]))
        ab = sum(x["abortou"] is not None for x in g)
        # `None` quando a corrida abortou na MONTAGEM: o retorno curto não tem
        # `phi` nem `razao_critico`, porque o modelo nunca chegou a existir.
        crit = a0.get("phi", a0.get("razao_critico"))
        crit_txt = "—" if crit is None else f"{crit:g}"
        # Média entre sementes POR célula, quando há revezamento.
        por_cel = {}
        for x in g:
            for cel, v in (x.get("por_celula") or {}).items():
                por_cel.setdefault(cel, []).append(v)
        por_cel = {cel: {k: float(np.mean([v[k] for v in vs]))
                         for k in ("cobertura", "sr", "ct_cens")}
                   for cel, vs in por_cel.items()}
        linhas.append({"modelo": m, "id": i, "cobertura": cob, "sr": sr,
                       "abortos": ab, "n": len(g), **{k: a0[k] for k in
                       ("passo_efetivo", "sigma", "resolucao", "tupla", "passos_m")},
                       "critico": crit, "n_ram": a0.get("n_ram"),
                       "seed_mapeamento": a0.get("seed_mapeamento"),
                       **({"por_celula": por_cel} if por_cel else {})})
        # "—" = ladrilhamento amarrado a `seed_train` (o eixo não existe no nível)
        mapa = a0.get("seed_mapeamento")
        mapa_txt = "—" if mapa is None else str(mapa)
        print(f"{m:>18} {i:>3} {a0['passo_efetivo']:>8.1e} {a0['sigma']:>5.2f} "
              f"{a0['resolucao']:>4} {a0['tupla']:>3} {a0['passos_m']:>3} "
              f"{crit_txt:>6} {mapa_txt:>4} {a0.get('n_ram') or 0:>4} "
              f"{cob:>6.1%} {sr:>5.1%} "
              f"{ab:>2}/{len(g)}")

    print(f"\n{'MELHOR POR MODELO':>40}")
    for m in modelos:
        cand = [l for l in linhas if l["modelo"] == m]
        if not cand:
            continue
        b = max(cand, key=lambda l: l["cobertura"])
        b_crit = "—" if b["critico"] is None else f"{b['critico']:g}"
        b_mapa = ("" if b["seed_mapeamento"] is None
                  else f" · mapeamento {b['seed_mapeamento']}")
        print(f"  {m}: passo {b['passo_efetivo']:.2e} · σ {b['sigma']:.3f} · "
              f"T {b['resolucao']} · n {b['tupla']} · m {b['passos_m']} · "
              f"crítico {b_crit}{b_mapa} · N {b['n_ram'] or 0}")
        print(f"      -> cobertura {b['cobertura']:.1%}, SR {b['sr']:.1%}, "
              f"abortos {b['abortos']}/{b['n']}")
        if b.get("por_celula"):
            print("      por célula: " + " · ".join(
                f"{cel} cob {v['cobertura']:.1%} SR {v['sr']:.1%}"
                for cel, v in b["por_celula"].items()))

    art = {"config": vars(a), "celula": {"na": list(nas), "ns": list(nss),
                                          "revezamento": n_cel > 1},
           "espaco": {
        "passo_efetivo": list(PASSO_EFETIVO), "sigma": list(SIGMA),
        "resolucao": list(RESOLUCAO), "tupla": list(TUPLA),
        "passos_m": list(PASSOS_M), "phi": list(PHI),
        "razao_critico": list(RAZAO_CRITICO),
        "seed_mapeamento": list(SEED_MAPEAMENTO)},
        "amostras": amostras, "pontos": linhas, "corridas": res,
        "parede_s": parede}
    Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
    Path(a.saida).write_text(json.dumps(art, indent=2, ensure_ascii=False))
    print(f"\nparede: {parede/60:.1f} min · artefato: {a.saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
