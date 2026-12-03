"""Variação do ângulo da velocidade de uma ação para a seguinte, por modelo.

Os CSVs e logs da campanha guardam só agregados por episódio (tempo, sucesso, coleta,
separação) — a ação de cada passo não é gravada. Este script REEXECUTA os episódios com
o mesmo caminho da campanha (`spec06_campanha_completa.montar_politica`, mesmo ambiente,
mesmas sementes: episódio `e` usa a semente `e`, como a run 0) e registra, para cada drone
e cada decisão, a ação `(θ/2π, v/v_max)` que a política devolveu.

Medida principal: `|Δθ|` = diferença angular absoluta entre duas ações consecutivas do
MESMO drone, com wrap em ±180° (350° → 10° conta 20°, não 340°). Uma decisão a cada
0,5 s. Como o ângulo não significa nada com o drone parado, sai também a versão só com
os pares em que as duas ações têm velocidade acima de `--v-min` (padrão 5 % de v_max).

    # modelos da grade de mapeamento + MADDPG, 2 drones, sem ruído
    uv run --group baseline python scripts/spec06_variacao_angulo.py --na 2 --ns 12,24,36 \
        --modelos maddpg wnn-map-p918=/…/runs/spec06-50M-mapeamento/p918-T32-a2s12-24-36/checkpoints/deploy \
        --episodios 100 --saida reports/spec06-variacao-angulo-a2.json

`--raiz-codigo` aponta o checkout cujo `scripts/` e `src/` serão usados (padrão: este).
`--sigma S` roda com ruído de GPS de S metros sem filtro (degrau 1) em vez do regime limpo.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def delta_angular_graus(t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """|Δθ| em graus, com wrap: entradas em fração de volta `[0, 1)`."""
    d = (np.asarray(t1, float) - np.asarray(t0, float) + 0.5) % 1.0 - 0.5
    return np.abs(d) * 360.0


def resumo(acoes_por_drone: list[np.ndarray], v_min: float) -> dict:
    """`acoes_por_drone`: uma matriz `(passos, 2)` por (episódio, drone)."""
    todos, movendo, vel = [], [], []
    for A in acoes_por_drone:
        vel.append(A[:, 1])
        if len(A) < 2:
            continue
        d = delta_angular_graus(A[:-1, 0], A[1:, 0])
        todos.append(d)
        ok = (A[:-1, 1] > v_min) & (A[1:, 1] > v_min)
        movendo.append(d[ok])
    todos = np.concatenate(todos) if todos else np.array([])
    movendo = np.concatenate(movendo) if movendo else np.array([])
    vel = np.concatenate(vel) if vel else np.array([])

    def est(x):
        if x.size == 0:
            return {"n": 0}
        return {"n": int(x.size), "media": float(x.mean()), "mediana": float(np.median(x)),
                "p90": float(np.percentile(x, 90)), "desvio": float(x.std()),
                "frac_acima_45": float((x > 45).mean()), "frac_acima_90": float((x > 90).mean())}
    return {"delta_graus": est(todos), "delta_graus_movendo": est(movendo),
            "velocidade_media": float(vel.mean()) if vel.size else float("nan"),
            "frac_parado": float((vel <= v_min).mean()) if vel.size else float("nan"),
            "decisoes": int(vel.size)}


def rodar(politica, amb, cfg, seed: int, handlers) -> list[np.ndarray]:
    """Um episódio; devolve a sequência de ações de cada drone."""
    from uavwnn.refenv import prune_logging_handlers
    random.seed(int(seed)); np.random.seed(int(seed))
    if hasattr(amb, "indice_ruido"):
        amb.indice_ruido = int(seed)
    obs, _ = amb.reset()
    prune_logging_handlers(handlers)
    seq = {a: [] for a in amb.agents}
    for _ in range(int(cfg.max_episode_length / cfg.algorithm_iteration_interval) + 2):
        acoes = {a: np.asarray(politica(obs[a]), float).ravel()[:2] for a in amb.agents}
        for a, v in acoes.items():
            seq[a].append(v)
        obs, _, term, trunc, infos = amb.step(acoes)
        if infos and "avg_reward" in next(iter(infos.values())):
            break
        if any(term.values()) or any(trunc.values()):
            break
    return [np.array(v) for v in seq.values() if v]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", nargs="+", required=True, help="`maddpg` ou `<rótulo>=<pasta do checkpoint>`")
    ap.add_argument("--na", type=int, required=True)
    ap.add_argument("--ns", default="12,24,36")
    ap.add_argument("--episodios", type=int, default=100, help="sementes 0..E-1 por célula")
    ap.add_argument("--sigma", type=float, default=0.0, help="σ do GPS em m; 0 = regime limpo")
    ap.add_argument("--v-min", type=float, default=0.05)
    ap.add_argument("--raiz-codigo", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--saida", type=Path, default=None)
    a = ap.parse_args()

    sys.path.insert(0, str(a.raiz_codigo / "scripts")); sys.path.insert(0, str(a.raiz_codigo / "src"))
    from spec06_campanha_completa import montar_politica  # noqa: E402
    from uavwnn.refenv import LAMENZA_003, make_env  # noqa: E402

    handlers = list(logging.getLogger().handlers)
    saida = {"na": a.na, "episodios": a.episodios, "sigma": a.sigma, "v_min": a.v_min,
             "intervalo_decisao_s": None, "modelos": {}}
    for spec in a.modelos:
        rot, _, caminho = spec.partition("=")
        mod = "maddpg" if rot == "maddpg" else "wnn"
        saida["modelos"][rot] = {}
        tudo = []
        for ns in (int(x) for x in a.ns.split(",")):
            cfg = LAMENZA_003(a.na, ns, phase="eval")
            saida["intervalo_decisao_s"] = float(cfg.algorithm_iteration_interval)
            arg = SimpleNamespace(modelo=mod, rotulo=rot, na=a.na, ns=ns, aproximador="ntupla_dissertacao",
                                  checkpoint=Path(caminho) if caminho else None)
            politica = montar_politica(arg, cfg)[0]
            if a.sigma > 0:
                from uavwnn.fusion import criar_ambiente_ruidoso
                from uavwnn.fusion.ruido import ConfigRuido
                amb = criar_ambiente_ruidoso(cfg, degrau=1, config_ruido=ConfigRuido(sigma_gps=a.sigma))
            else:
                amb = make_env(cfg)
            t0 = time.perf_counter()
            seqs = []
            for e in range(a.episodios):
                seqs += rodar(politica, amb, cfg, e, handlers)
            r = resumo(seqs, a.v_min)
            saida["modelos"][rot][f"a{a.na}s{ns}"] = r
            tudo += seqs
            d, m = r["delta_graus"], r["delta_graus_movendo"]
            print(f"{rot:16s} a{a.na}s{ns}: |Δθ| médio {d.get('media', float('nan')):6.1f}° (mediana {d.get('mediana', float('nan')):5.1f}°)"
                  f" · movendo {m.get('media', float('nan')):6.1f}° · >90° {100*m.get('frac_acima_90', float('nan')):4.1f} %"
                  f" · v média {r['velocidade_media']:.2f} · parado {100*r['frac_parado']:4.1f} % · {time.perf_counter()-t0:.0f} s", flush=True)
            try:
                amb.close()
            except Exception:  # pragma: no cover
                pass
        saida["modelos"][rot]["todas"] = resumo(tudo, a.v_min)
    if a.saida:
        a.saida.parent.mkdir(parents=True, exist_ok=True)
        a.saida.write_text(json.dumps(saida, indent=1, ensure_ascii=False))
        print("->", a.saida)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
