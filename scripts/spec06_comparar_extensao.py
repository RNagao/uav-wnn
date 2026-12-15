"""Compara a extensão T 48/64 da grade `mapeamento` (Na 2) com os pontos T 16/32.

Lê o progresso da grade (uma linha por corrida), agrega as 3 sementes de treino por
ponto — SR médio, SR mínimo, CT médio, cobertura, abortos — e escreve:

  * `reports/spec06-extensao-T48-64.md`: comparação por T, top 10 geral, efeito
    pareado de T (mesmos σ, n, m, φ e semente do mapeamento) e os pontos novos que
    superam o p918;
  * `reports/spec06-extensao-T48-64-selecao.json`: até `--max` pontos novos (ids
    ≥ 1080) melhores que o p918, para o treino de 50 M.

Critério, o mesmo que escolheu os 5 modelos de 2026-11-28: SR médio nas 3
sementes; empate → menor CT. "Melhor que o p918" = SR médio maior que o do ponto
918 na grade, ou igual com CT menor, e nenhum aborto nas 3 sementes.

    uv run python scripts/spec06_comparar_extensao.py
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec06_busca import PHI, grade  # noqa: E402

RAIZ = Path("/home/rnagao/mestrado/fusao")
EIXOS = ("sigma", "resolucao", "tupla", "passos_m", "idx_critico", "seed_mapeamento")
REF = 918
PRIMEIRO_NOVO = 1080


def chave(r: dict) -> tuple:
    return tuple(r[k] for k in EIXOS)


def agrega(progresso: Path, b_sweep: int) -> dict[int, dict]:
    pontos = grade("mapeamento")
    por_chave = {chave(p): p for p in pontos}
    corridas: dict[tuple, dict] = {}
    for linha in progresso.read_text().splitlines():
        if not linha.strip():
            continue
        try:
            r = json.loads(linha)
        except json.JSONDecodeError:
            continue
        if r.get("b_sweep") != b_sweep or "seed_mapeamento" not in r:
            continue
        k = chave(r)
        if k in por_chave:
            corridas[(k, r["seed_train"])] = r          # vale a última
    grupos = collections.defaultdict(list)
    for (k, _), r in corridas.items():
        grupos[k].append(r)
    fora = {}
    for k, g in grupos.items():
        p = por_chave[k]
        cel = collections.defaultdict(list)
        for x in g:
            for c, v in (x.get("por_celula") or {}).items():
                cel[c].append(v["sr"])
        fora[p["id"]] = {
            "id": p["id"], **{e: p[e] for e in EIXOS}, "phi": PHI[p["idx_critico"]],
            "passo_efetivo": p["passo_efetivo"], "n_sementes": len(g),
            "sr": st.mean(x["sr"] for x in g), "sr_min": min(x["sr"] for x in g),
            "ct": st.mean(x["ct_cens"] for x in g),
            "cobertura": st.mean(x["cobertura"] for x in g),
            "abortos": sum(x["abortou"] is not None for x in g),
            "sr_celulas": {c: st.mean(v) for c, v in sorted(cel.items())},
        }
    return fora


def melhor_que(p: dict, ref: dict) -> bool:
    if p["abortos"] or p["n_sementes"] < 3:
        return False
    return p["sr"] > ref["sr"] or (p["sr"] == ref["sr"] and p["ct"] < ref["ct"])


def linha_md(p: dict) -> str:
    cel = " / ".join(f"{v:.0%}" for v in p["sr_celulas"].values())
    return (f"| {p['id']} | {p['resolucao']} | {p['sigma']:.2f} | {p['tupla']} | {p['passos_m']} | "
            f"{p['phi']:.2f} | {p['seed_mapeamento']} | {p['sr']:.1%} | {p['sr_min']:.1%} | "
            f"{p['ct']:.1f} | {p['cobertura']:.1%} | {p['abortos']}/{p['n_sementes']} | {cel} |")


CAB = ("| id | T | σ | n | m | φ | mapeamento | SR | SR mín | CT s | cobertura | abortos | SR s12/s24/s36 |\n"
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--progresso", type=Path,
                    default=RAIZ / "reports/spec06-busca-mapeamento-a2s12-24-36.progresso.jsonl")
    ap.add_argument("--b-sweep", type=int, default=500_000)
    ap.add_argument("--max", type=int, default=3)
    ap.add_argument("--saida", type=Path, default=RAIZ / "reports/spec06-extensao-T48-64.md")
    a = ap.parse_args()

    pts = agrega(a.progresso, a.b_sweep)
    completos = {i: p for i, p in pts.items() if p["n_sementes"] == 3}
    total = len(grade("mapeamento"))
    ref = completos[REF]
    ordem = lambda p: (-p["sr"], p["ct"])  # noqa: E731

    md = [f"# Extensão T 48/64 da grade `mapeamento` (Na 2) × pontos T 16/32\n",
          f"Pontos completos (3 sementes): {len(completos)} de {total}. Orçamento "
          f"{a.b_sweep:,} passos por corrida. Critério: SR médio nas 3 sementes; empate → menor CT.\n",
          f"**Referência p918** (T {ref['resolucao']}): SR {ref['sr']:.1%}, CT {ref['ct']:.1f} s, "
          f"cobertura {ref['cobertura']:.1%}.\n",
          "## Por resolução T\n",
          "| T | pontos | SR médio | SR do melhor | pontos com SR ≥ 95 % | pontos melhores que o p918 |",
          "|---|---|---|---|---|---|"]
    for T in sorted({p["resolucao"] for p in completos.values()}):
        g = [p for p in completos.values() if p["resolucao"] == T]
        md.append(f"| {T} | {len(g)} | {st.mean(p['sr'] for p in g):.1%} | "
                  f"{max(p['sr'] for p in g):.1%} | {sum(p['sr'] >= .95 for p in g)} | "
                  f"{sum(melhor_que(p, ref) for p in g)} |")

    md += ["\n## Top 10 da grade inteira\n", CAB]
    md += [linha_md(p) for p in sorted(completos.values(), key=ordem)[:10]]

    # Efeito pareado de T: mesma config e mesma semente do mapeamento, só T muda.
    por_cfg = collections.defaultdict(dict)
    for p in completos.values():
        k = (p["sigma"], p["tupla"], p["passos_m"], p["idx_critico"], p["seed_mapeamento"])
        por_cfg[k][p["resolucao"]] = p["sr"]
    md += ["\n## Efeito pareado de T (mesmos σ, n, m, φ e mapeamento)\n",
           "| comparação | pares | ΔSR médio | ΔSR mediano | pares em que o T novo vence |",
           "|---|---|---|---|---|"]
    for novo in (48, 64):
        for velho in (16, 32):
            d = [v[novo] - v[velho] for v in por_cfg.values() if novo in v and velho in v]
            if d:
                md.append(f"| T {novo} − T {velho} | {len(d)} | {st.mean(d):+.1%} | "
                          f"{st.median(d):+.1%} | {sum(x > 0 for x in d)} ({sum(x > 0 for x in d) / len(d):.0%}) |")

    novos = sorted((p for p in completos.values()
                    if p["id"] >= PRIMEIRO_NOVO and melhor_que(p, ref)), key=ordem)
    sel = novos[:a.max]
    md += [f"\n## Pontos novos melhores que o p918 ({len(novos)})\n"]
    if novos:
        md += [CAB] + [linha_md(p) for p in novos[:15]]
        md.append(f"\n**Selecionados para 50 M** (até {a.max}): "
                  + ", ".join(f"p{p['id']} (T {p['resolucao']}, SR {p['sr']:.1%})" for p in sel) + ".")
    else:
        md.append("Nenhum ponto novo supera o p918 pelo critério; nenhum treino de 50 M a lançar.")
    if len(completos) < total:
        md.append(f"\n> A grade não está completa: {total - len(completos)} pontos sem as 3 sementes.")

    a.saida.write_text("\n".join(md) + "\n")
    sel_json = a.saida.with_name(a.saida.stem + "-selecao.json")
    sel_json.write_text(json.dumps({"referencia": ref, "completos": len(completos), "total": total,
                                    "selecionados": sel}, indent=2, ensure_ascii=False))
    print(f"{len(completos)}/{total} pontos completos · {len(novos)} novos melhores que o p918 · "
          f"selecionados: {[p['id'] for p in sel]} · relatório {a.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
