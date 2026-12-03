"""Avalia o checkpoint `final` de uma corrida de 50 M no banco de TESTE, sem promover.

O `metrica_test` que o treinador grava é do checkpoint `melhor` (fix 539b61e); a
convenção do projeto é que vale o `final`. O `spec06_exportar_deploy.py --promover`
faz esta avaliação, mas também instala o modelo em `models/` e recusa corridas que
pararam por platô antes de 50 M. Este script faz só a avaliação — as mesmas
funções, as mesmas 100 sementes de teste por Ns — e grava o resultado num JSON à
parte, sem tocar na corrida nem em `models/`.

    uv run python scripts/spec06_avaliar_final.py runs/spec06-50M-mapeamento/p906-T32-a2s12-24-36
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec06_treino_multiagente import _cfgs, _ctx, avaliar_celulas, construir  # noqa: E402

from uavwnn.campanha import carregar_bancos  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corrida", type=Path)
    ap.add_argument("--checkpoint", default="final")
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--saida", type=Path, required=True)
    a = ap.parse_args()

    proc = json.loads((a.corrida / "procedencia.json").read_text())
    c = proc["config"]
    na = int(c["na"])
    nss = tuple(c["ns"]) if isinstance(c["ns"], list) else (int(c["ns"]),)
    ck = a.corrida / "checkpoints" / a.checkpoint
    celulas, test = {}, {}
    for ns in nss:
        cfg_tr, cfg_av = _cfgs(c.get("replica", "1b"), na, ns)
        celulas[ns] = {"cfg_tr": cfg_tr, "cfg_av": cfg_av, "ctx_av": _ctx(cfg_av)}
        test[ns] = carregar_bancos(na, ns).test.sementes[:a.n_test]
    # `retomar` carrega ator, crítico e termômetro do checkpoint — o mapeamento das
    # tuplas vem do arquivo, não da semente, então o `seed=0` padrão não interfere.
    modelo, termo, _ = construir(celulas[nss[0]]["cfg_tr"], na, t_res=int(c["T"]),
                                 retomar=ck)
    m = avaliar_celulas(celulas, modelo, termo, test)
    out = {"corrida": str(a.corrida), "checkpoint": a.checkpoint,
           "passos": proc["passos"], "config": c, "metrica_test": m}
    a.saida.parent.mkdir(parents=True, exist_ok=True)
    a.saida.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"{a.corrida.name} [{a.checkpoint}] SR {m['sr']:.1%} · CT {m['ct_cens']:.1f} s · "
          f"cob {m['cobertura']:.1%}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
