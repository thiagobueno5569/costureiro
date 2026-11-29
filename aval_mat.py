"""Mede um modelo de raciocínio em matemática: AIME 2025, AIME 2026, MATH-500 e EDOs/EDPs (conferidas pelo SymPy).

Cada problema é resolvido `--amostras` vezes (temperatura 0.6, como recomendam os modelos de raciocínio) e a nota
é a média de acertos. As respostas ficam todas no .json, para conferir e para comparar modelos item a item.

    python aval_mat.py --modelo Qwen/Qwen3.6-35B-A3B --rotulo original --saida resultados/poda/original
    python aval_mat.py --juntar resultados/poda/*.json --saida resultados/poda/RESULTADO
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import dados_mat
import professor_mat

PROVAS = {"aime_2025": None, "aime_2026": None, "math500": None, "edp": 100}


def avaliar(modelo: str, rotulo: str, provas: list[str], amostras: int = 4, max_novos: int = 16384,
            motor: str = "vllm", n_math500: int | None = None, amostras_aime: int | None = None, log=print) -> dict:
    M = professor_mat.motor(modelo, motor, max_len=max_novos + 2048) if motor == "vllm" else professor_mat.motor(modelo, motor)
    res = {"modelo": modelo, "rotulo": rotulo, "amostras": amostras, "max_novos": max_novos, "provas": {}, "itens": {}}
    for prova in provas:
        n = n_math500 if prova == "math500" else PROVAS.get(prova)
        itens = dados_mat.teste(prova, n)
        t0 = time.time()
        k = (amostras_aime or amostras) if prova.startswith("aime") else amostras   # 30 questões: mais tentativas
        outs = M.gerar([dados_mat.prompt(it) for it in itens], k, max_novos, 0.6, semente=0)
        det, soma = [], 0.0
        for it, cands in zip(itens, outs):
            ok = [bool(c) and dados_mat.conferir(it, c) for c in cands]
            soma += sum(ok) / len(ok)
            det.append({"id": it["id"], "acertos": sum(ok), "de": len(ok), "cortadas": sum(1 for c in cands if not c),
                        "respostas": [dados_mat.resposta_final(c)[-600:] for c in cands]})
        res["provas"][prova] = {"nota": soma / len(itens), "n": len(itens), "minutos": (time.time() - t0) / 60}
        res["itens"][prova] = det
        log(f"  {rotulo} · {prova}: {100 * soma / len(itens):.1f}% ({len(itens)} problemas × {k})")
    return res


def comparar(a: dict, b: dict) -> dict:
    """Diferença de nota (b − a, em pontos) em cada prova, só nas questões que os dois fizeram."""
    out = {}
    for prova, det_b in b.get("itens", {}).items():
        da = {x["id"]: x["acertos"] / x["de"] for x in a.get("itens", {}).get(prova, [])}
        comuns = [x for x in det_b if x["id"] in da]
        if comuns:
            out[prova] = 100 * (sum(x["acertos"] / x["de"] for x in comuns) - sum(da[x["id"]] for x in comuns)) / len(comuns)
    return out


def tabela(resultados: list[dict]) -> str:
    provas = [p for p in PROVAS if any(p in r["provas"] for r in resultados)]
    nomes = {"aime_2025": "AIME 2025", "aime_2026": "AIME 2026", "math500": "MATH-500", "edp": "EDOs/EDPs"}
    L = ["| modelo | " + " | ".join(nomes[p] for p in provas) + " |", "|---|" + "---|" * len(provas)]
    for r in resultados:
        cel = [f"{100 * r['provas'][p]['nota']:.1f}% (n={r['provas'][p]['n']})" if p in r["provas"] else "—" for p in provas]
        L.append(f"| {r['rotulo']} | " + " | ".join(cel) + " |")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo")
    ap.add_argument("--rotulo")
    ap.add_argument("--provas", nargs="+", default=list(PROVAS))
    ap.add_argument("--amostras", type=int, default=4)
    ap.add_argument("--amostras-aime", type=int, default=None)
    ap.add_argument("--max-novos", type=int, default=16384)
    ap.add_argument("--n-math500", type=int, default=None)
    ap.add_argument("--motor", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--juntar", nargs="+")
    ap.add_argument("--saida", required=True)
    a = ap.parse_args(argv)
    saida = Path(a.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    if a.juntar:
        rs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in a.juntar]
        md = ("# Poda com reabilitação · matemática\n\n" + tabela(rs) +
              "\n\nMédia de acertos em `amostras` tentativas por problema (temperatura 0.6). EDOs/EDPs conferidas "
              "pelo SymPy (a resposta é substituída na equação e nas condições).\n")
        saida.with_suffix(".md").write_text(md, encoding="utf-8")
        print(md)
        return
    r = avaliar(a.modelo, a.rotulo or Path(a.modelo).name, a.provas, a.amostras, a.max_novos, a.motor, a.n_math500,
                a.amostras_aime)
    saida.with_suffix(".json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    print(tabela([r]))


if __name__ == "__main__":
    main()
