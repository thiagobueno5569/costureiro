"""Teste do conferente de EDOs/EDPs (edp.py): certas passam (em qualquer forma), erradas não."""
import random
from collections import Counter

import sympy as sp

import edp

probs = edp.problemas(300, semente=1)
tipos = Counter(p["tipo"] for p in probs)
print("tipos:", dict(tipos))
assert len(tipos) == 6
rng = random.Random(0)
certas = erradas = latex = 0
for p in probs:
    ref = sp.sympify(p["ref"], locals=edp._LOCAIS)
    nome = f"{p['var']}({','.join(p['args'])})"
    # 1. a solução certa passa, mesmo escrita de outro jeito
    assert edp.conferir(p, f"... so \\boxed{{{nome} = {p['ref']}}}"), (p["enunciado"], p["ref"])
    assert edp.conferir(p, f"\\boxed{{{sp.sstr(sp.expand(ref))}}}"), ("expandida", p["ref"])
    if p["tipo"] in ("calor", "onda", "edo1"):
        ltx = sp.latex(ref)
        if edp.conferir(p, f"\\boxed{{{ltx}}}"):
            latex += 1
    certas += 1
    # 2. respostas erradas não passam
    for errada in (ref + 1, ref * 2, ref.subs(edp.x, edp.x + 1), sp.Integer(0)):
        if sp.simplify(errada - ref) == 0:
            continue
        assert not edp.conferir(p, f"\\boxed{{{sp.sstr(errada)}}}"), (p["enunciado"], sp.sstr(errada))
        erradas += 1
    # 3. sem caixa, ou lixo, não passa
    assert not edp.conferir(p, p["ref"])
    assert not edp.conferir(p, "\\boxed{não sei}")
print(f"{certas} soluções certas aceitas (também expandidas); {erradas} erradas rejeitadas; "
      f"{latex} aceitas escritas em LaTeX")
print("exemplo:", probs[0]["prompt"])
print("OK")
