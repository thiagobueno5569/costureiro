"""Problemas de matemática com gabarito, para os professores resolverem (treino) e para medir (teste).

Treino (nunca entra nada das provas): GSM8K train, MATH train (as 7 matérias), AIME de 1983 a 2024,
NuminaMath-1.5 (só os com resposta conferível) e EDOs/EDPs geradas (edp.py).
Teste: AIME 2025, AIME 2026, MATH-500 e EDOs/EDPs geradas com outra semente.

Conferência: math-verify (entende frações, raízes, LaTeX) na última \\boxed{}; EDOs/EDPs pelo SymPy.
"""
from __future__ import annotations

import random
import re

import edp

INSTRUCAO = "Please reason step by step, and put your final answer within \\boxed{}."
MATERIAS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus"]


def _ds(repo: str, config: str | None = None, split: str = "train"):
    from datasets import load_dataset
    return load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)


def _caixa_da_solucao(sol: str) -> str | None:
    return edp.ultima_caixa(sol)


def treino(n_gsm8k: int = 2000, n_math: int = 3000, n_aime: int = 900, n_numina: int = 2000, n_edp: int = 1500,
           semente: int = 0, log=print) -> list[dict]:
    rng = random.Random(semente)
    itens = []

    def add(fonte, lista, n):
        rng.shuffle(lista)
        lista = lista[:n]
        itens.extend(lista)
        log(f"  {fonte}: {len(lista)} problemas")

    fontes = {
        "gsm8k": lambda: [{"id": f"gsm8k-{i}", "fonte": "gsm8k", "enunciado": r["question"],
                           "gabarito": r["answer"].split("####")[-1].strip().replace(",", "")}
                          for i, r in enumerate(_ds("openai/gsm8k", "main"))],
        "math": lambda: [{"id": f"math-{m}-{i}", "fonte": "math", "enunciado": r["problem"],
                          "gabarito": _caixa_da_solucao(r["solution"]), "nivel": r.get("level")}
                         for m in MATERIAS for i, r in enumerate(_ds("EleutherAI/hendrycks_math", m))],
        "aime": lambda: [{"id": f"aime-{i}", "fonte": "aime_antigo", "enunciado": r.get("Question") or r.get("problem"),
                          "gabarito": str(r.get("Answer") or r.get("answer"))}
                         for i, r in enumerate(_ds("gneubig/aime-1983-2024"))
                         if int(r.get("Year", 0) or 0) <= 2024],
        "numina": lambda: [{"id": f"numina-{i}", "fonte": "numina", "enunciado": r["problem"], "gabarito": r["answer"]}
                           for i, r in enumerate(_ds("AI-MO/NuminaMath-1.5"))
                           if r.get("answer") and str(r["answer"]).strip().lower() not in ("", "proof", "notfound")
                           and r.get("source") not in ("synthetic_math",) and len(str(r["answer"])) < 40],
    }
    pedidos = {"gsm8k": n_gsm8k, "math": n_math, "aime": n_aime, "numina": n_numina}
    for nome, f in fontes.items():
        if not pedidos[nome]:
            continue
        try:
            lista = [x for x in f() if x["enunciado"] and x["gabarito"]]
            add(nome, lista, pedidos[nome])
        except Exception as e:  # noqa: BLE001 — uma fonte fora do ar não derruba as outras
            log(f"  {nome}: não consegui carregar ({type(e).__name__}: {str(e)[:120]}); sigo sem ela")
    if n_edp:
        ps = edp.problemas(n_edp, semente=semente + 1)
        for p in ps:
            p.update({"fonte": "edp", "enunciado": p["enunciado"]})
        itens.extend(ps)
        log(f"  edp: {len(ps)} problemas")
    return itens


def teste(nome: str, n: int | None = None, semente: int = 12345) -> list[dict]:
    if nome in ("aime_2025", "aime_2026"):
        return [{"id": f"{nome}-{r['problem_idx']}", "fonte": nome, "enunciado": r["problem"], "gabarito": str(r["answer"])}
                for r in _ds(f"MathArena/{nome}")][:n]
    if nome == "math500":
        return [{"id": f"math500-{i}", "fonte": "math500", "enunciado": r["problem"], "gabarito": r["answer"]}
                for i, r in enumerate(_ds("HuggingFaceH4/MATH-500", split="test"))][:n]
    if nome == "edp":
        ps = edp.problemas(n or 100, semente=semente)             # semente diferente da do treino
        for p in ps:
            p["fonte"] = "edp"
        return ps
    raise ValueError(nome)


def prompt(item: dict) -> str:
    """O texto que vai para o modelo (em formato de conversa, como usuário)."""
    if item.get("fonte") == "edp":
        return item["prompt"]
    return f"{item['enunciado']}\n\n{INSTRUCAO}"


def resposta_final(texto: str) -> str:
    """Parte depois do raciocínio (</think>), se houver."""
    return texto.split("</think>")[-1]


def conferir(item: dict, texto: str) -> bool:
    final = resposta_final(texto)
    if item.get("fonte") == "edp":
        return edp.conferir(item, final)
    caixa = edp.ultima_caixa(final)
    if caixa is None:
        return False
    gab = str(item["gabarito"]).strip()
    try:
        from math_verify import parse, verify
        g = parse(f"${gab}$")
        r = parse(f"$\\boxed{{{caixa}}}$")
        if g and r and verify(g, r):
            return True
    except Exception:  # noqa: BLE001
        pass
    norm = lambda s: re.sub(r"\s+|\\!|\\,|\$|\\text\{[^}]*\}|^\\left|\\right$", "", s).rstrip(".")
    return norm(caixa) == norm(gab)
