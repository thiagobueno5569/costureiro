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
INSTRUCAO_PT = ("Resolva o problema passo a passo, explicando o raciocínio em português, e coloque a resposta final "
                "dentro de \\boxed{}.")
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
        return item["prompt"] + ("\nExplique o raciocínio em português." if item.get("pt") else "")
    return f"{item['enunciado']}\n\n{INSTRUCAO_PT if item.get('pt') else INSTRUCAO}"


# ------------------------------------------------------------------------------------------------ soluções prontas
def _taxa(v) -> float | None:
    """'5/32', 0.15 ou 'n/a' → fração de acerto (ou None)."""
    try:
        if isinstance(v, str) and "/" in v:
            a, b = v.split("/")
            return int(a) / int(b)
        return float(v)
    except (TypeError, ValueError):
        return None


def _como_qwen(texto: str) -> str | None:
    """Solução com raciocínio → '<raciocínio></think>\n\n<resposta final>' (o template do aluno já abre o <think>).
    Sem </think> ou sem \\boxed na parte final, descarta."""
    t = texto.strip()
    if t.startswith("<think>"):
        t = t[len("<think>"):].lstrip("\n")
    if "</think>" not in t:
        return None
    raciocinio, final = t.split("</think>", 1)
    if edp.ultima_caixa(final) is None:
        return None
    return raciocinio.strip() + "\n</think>\n\n" + final.strip()


def prontas_openmath(n: int, frac_dificeis: float = 0.5, semente: int = 0, log=print) -> tuple[list[dict], list[dict]]:
    """OpenMathReasoning (cot): soluções longas já escritas (DeepSeek-R1/QwQ-32B), só com resposta do fórum.
    Devolve (soluções prontas, problemas difíceis para o professor refazer)."""
    from datasets import load_dataset
    ds = load_dataset("nvidia/OpenMathReasoning", split="cot", streaming=True)
    rng = random.Random(semente)
    vistos, faceis, dificeis = set(), [], []
    alvo_dif = int(n * frac_dificeis)
    for r in ds:
        if r.get("problem_type") != "has_answer_extracted" or r.get("inference_mode", "cot") != "cot":
            continue
        prob = r["problem"]
        if prob in vistos:
            continue
        sol = _como_qwen(r.get("generated_solution") or "")
        item = {"id": f"omr-{len(vistos)}", "fonte": "openmath", "enunciado": prob, "gabarito": r["expected_answer"]}
        if sol is None or not conferir(item, sol):
            continue
        vistos.add(prob)
        taxa = _taxa(r.get("pass_rate_72b_tir"))
        item["taxa_72b"] = taxa
        item["solucao"] = sol
        (dificeis if taxa is not None and taxa <= 0.25 else faceis).append(item)
        if len(faceis) >= n - alvo_dif and len(dificeis) >= alvo_dif:
            break
        if len(vistos) > 40 * n:                              # não varre o conjunto inteiro (3,2 milhões)
            break
    rng.shuffle(faceis)
    rng.shuffle(dificeis)
    log(f"  OpenMathReasoning: {len(faceis)} médios/fáceis e {len(dificeis)} difíceis (o 72B acerta ≤ 25%) conferidos")
    return faceis[: n - alvo_dif] + dificeis[:alvo_dif], dificeis[alvo_dif:]


def prontas_nemotron(n: int, semente: int = 0, log=print) -> list[dict]:
    """Nemotron-Math-v2 (gpt-oss-120b, raciocínio 'high', sem ferramenta), já filtrado pelo gabarito; confiro de novo."""
    from datasets import load_dataset
    ds = load_dataset("nvidia/Nemotron-Math-v2", split="high_part00", streaming=True)
    vistos, out = set(), []
    for r in ds:
        if r.get("tools") or r.get("changed_answer_to_majority"):
            continue
        prob = r.get("problem")
        if not prob or prob in vistos:
            continue
        msgs = r.get("messages") or []
        resp = next((m for m in msgs if m.get("role") == "assistant"), None)
        if resp is None:
            continue
        pensamento = resp.get("reasoning_content") or resp.get("thinking") or ""
        texto = resp.get("content") or ""
        if pensamento and "</think>" not in texto:
            texto = f"<think>\n{pensamento}\n</think>\n\n{texto}"
        sol = _como_qwen(texto)
        item = {"id": f"nmv2-{len(vistos)}", "fonte": "nemotron", "enunciado": prob, "gabarito": r["expected_answer"]}
        vistos.add(prob)
        if sol is None or not conferir(item, sol):
            continue
        item["solucao"] = sol
        out.append(item)
        if len(out) >= n or len(vistos) > 20 * n:
            break
    log(f"  Nemotron-Math-v2: {len(out)} soluções conferidas")
    return out


# ------------------------------------------------------------------------------------------------ descontaminação
def _palavras(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def descontaminar(itens: list[dict], provas=("aime_2025", "aime_2026", "math500"), n: int = 13, log=print) -> list[dict]:
    """Tira do treino qualquer problema que divida um trecho de n palavras (ou o texto inteiro, se curto) com as provas."""
    grams, inteiros = set(), set()
    for pr in provas:
        try:
            for it in teste(pr):
                w = _palavras(it["enunciado"])
                inteiros.add(" ".join(w))
                grams |= {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}
        except Exception as e:  # noqa: BLE001
            log(f"  descontaminação: não consegui carregar {pr} ({type(e).__name__}); sigo sem ela")
    limpos, fora = [], 0
    for it in itens:
        w = _palavras(it.get("enunciado", ""))
        if " ".join(w) in inteiros or any(" ".join(w[i:i + n]) in grams for i in range(max(0, len(w) - n + 1))):
            fora += 1
            continue
        limpos.append(it)
    log(f"  descontaminação: {fora} problemas parecidos com as provas saíram do treino")
    return limpos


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
