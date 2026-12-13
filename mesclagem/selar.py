"""Selar: transformar a mescla num modelo comum (pasta do Hugging Face + .gguf), quando ela cabe num.

Um .gguf é uma pilha de camadas iguais, sem portão e sem tradutor no meio. Então só dá para selar quando:
  * todos os cristais cristalizados são do modo SOBREPOR (trocam camadas da base; "adicionar" soma um caminho em
    paralelo, que não existe num modelo comum);
  * o portão de cada um ficou quase todo aberto (≥ 90% na tarefa): a camada da base foi de fato substituída;
  * todas as IAs são da mesma família e tamanho, com o mesmo tokenizador (a mesma checagem da fusão direta).
Aí a pilha vira peças da fusão direta (fusao.py), que acha de novo a rotação exata de cada junção e grava o modelo.
A parte curva dos tradutores (a rede pequena) não cabe nos pesos; a fusão mede de novo e mostra quanto custou.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from .pilha import Pilha  # noqa: E402


def pecas_do_selo(pilha: Pilha, n_base: int, portao_minimo: float = 0.9):
    """(peças, problemas). Sem problemas = dá para selar."""
    import fusao
    ativos = sorted(pilha.cristalizados(), key=lambda c: c.na)
    prob = []
    if not ativos:
        prob.append("nenhum cristal cristalizado: a mescla é igual à base")
    for c in ativos:
        if c.modo != "sobrepor":
            prob.append(f"{c.id} ({c.nome}) é do modo 'adicionar': soma um caminho paralelo, que um .gguf comum não tem. "
                        "Ele só roda pelo Costureiro (ou vire um MoE com o moe.py, se for da mesma família).")
            continue
        g = (c.medidas.get("portao_medio") or {}).get(c.medidas.get("tarefa", c.tarefa))
        if g is None or g < portao_minimo:
            prob.append(f"{c.id}: o portão ficou em {100 * (g or 0):.0f}% (precisa ≥ {100 * portao_minimo:.0f}%); "
                        "a base ainda faz parte do trabalho nessas camadas")
    if prob:
        return [], prob
    pode, motivo = fusao.checar([pilha.base] + [c.origem for c in ativos])
    if not pode:
        return [], [f"as IAs não cabem num modelo só: {motivo}"]
    pecas, l = [], 0
    for c in ativos:
        if c.na > l:
            pecas.append(fusao.Peca(pilha.base, l, c.na - 1))
        pecas.append(fusao.Peca(c.origem, c.de, c.ate))
        l = c.fim_na_base + 1
    if l < n_base:
        pecas.append(fusao.Peca(pilha.base, l, n_base - 1))
    return pecas, []


def selar(pilha: Pilha, textos: list[str], gguf: str | None = "q8_0", lmstudio: bool = False, log=print,
          progresso=lambda f, t: None) -> dict:
    import fusao
    n_base = fusao._cfg_texto(fusao._cfg(pilha.base))["num_hidden_layers"]
    pecas, prob = pecas_do_selo(pilha, n_base)
    if prob:
        raise ValueError("não dá para selar esta mescla:\n  - " + "\n  - ".join(prob))
    log("peças: " + " + ".join(f"{Path(p.modelo).name}:{p.inicio}-{p.fim}" for p in pecas))
    pasta = Path(getattr(pilha, "_pasta", pilha.pasta)) / "selo"
    return fusao.fundir_completo(pecas, pasta, textos, pilha.nome, log=log, progresso=progresso, gguf=gguf,
                                 lmstudio=lmstudio)
