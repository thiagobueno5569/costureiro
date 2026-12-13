"""Onde cada IA é boa em cada tarefa, e quais cristais valem a pena tentar.

Usa a mesma medida do passo ① do Costureiro: a importância da camada ℓ para a tarefa a é quanto o erro sobe
quando ℓ é desligada. Para sugerir um cristal, procuramos em cada doadora a janela de camadas que mais importa
para a tarefa ALVO e menos para as outras (o "especialista" daquela IA), e a encaixamos na base na mesma
profundidade relativa — que é onde, pelos resultados do Costureiro, a rotação entre IAs funciona melhor.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nucleo  # noqa: E402

from .pilha import Pilha  # noqa: E402


def medir(pilha: Pilha, doadoras: list[str], n_trechos: int = 10, max_tok: int = 128, log=print) -> dict:
    modelos = [pilha.base] + [d for d in doadoras if d != pilha.base]
    return nucleo.analisar(modelos, pilha.tarefas, n_trechos=n_trechos, max_tok=max_tok, log=log)


def _relativa(imp: dict, tarefa: str) -> list[float]:
    alvo = imp[tarefa]
    outras = [v for k, v in imp.items() if k != tarefa]
    if not outras:
        return list(alvo)
    return [a - sum(o[i] for o in outras) / len(outras) for i, a in enumerate(alvo)]


def sugerir(mapa: dict, base: str, tarefa: str, fracao: float = 0.2, maximo: int = 3) -> list[dict]:
    """Sugestões de cristais para `tarefa`, da mais promissora para a menos."""
    if tarefa not in mapa["assuntos"]:
        raise ValueError(f"o mapa não tem a tarefa '{tarefa}' ({', '.join(mapa['assuntos'])})")
    nb = mapa["modelos"][base]["camadas"]
    bpc_base = mapa["modelos"][base]["bpc"][tarefa]
    out = []
    for nome, info in mapa["modelos"].items():
        if nome == base:
            continue
        n = info["camadas"]
        rel = _relativa(info["importancia"], tarefa)
        w = max(2, round(fracao * n))
        # o começo (tokenizer) e o fim (vocabulário) não se traduzem bem entre IAs: ficamos entre 15% e 90%
        ini, fim = max(1, int(0.15 * n)), min(n - w, int(0.9 * n) - w + 1)
        if fim < ini:
            ini, fim = 0, n - w
        melhor = max(range(ini, fim + 1), key=lambda s: sum(rel[s:s + w]))
        na = min(nb - 1, max(1, round(melhor / n * nb)))
        vantagem = bpc_base - info["bpc"][tarefa]
        out.append({
            "origem": nome, "de": melhor, "ate": melhor + w - 1, "na": na, "modo": "adicionar", "tarefa": tarefa,
            "forca": sum(rel[melhor:melhor + w]),
            "vantagem_bpc": vantagem,
            "motivo": (f"camadas {melhor}–{melhor + w - 1} de {Path(nome).name} são as que mais pesam em {tarefa} "
                       f"e menos nas outras tarefas; a IA inteira faz {info['bpc'][tarefa]:.3f} bits/caractere "
                       f"contra {bpc_base:.3f} da base ({'melhor' if vantagem > 0 else 'pior'})"),
        })
    out.sort(key=lambda s: (s["vantagem_bpc"] > 0, s["forca"]), reverse=True)
    return out[:maximo]
