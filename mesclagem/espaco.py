"""Tradutor universal: um espaço comum onde todas as IAs se encontram.

Em vez de treinar um tradutor para cada PAR de IAs, cada IA ganha uma entrada e uma saída para um espaço
comum de k dimensões (o "atlas"). Para levar o pensamento da IA A (camada la) para a IA B (camada lb):

    z = ((x − μ_A) / s_A) · E_A          (entra no espaço comum; E_A tem colunas ortonormais)
    y = z · E_Bᵀ · s_B + μ_B             (sai na base de B)

    ⇒  W = E_A · E_Bᵀ · (s_B / s_A)      é a mudança de base direta A → B, sem nunca ter visto A e B juntas.

Como o atlas é construído — Procrustes generalizado (Gower, 1975):
  1. Todas as IAs leem os mesmos textos de calibração. Comparamos posições pelos CARACTERES (âncoras no fim
     das palavras), então tokenizers diferentes não atrapalham.
  2. Para cada profundidade relativa p (0%, 5%, …, 100%), pegamos o pensamento de cada IA na camada mais
     próxima de p, centralizamos e normalizamos.
  3. Alternamos: cada IA gira (SVD) até o consenso Z; o consenso vira a média das IAs giradas.
  4. Cada camada de cada IA ganha o seu E (d × k) contra o consenso da profundidade mais próxima.

Uma IA nova entra depois sem refazer nada: ela lê os mesmos textos (guardados no atlas) e gira até o Z fixo.
É o "espaço comum" que estava nos próximos passos do Costureiro.

O atlas é só a parte linear (uma rotação por camada). Ele serve de PONTO DE PARTIDA: os tradutores de cada
cristal começam dele e depois aprendem a parte curva no treino.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parent.parent
PASTA = RAIZ / "espaco_comum"
PROFUNDIDADES = [i / 20 for i in range(21)]


def _slug(nome: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", nome.strip("/"))


# ============================================================================ matemática (sem modelos)

def normalizar(x: torch.Tensor):
    """Centraliza e divide pela norma média: devolve (x', μ, s)."""
    x = x.double()
    mu = x.mean(0)
    xc = x - mu
    s = float(xc.pow(2).sum(1).mean().sqrt()) or 1.0
    return xc / s, mu.float(), s


def girar_para(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """E (d × k), colunas ortonormais, que minimiza ‖x·E − z‖ (Procrustes com dimensões diferentes)."""
    U, _, Vh = torch.linalg.svd(x.double().T @ z.double(), full_matrices=False)
    return U @ Vh


def r2(pred: torch.Tensor, alvo: torch.Tensor) -> float:
    ac = alvo - alvo.mean(0)
    return float(1 - (pred - alvo).pow(2).sum() / ac.pow(2).sum().clamp(min=1e-12))


def procrustes_generalizado(xs: list[torch.Tensor], k: int, iteracoes: int = 12):
    """xs: lista de (N × d_i) já normalizados (mesmas N posições). Devolve (Z, [E_i], [R²_i])."""
    if k > min(x.shape[1] for x in xs):
        raise ValueError(f"k={k} é maior que a menor dimensão ({min(x.shape[1] for x in xs)})")
    x0 = xs[0].double()
    _, _, Vh = torch.linalg.svd(x0, full_matrices=False)          # começa pelas k direções principais da 1ª IA
    Z = x0 @ Vh[:k].T
    Es = []
    for _ in range(iteracoes):
        Es = [girar_para(x, Z) for x in xs]
        Z = torch.stack([x.double() @ E for x, E in zip(xs, Es)]).mean(0)
    return Z, Es, [r2(x.double() @ E, Z) for x, E in zip(xs, Es)]


def mudanca_de_base(ea: dict, eb: dict):
    """(W, μ_A, μ_B) para um Tradutor A→B a partir das entradas das duas IAs no espaço comum."""
    W = ea["E"].double() @ eb["E"].double().T * (eb["s"] / ea["s"])
    return W.float(), ea["mu"].float(), eb["mu"].float()


# ============================================================================ âncoras por caractere

def ancoras(texto: str, max_ancoras: int = 160) -> list[int]:
    """Posições (fim de palavra) onde todas as IAs são comparadas."""
    fins = [m.end() for m in re.finditer(r"\S+", texto)]
    if len(fins) > max_ancoras:
        passo = len(fins) / max_ancoras
        fins = [fins[int(i * passo)] for i in range(max_ancoras)]
    return fins


def _indices(offsets, posicoes):
    """Para cada âncora: o último token que termina até ela (nada do futuro). −1 se nenhum."""
    fins = [e for _, e in offsets]
    out, j = [], -1
    for p in posicoes:
        while j + 1 < len(fins) and fins[j + 1] <= p:
            j += 1
        out.append(j)
    return out


@torch.no_grad()
def estados_nas_ancoras(nome: str, textos: list[str], max_tok: int = 256, log=print) -> torch.Tensor:
    """(camadas+1, N, d): o pensamento da IA em cada camada, em cada âncora de todos os textos.
    Âncoras que a IA não alcança (texto cortado em max_tok) ficam NaN e são descartadas depois."""
    import nucleo
    tok, m = nucleo.carregar_modelo(nome)
    blocos = []
    for t in textos:
        e = tok(t, return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = e["input_ids"][:max_tok], e["offset_mapping"][:max_tok]
        pos = ancoras(t)
        if not ids:
            continue
        hs = m(torch.tensor([ids], device=next(m.parameters()).device), output_hidden_states=True).hidden_states
        H = torch.stack([h[0].float().cpu() for h in hs])                    # (L+1, T, d)
        idx = _indices(offs, pos)
        alcance = offs[-1][1]
        bloco = torch.full((H.shape[0], len(pos), H.shape[2]), float("nan"))
        for a, (p, i) in enumerate(zip(pos, idx)):
            if i >= 0 and p <= alcance:
                bloco[:, a] = H[:, i]
        blocos.append(bloco)
    log(f"  {nome}: {sum(b.shape[1] for b in blocos)} âncoras em {len(blocos)} textos")
    return torch.cat(blocos, dim=1)


def _camada_de(p: float, n_camadas: int) -> int:
    """Índice em hidden_states (0 = embedding, n = saída da última camada)."""
    return int(round(p * n_camadas))


def _profundidade_mais_proxima(l: int, n_camadas: int) -> float:
    return min(PROFUNDIDADES, key=lambda p: abs(p - l / max(n_camadas, 1)))


# ============================================================================ o atlas

class Espaco:
    """Atlas + entradas de cada IA, guardados em `pasta` (padrão: espaco_comum/)."""

    def __init__(self, pasta: Path | str = PASTA):
        self.pasta = Path(pasta)
        self.atlas = None
        if (self.pasta / "atlas.pt").exists():
            self.atlas = torch.load(self.pasta / "atlas.pt", map_location="cpu")

    # ------------------------------------------------------------------ consultas
    def modelos(self) -> list[str]:
        if not (self.pasta / "modelos").exists():
            return []
        return sorted(json.loads(f.read_text(encoding="utf-8"))["modelo"] for f in (self.pasta / "modelos").glob("*.json"))

    def tem(self, nome: str) -> bool:
        return (self.pasta / "modelos" / f"{_slug(nome)}.pt").exists()

    def entrada(self, nome: str, camada: int) -> dict:
        """camada = índice em hidden_states (o vetor que ENTRA na camada `camada`)."""
        d = torch.load(self.pasta / "modelos" / f"{_slug(nome)}.pt", map_location="cpu")
        if camada not in d["E"]:
            raise KeyError(f"{nome}: o atlas não tem a camada {camada} (tem 0..{max(d['E'])})")
        return {"E": d["E"][camada].float(), "mu": d["mu"][camada].float(), "s": d["s"][camada],
                "r2": d["r2"][camada]}

    def tradutor(self, a: str, camada_a: int, b: str, camada_b: int):
        """Mudança de base A(camada_a) → B(camada_b) pelo espaço comum: (W, μ_A, μ_B, R²_A, R²_B)."""
        ea, eb = self.entrada(a, camada_a), self.entrada(b, camada_b)
        W, ma, mb = mudanca_de_base(ea, eb)
        return W, ma, mb, ea["r2"], eb["r2"]

    # ------------------------------------------------------------------ construir
    def construir(self, modelos: list[str], textos: list[str], k: int = 512, max_tok: int = 256, log=print) -> dict:
        """Cria o atlas com estas IAs (a 1ª dá a orientação inicial). Apaga um atlas anterior."""
        import nucleo
        if len(modelos) < 2:
            raise ValueError("o atlas precisa de pelo menos 2 IAs")
        textos = [t for t in textos if len(t.strip()) > 20]
        if not textos:
            raise ValueError("sem textos de calibração")
        log(f"lendo {len(textos)} textos de calibração com {len(modelos)} IAs...")
        H = {}
        for nome in modelos:
            H[nome] = estados_nas_ancoras(nome, textos, max_tok, log)
            nucleo.manter_so([])                       # uma IA na memória por vez
        validas = torch.stack([~torch.isnan(h[0, :, 0]) for h in H.values()]).all(0)
        N = int(validas.sum())
        k = min(k, min(h.shape[2] for h in H.values()))
        log(f"{N} âncoras em comum; espaço comum de {k} dimensões")
        if N < 2 * k:
            log(f"  aviso: poucas âncoras para {k} dimensões; use mais texto (o ideal é > {4 * k})")
        Z, r2s = {}, {}
        for p in PROFUNDIDADES:
            xs = [normalizar(h[_camada_de(p, h.shape[0] - 1)][validas])[0] for h in H.values()]
            Z[p], _, r2s[p] = procrustes_generalizado(xs, k)
        self.atlas = {"k": k, "textos": textos, "max_tok": max_tok, "validas": validas, "Z": {p: z.float() for p, z in Z.items()},
                      "fundadores": modelos}
        self.pasta.mkdir(parents=True, exist_ok=True)
        torch.save(self.atlas, self.pasta / "atlas.pt")
        for nome in modelos:
            self._gravar_entradas(nome, H[nome], log)
        meio = PROFUNDIDADES[len(PROFUNDIDADES) // 2]
        log("concordância no meio das IAs (R² contra o consenso): " +
            ", ".join(f"{Path(n).name} {100 * r:.0f}%" for n, r in zip(modelos, r2s[meio])))
        return {"k": k, "ancoras": N, "r2_por_profundidade": {str(p): r for p, r in r2s.items()}}

    def adicionar_modelo(self, nome: str, log=print) -> dict:
        """Coloca uma IA nova no atlas existente, sem mexer nas outras."""
        if self.atlas is None:
            raise ValueError("ainda não existe atlas; rode construir() primeiro")
        h = estados_nas_ancoras(nome, self.atlas["textos"], self.atlas["max_tok"], log)
        if h.shape[2] < self.atlas["k"]:
            raise ValueError(f"{nome} tem dimensão {h.shape[2]}, menor que o espaço comum ({self.atlas['k']})")
        return self._gravar_entradas(nome, h, log)

    def _gravar_entradas(self, nome: str, h: torch.Tensor, log=print) -> dict:
        v = self.atlas["validas"]
        if (~torch.isnan(h[0, :, 0]))[v].float().mean() < 1:
            v = v & ~torch.isnan(h[0, :, 0])
            log(f"  {nome}: alcança só {int(v.sum())} âncoras (textos cortados em max_tok)")
        n = h.shape[0] - 1
        E, mu, s, r2s = {}, {}, {}, {}
        for l in range(n + 1):
            x, mu[l], s[l] = normalizar(h[l][v])
            z = self.atlas["Z"][_profundidade_mais_proxima(l, n)][v[self.atlas["validas"]]].double()
            Em = girar_para(x, z)
            E[l] = Em.half()
            r2s[l] = r2(x @ Em, z)
        (self.pasta / "modelos").mkdir(parents=True, exist_ok=True)
        torch.save({"modelo": nome, "camadas": n, "E": E, "mu": mu, "s": s, "r2": r2s},
                   self.pasta / "modelos" / f"{_slug(nome)}.pt")
        resumo = {"modelo": nome, "camadas": n, "dimensao": h.shape[2],
                  "r2_medio": sum(r2s.values()) / len(r2s), "r2": {str(l): r for l, r in r2s.items()}}
        (self.pasta / "modelos" / f"{_slug(nome)}.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1),
                                                                    encoding="utf-8")
        log(f"  {Path(nome).name}: entrou no espaço comum (R² médio {100 * resumo['r2_medio']:.0f}%)")
        return resumo
