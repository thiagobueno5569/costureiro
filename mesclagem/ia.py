"""A IA mesclada rodando: a base inteira, com ganchos onde os cristais entram.

adicionar (na camada `na`):     h ← h + g(h) · T_volta( bloco_doador( T_ida(h) ) )
sobrepor  (camadas na..na+c-1): saída ← (1 − g(h)) · base(h) + g(h) · T_volta( bloco_doador( T_ida(h) ) )

O bloco da doadora roda sobre as MESMAS posições da base (a grade de tokens é a da base), então IAs com
tokenizers diferentes funcionam: só o tradutor precisa entender a outra IA, não o texto.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nucleo  # noqa: E402
from nucleo import DEV, Tradutor, camadas  # noqa: E402

from .pilha import Cristal, Pilha  # noqa: E402


class Junta(nn.Module):
    """Tradutor de ida, tradutor de volta e portão de um cristal."""

    def __init__(self, d_base: int, d_doador: int, oculto: int, modo: str):
        super().__init__()
        self.modo = modo
        self.ida = Tradutor(d_base, d_doador, oculto)
        if modo == "adicionar":
            self.volta = nn.Linear(d_doador, d_base)
            nn.init.zeros_(self.volta.weight)
            nn.init.zeros_(self.volta.bias)
        else:
            self.volta = Tradutor(d_doador, d_base, oculto)
        self.portao = nn.Sequential(nn.Linear(d_base, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.portao[2].weight)
        # adicionar: começa indeciso (a volta zerada já garante que nasce igual à base)
        # sobrepor: começa quase fechado (5%), a base segue mandando até o bloco provar que é melhor
        nn.init.constant_(self.portao[2].bias, 0.0 if modo == "adicionar" else -3.0)
        self.register_buffer("escala_base", torch.ones(()))

    def g(self, x):
        return torch.sigmoid(self.portao(x / self.escala_base)).squeeze(-1)

    def n_treinaveis(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _saida(out):
    return out[0] if isinstance(out, (tuple, list)) else out


def _trocar_saida(out, novo):
    if isinstance(out, (tuple, list)):
        return (novo,) + tuple(out[1:])
    return novo


def _entrada(a, kw):
    return kw.get("hidden_states", a[0] if a else None)


class IAMesclada(nn.Module):
    """
    ativos:   ids dos cristais que entram (padrão: os cristalizados).
    pasta:    de onde ler os tradutores já treinados (cristais/<id>.pt).
    iniciar:  textos para começar os tradutores ainda sem arquivo (rotação; ou o espaço comum, se tiver).
    trocas:   {id: outra_origem} — usado no controle (o mesmo cristal, mas o bloco vem da própria base).
    """

    def __init__(self, pilha: Pilha, ativos: list[str] | None = None, pasta: Path | None = None,
                 iniciar: list[str] | None = None, espaco=None, trocas: dict | None = None, log=print):
        super().__init__()
        self.pilha, self.log = pilha, log
        self.pasta = Path(pasta) if pasta else Path(getattr(pilha, "_pasta", pilha.pasta))
        self.tok, self.base = nucleo.carregar_modelo(pilha.base)
        self.nb = len(camadas(self.base))
        self.d = self.base.config.hidden_size
        ids = [c.id for c in pilha.cristalizados()] if ativos is None else list(ativos)
        self.cristais: list[Cristal] = [pilha.cristal(i) for i in ids]
        self.trocas = dict(trocas or {})
        self.juntas = nn.ModuleDict()
        self.blocos = {}
        for c in self.cristais:
            origem = self.trocas.get(c.id, c.origem)
            n_or = nucleo.info_modelo(origem)["camadas"]
            if not 0 <= c.de <= c.ate < n_or:
                raise ValueError(f"{c.id}: camadas {c.de}..{c.ate} fora da doadora ({origem}: 0..{n_or - 1})")
            if not 0 <= c.na < self.nb or c.fim_na_base >= self.nb:
                raise ValueError(f"{c.id}: entra em {c.na}..{c.fim_na_base}, mas a base tem 0..{self.nb - 1}")
            d_or = nucleo.info_modelo(origem)["dimensao"]
            j = Junta(self.d, d_or, pilha.oculto, c.modo).to(DEV)
            arq = pilha.arquivo_cristal(c.id, self.pasta)
            chave = f"{origem}|{c.de}-{c.ate}"
            precisa_iniciar = c.id in self.trocas or not arq.exists()
            if chave not in nucleo._cache or precisa_iniciar:
                tok_o, m_o = nucleo._carregar_cru(origem, ate_camada=c.ate)
                if precisa_iniciar and iniciar:
                    self._iniciar(j, c, origem, tok_o, m_o, iniciar, espaco)
                if chave not in nucleo._cache:
                    nucleo._cache[chave] = (tok_o, nucleo._podar(m_o, c.de, c.ate))
            if not precisa_iniciar:
                j.load_state_dict(torch.load(arq, map_location=DEV))
            for q in nucleo._cache[chave][1].parameters():
                q.requires_grad_(False)
            self.blocos[c.id] = nucleo._cache[chave][1]
            self.juntas[c.id] = j
        self.portoes = {}           # id -> (T,) portão da última leitura
        self._vivos = {}            # id -> portão com gradiente (treino)
        self.desligar = False

    # ------------------------------------------------------------------ começo dos tradutores
    @torch.no_grad()
    def _iniciar(self, j: Junta, c: Cristal, origem: str, tok_o, m_o, textos: list[str], espaco=None):
        """Ida: base(entrada da camada na) → doadora(entrada da camada de).
        Volta (sobrepor): doadora(saída da camada ate) → base(saída da camada na+cobre-1)."""
        xb, xo_in, xo_out, yb_out, normas = [], [], [], [], []
        for t in textos:
            eb = self.tok(t, return_offsets_mapping=True, add_special_tokens=False)
            ids_b, offs_b = eb["input_ids"][:self.pilha.max_tok], eb["offset_mapping"][:self.pilha.max_tok]
            if len(ids_b) < 8:
                continue
            eo = tok_o(t[:offs_b[-1][1]], return_offsets_mapping=True, add_special_tokens=False)
            if not eo["input_ids"]:
                continue
            al = torch.tensor(nucleo.alinhar(eo["offset_mapping"], offs_b), device=DEV)
            hb = self.base(torch.tensor([ids_b], device=DEV), output_hidden_states=True).hidden_states
            ho = m_o(torch.tensor([eo["input_ids"]], device=DEV), output_hidden_states=True).hidden_states
            xb.append(hb[c.na][0].float()); normas.append(hb[c.na][0].float().norm(dim=-1).mean())
            xo_in.append(ho[c.de][0].float()[al])
            if c.modo == "sobrepor":
                xo_out.append(ho[c.ate + 1][0].float()[al])
                yb_out.append(hb[c.fim_na_base + 1][0].float())
        if not xb:
            self.log(f"  {c.id}: textos curtos demais para começar o tradutor; começa do zero")
            return
        j.escala_base.fill_(float(torch.stack(normas).mean()) / math.sqrt(self.d))
        usou_atlas = False
        if espaco is not None and espaco.tem(self.pilha.base) and espaco.tem(origem):
            try:
                W, ma, mb, ra, rb = espaco.tradutor(self.pilha.base, c.na, origem, c.de)
                j.ida.W.copy_(W.to(DEV)); j.ida.mx.copy_(ma.to(DEV)); j.ida.my.copy_(mb.to(DEV))
                if c.modo == "sobrepor":
                    W, ma, mb, _, _ = espaco.tradutor(origem, c.ate + 1, self.pilha.base, c.fim_na_base + 1)
                    j.volta.W.copy_(W.to(DEV)); j.volta.mx.copy_(ma.to(DEV)); j.volta.my.copy_(mb.to(DEV))
                X, Y = torch.cat(xb), torch.cat(xo_in)
                r2 = 1 - (j.ida(X) - Y).pow(2).sum().item() / (Y - Y.mean(0)).pow(2).sum().item()
                self.log(f"  {c.id}: tradutor começou pelo espaço comum (sem treinar par), ida explica {100 * r2:.0f}%")
                usou_atlas = True
            except KeyError as e:
                self.log(f"  {c.id}: espaço comum incompleto ({e}); usando rotação direta")
        if not usou_atlas:
            r2 = j.ida.iniciar_procrustes(torch.cat(xb), torch.cat(xo_in))
            msg = f"  {c.id}: ida pela rotação explica {100 * r2:.0f}%"
            if c.modo == "sobrepor":
                r2v = j.volta.iniciar_procrustes(torch.cat(xo_out), torch.cat(yb_out))
                msg += f", volta {100 * r2v:.0f}%"
            self.log(msg)

    # ------------------------------------------------------------------ execução
    def _rodar_bloco(self, c: Cristal, x):
        j = self.juntas[c.id]
        y = nucleo.rodar_parte(self.blocos[c.id], [0] * x.shape[0], c.de, c.ate, j.ida(x))
        return j.volta(y)

    def _ganchos(self):
        L = camadas(self.base)
        ganchos, pendentes = [], {}
        por_camada = {}
        for c in self.cristais:
            por_camada.setdefault(c.na, []).append(c)

        for na, lista in por_camada.items():
            def pre(mod, a, kw, lista=lista):
                hs = _entrada(a, kw)
                x = hs[0].float()
                soma = torch.zeros_like(x)
                for c in lista:
                    g = self.juntas[c.id].g(x)
                    self._vivos[c.id] = g
                    self.portoes[c.id] = g.detach()
                    y = self._rodar_bloco(c, x)
                    if c.modo == "adicionar":
                        soma = soma + g.unsqueeze(-1) * y
                    else:
                        pendentes.setdefault(c.fim_na_base, []).append((g, y))
                if not any(c.modo == "adicionar" for c in lista):
                    return None
                novo = (x + soma).to(hs.dtype).unsqueeze(0)
                if "hidden_states" in kw:
                    kw["hidden_states"] = novo
                    return a, kw
                return (novo,) + tuple(a[1:]), kw
            ganchos.append(L[na].register_forward_pre_hook(pre, with_kwargs=True))

        for fim in sorted({c.fim_na_base for c in self.cristais if c.modo == "sobrepor"}):
            def pos(mod, a, out, fim=fim):
                lista = pendentes.pop(fim, [])
                if not lista:
                    return None
                h = _saida(out)
                x = h[0].float()
                for g, y in lista:
                    x = (1 - g).unsqueeze(-1) * x + g.unsqueeze(-1) * y
                return _trocar_saida(out, x.to(h.dtype).unsqueeze(0))
            ganchos.append(L[fim].register_forward_hook(pos))
        return ganchos

    def logits(self, ids):
        ganchos = [] if self.desligar or not self.cristais else self._ganchos()
        self._vivos, self.portoes = {}, {}
        try:
            return self.base(torch.tensor([ids], device=next(self.base.parameters()).device)).logits[0].float()
        finally:
            for g in ganchos:
                g.remove()

    def perda(self, ids, treinando: str | None = None):
        """(nll somado, uso médio do portão do cristal em treino)."""
        lg = self.logits(ids)
        nll = nn.functional.cross_entropy(lg[:-1], torch.tensor(ids[1:], device=lg.device), reduction="sum")
        g = self._vivos.get(treinando)
        return nll, (g.mean() if g is not None else torch.zeros((), device=lg.device))

    def ids(self, texto: str):
        e = self.tok(texto, return_offsets_mapping=True, add_special_tokens=False)
        return e["input_ids"][:self.pilha.max_tok], e["offset_mapping"][:self.pilha.max_tok]

    @torch.no_grad()
    def medir(self, textos: list[str]):
        """(bits por caractere, {id: portão médio})."""
        nll, chars, uso, n = 0.0, 0, {}, 0
        for t in textos:
            ids, offs = self.ids(t)
            if len(ids) < 8:
                continue
            lg = self.logits(ids)
            nll += nn.functional.cross_entropy(lg[:-1], torch.tensor(ids[1:], device=lg.device), reduction="sum").item()
            chars += offs[-1][1]
            for k, g in self.portoes.items():
                uso[k] = uso.get(k, 0.0) + float(g.mean())
            n += 1
        return nll / max(chars, 1) / math.log(2), {k: v / max(n, 1) for k, v in uso.items()}

    @torch.no_grad()
    def gerar(self, prompt: str, n: int = 120, temperatura: float = 0.0):
        """Texto + de onde veio cada pedaço: [{texto, portoes: {id: g}}]."""
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        gerados = []
        for _ in range(n):
            lg = self.logits(ids[-1024:])[-1]
            prox = nucleo.escolher_token(lg, gerados, temperatura)
            if prox == self.tok.eos_token_id:
                break
            ids.append(prox); gerados.append(prox)
            if nucleo.cortar_parada(self.tok.decode(gerados))[1]:
                break
        texto = nucleo.cortar_parada(self.tok.decode(gerados))[0]
        while gerados and len(self.tok.decode(gerados)) > len(texto):
            gerados.pop(); ids.pop()
        if not gerados:
            return "", []
        self.logits(ids[-1024:])            # portões de cada token, lendo tudo de uma vez
        k = len(gerados)
        pedacos = []
        for i, t in enumerate(gerados):
            pedacos.append({"texto": self.tok.decode([t]),
                            "portoes": {cid: float(g[-k + i]) for cid, g in self.portoes.items()}})
        return self.tok.decode(gerados), pedacos

    def salvar_cristal(self, cid: str, pasta: Path | None = None):
        arq = self.pilha.arquivo_cristal(cid, pasta or self.pasta)
        arq.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.juntas[cid].state_dict(), arq)
        return arq
