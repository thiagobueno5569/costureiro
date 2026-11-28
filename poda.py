"""Costureiro · poda com reabilitação (parte 1: medir e cortar).

A ideia (do Thiago): dar ao modelo muitos problemas de um assunto, ler quais especialistas e quais neurônios
trabalham neles, apagar o resto, e depois reabilitar o que sobrou — como uma pessoa se recuperando de um AVC.

Este arquivo faz a leitura (medição) e o corte. A reabilitação está em reabilitar.py.

Medição (por camada MoE):
  * especialista j: saliência REAP = média, nos tokens em que j foi escolhido, de  g_j(x) · ‖f_j(x)‖
    (g = peso do roteador, f = saída do especialista). Especialista que nunca é escolhido tem saliência 0.
  * neurônio n do especialista j: média de  g_j(x) · |a_n(x)| · ‖down[:, n]‖   (a = ativação intermediária)

Corte: em cada camada fica o mesmo número de especialistas (o llama.cpp exige isso) e, dentro de cada um, o
mesmo número de neurônios. O roteador perde as linhas dos especialistas cortados. Como ele escolhe os top-k e
renormaliza entre eles, cortar especialistas que nunca seriam escolhidos não muda nada na saída (teste_poda.py).

Arquiteturas: MoE com especialistas guardados juntos em tensores 3D (`mlp.experts.gate_up_proj` [E, 2I, H] e
`mlp.experts.down_proj` [E, H, I]) e roteador `mlp.gate.weight` [E, H] — Qwen3.5/3.6 MoE (qwen3_5_moe) e afins.

    python poda.py medir --modelo Qwen/Qwen3.6-35B-A3B --textos dados/solucoes.jsonl --saida poda/medida.pt
    python poda.py cortar --modelo Qwen/Qwen3.6-35B-A3B --medida poda/medida.pt --especialistas 128 --saida poda/q36-128
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import torch

from fusao import Escritor, Leitor, pasta_do_modelo

RE_GU = re.compile(r"^(?P<pre>.*\blayers\.(?P<l>\d+)\.mlp)\.experts\.gate_up_proj$")
RE_DN = re.compile(r"^(?P<pre>.*\blayers\.(?P<l>\d+)\.mlp)\.experts\.down_proj$")
RE_RT = re.compile(r"^(?P<pre>.*\blayers\.(?P<l>\d+)\.mlp)\.gate\.weight$")
# o mesmo, com cada especialista guardado à parte (é assim que o transformers 5 salva)
RE_PE = re.compile(r"^(?P<pre>.*\blayers\.(?P<l>\d+)\.mlp\.experts)\.(?P<j>\d+)\.(?P<p>gate_proj|up_proj|down_proj)\.weight$")


def _eh_mtp(k: str) -> bool:
    return k.startswith("mtp.") or ".mtp." in k


# ------------------------------------------------------------------------------------------------ medição
def blocos_moe(modelo):
    """(índice da camada, módulo de especialistas, roteador) de cada camada MoE do modelo carregado."""
    for nome, mod in modelo.named_modules():
        if _eh_mtp(nome):
            continue
        exp, gate = getattr(mod, "experts", None), getattr(mod, "gate", None)
        if exp is None or gate is None or not hasattr(exp, "gate_up_proj"):
            continue
        if getattr(exp.gate_up_proj, "ndim", 0) != 3:
            continue
        m = re.search(r"layers\.(\d+)", nome)
        if m:
            yield int(m.group(1)), exp, gate


class Medidor:
    """Ganchos nos especialistas: acumula a saliência REAP de cada especialista e de cada neurônio."""

    def __init__(self, modelo, neuronios: bool = True):
        self.neuronios = neuronios
        self.dados, self._ganchos = {}, []
        for l, exp, _ in blocos_moe(modelo):
            E, I2, H = exp.gate_up_proj.shape
            I = I2 // 2
            d = {"reap": torch.zeros(E, dtype=torch.float64), "freq": torch.zeros(E, dtype=torch.float64),
                 "neur": torch.zeros(E, I, dtype=torch.float64) if neuronios else None}
            self.dados[l] = d
            self._ganchos.append(exp.register_forward_hook(self._gancho(exp, d), with_kwargs=True))

    @staticmethod
    def _args(args, kwargs):
        nomes = ("hidden_states", "top_k_index", "top_k_weights")
        v = list(args) + [kwargs.get(n) for n in nomes[len(args):]]
        return v[0], v[1], v[2]

    def _gancho(self, exp, d):
        @torch.no_grad()
        def f(mod, args, kwargs, out):
            x, idx, w = self._args(args, kwargs)
            x = x.reshape(-1, x.shape[-1])
            idx, w = idx.reshape(x.shape[0], -1), w.reshape(x.shape[0], -1)
            col = mod.down_proj.float().norm(dim=1)            # [E, I]: ‖down[:, n]‖
            for j in torch.unique(idx).tolist():
                if j >= mod.gate_up_proj.shape[0]:
                    continue
                tok, pos = torch.where(idx == j)
                g = w[tok, pos].float()
                gate, up = torch.nn.functional.linear(x[tok], mod.gate_up_proj[j]).chunk(2, dim=-1)
                a = (mod.act_fn(gate) * up).float()              # [t, I]
                y = torch.nn.functional.linear(a.to(mod.down_proj.dtype), mod.down_proj[j]).float()
                d["reap"][j] += (g * y.norm(dim=-1)).sum().double().cpu()
                d["freq"][j] += len(tok)
                if d["neur"] is not None:
                    d["neur"][j] += ((g[:, None] * a.abs()).sum(0) * col[j]).double().cpu()
        return f

    def resultado(self) -> dict:
        r = {}
        for l, d in self.dados.items():
            n = d["freq"].clamp(min=1)
            r[l] = {"reap": (d["reap"] / n).float(), "freq": d["freq"].float(),
                    "neur": (d["neur"] / n[:, None]).float() if d["neur"] is not None else None}
        return r

    def remover(self):
        for g in self._ganchos:
            g.remove()


def carregar_para_medir(nome: str, dispositivo: str | None = None, dtype=None):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    dev = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    dt = dtype or (torch.bfloat16 if dev == "cuda" else torch.float32)
    cfg = AutoConfig.from_pretrained(nome)
    tok = AutoTokenizer.from_pretrained(nome)
    try:
        m = AutoModelForCausalLM.from_pretrained(nome, dtype=dt, device_map=dev if dev == "cuda" else None)
    except (ValueError, KeyError):                     # checkpoints multimodais (texto + visão)
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_pretrained(nome, dtype=dt, device_map=dev if dev == "cuda" else None)
    if dev != "cuda":
        m = m.to(dev)
    from reabilitar import rapido
    m = rapido(m)
    m.eval()
    return tok, m, cfg


def ler_textos(arq: Path, max_textos: int | None = None) -> list[str]:
    """jsonl com {"prompt": ..., "resposta": ...} (problema resolvido e conferido) ou {"texto": ...}."""
    out = []
    for linha in Path(arq).read_text(encoding="utf-8").split("\n"):
        if not linha.strip():
            continue
        e = json.loads(linha)
        out.append(e.get("texto") or (e["prompt"] + e["resposta"]))
        if max_textos and len(out) >= max_textos:
            break
    return out


@torch.no_grad()
def medir(modelo, tok, textos: list[str], max_tok: int = 4096, neuronios: bool = True, log=print) -> dict:
    med = Medidor(modelo, neuronios=neuronios)
    if not med.dados:
        raise ValueError("não achei camadas MoE com especialistas em tensores 3D (mlp.experts.gate_up_proj)")
    dev = next(modelo.parameters()).device
    t0, n_tok = time.time(), 0
    try:
        for i, t in enumerate(textos):
            ids = tok(t, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :max_tok].to(dev)
            modelo(input_ids=ids)
            n_tok += ids.shape[1]
            if (i + 1) % 50 == 0 or i + 1 == len(textos):
                log(f"  medição: {i + 1}/{len(textos)} textos · {n_tok} tokens · {(time.time() - t0) / 60:.1f} min")
    finally:
        med.remover()
    r = med.resultado()
    r["_info"] = {"textos": len(textos), "tokens": n_tok}
    return r


# ------------------------------------------------------------------------------------------------ escolha e corte
def escolher(medida: dict, n_especialistas: int, n_neuronios: int | None = None) -> dict:
    """Mesmo número de especialistas (e de neurônios) em todas as camadas; os de maior saliência ficam."""
    esc = {}
    for l, d in medida.items():
        if not isinstance(l, int):
            continue
        E = d["reap"].numel()
        n = min(n_especialistas, E)
        chave = d["reap"] + 1e-12 * d["freq"]               # empate: o mais usado fica
        manter = torch.sort(torch.topk(chave, n).indices).values
        neur = None
        if n_neuronios and d.get("neur") is not None:
            I = d["neur"].shape[1]
            k = min(n_neuronios, I)
            neur = torch.stack([torch.sort(torch.topk(d["neur"][j], k).indices).values for j in manter.tolist()])
        esc[l] = {"especialistas": manter, "neuronios": neur}
    return esc


def _cfg_texto(cfg: dict) -> dict:
    return cfg["text_config"] if "text_config" in cfg and isinstance(cfg["text_config"], dict) else cfg


def _so_texto(k: str) -> str | None:
    """Checkpoint multimodal → só a parte de texto (nome de um modelo CausalLM comum), ou None para descartar."""
    if k.startswith(("model.visual.", "visual.", "model.vision_tower.", "vision_tower.")):
        return None
    return k.replace("model.language_model.", "model.", 1)


def cortar(origem: str, escolha: dict, saida: Path, manter_mtp: bool = False, so_texto: bool = False, log=print) -> dict:
    """Escreve o modelo podado (lendo e gravando um tensor de cada vez).

    Por padrão o modelo podado fica no MESMO formato do original (mesma arquitetura e nomes de tensor; só os tamanhos
    mudam), para abrir em qualquer motor que abre o original (vLLM, llama.cpp...).
    so_texto: num checkpoint multimodal (texto + visão), joga fora a visão e salva um modelo só de texto
    (ex.: Qwen3_5MoeForConditionalGeneration → Qwen3_5MoeForCausalLM)."""
    saida = Path(saida)
    if saida.exists():
        shutil.rmtree(saida)
    saida.mkdir(parents=True)
    pasta = pasta_do_modelo(origem)
    L = Leitor(origem)
    W0 = Escritor(saida)
    multimodal = any(k.startswith("model.language_model.") for k in L.chaves())
    tirar_visao = so_texto and multimodal

    class _W:                                                # renomeia (ou descarta) ao gravar
        @staticmethod
        def add(k, t):
            if tirar_visao:
                k = _so_texto(k)
                if k is None:
                    return
            W0.add(k, t)

        @staticmethod
        def fechar():
            W0.fechar()
    W = _W()
    t0, cortados, antes, depois = time.time(), 0, 0, 0
    for k in sorted(L.chaves()):
        if _eh_mtp(k) and not manter_mtp:
            antes += L.get(k).numel()
            continue
        t = L.get(k)
        antes += t.numel()
        m_pe = RE_PE.match(k)
        if m_pe and int(m_pe.group("l")) in escolha:          # especialista guardado à parte
            e = escolha[int(m_pe.group("l"))]
            lista = e["especialistas"].tolist()
            j = int(m_pe.group("j"))
            if j not in lista:
                continue                                     # cortado
            novo = lista.index(j)
            nr = e["neuronios"]
            if nr is not None:
                t = t[:, nr[novo]] if m_pe.group("p") == "down_proj" else t[nr[novo]]
            cortados += 1
            depois += t.numel()
            W.add(f"{m_pe.group('pre')}.{novo}.{m_pe.group('p')}.weight", t.contiguous())
            continue
        m_gu, m_dn, m_rt = RE_GU.match(k), RE_DN.match(k), RE_RT.match(k)
        m = m_gu or m_dn or m_rt
        if m and int(m.group("l")) in escolha:
            e = escolha[int(m.group("l"))]
            idx = e["especialistas"]
            t = t.index_select(0, idx)
            nr = e["neuronios"]
            if nr is not None and m_gu:                     # [E, 2I, H]: metade de cima é gate, de baixo é up
                I = t.shape[1] // 2
                t = torch.stack([torch.cat([t[a, nr[a]], t[a, I + nr[a]]]) for a in range(t.shape[0])])
            elif nr is not None and m_dn:                   # [E, H, I]
                t = torch.stack([t[a][:, nr[a]] for a in range(t.shape[0])])
            cortados += 1
        depois += t.numel()
        W.add(k, t.contiguous())
    W.fechar()
    for f in pasta.iterdir():                                # config, tokenizador, template...
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, saida / f.name)
    cfg = json.loads((saida / "config.json").read_text(encoding="utf-8"))
    if tirar_visao and "text_config" in cfg:
        txt = dict(cfg["text_config"])
        txt["architectures"] = [a.replace("ForConditionalGeneration", "ForCausalLM") for a in cfg.get("architectures", [])]
        for chave in ("tie_word_embeddings", "torch_dtype", "dtype", "transformers_version"):
            if chave in cfg and chave not in txt:
                txt[chave] = cfg[chave]
        cfg = txt
        for f in ("preprocessor_config.json", "video_preprocessor_config.json"):
            (saida / f).unlink(missing_ok=True)
    tc = _cfg_texto(cfg)
    qualquer = next(iter(escolha.values()))
    n_exp = int(qualquer["especialistas"].numel())
    tc["num_experts"] = n_exp
    if "num_experts_per_tok" in tc:
        tc["num_experts_per_tok"] = min(tc["num_experts_per_tok"], n_exp)
    if qualquer["neuronios"] is not None:
        tc["moe_intermediate_size"] = int(qualquer["neuronios"].shape[1])
    if not manter_mtp:
        for c in (cfg, tc):
            if "mtp_num_hidden_layers" in c:
                c["mtp_num_hidden_layers"] = 0
    (saida / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    info = {"origem": origem, "especialistas_por_camada": n_exp,
            "neuronios_por_especialista": tc.get("moe_intermediate_size"),
            "tensores_cortados": cortados, "parametros_antes": antes, "parametros_depois": depois,
            "mtp": "mantido" if manter_mtp else "removido", "visao": "removida" if tirar_visao else "mantida",
            "minutos": (time.time() - t0) / 60}
    (saida / "poda.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"  poda: {antes / 1e9:.2f}B → {depois / 1e9:.2f}B parâmetros ({n_exp} especialistas por camada"
        + (f", {tc['moe_intermediate_size']} neurônios cada" if qualquer['neuronios'] is not None else "") + ")")
    return info


def resumo_medida(medida: dict) -> str:
    linhas = []
    for l in sorted(k for k in medida if isinstance(k, int)):
        d = medida[l]
        usados = int((d["freq"] > 0).sum())
        s = torch.sort(d["reap"], descending=True).values
        metade = float(s[: len(s) // 2].sum() / s.sum().clamp(min=1e-12))
        linhas.append(f"camada {l:2d}: {usados}/{len(s)} especialistas usados; a metade mais forte leva {metade:.0%} da saliência")
    return "\n".join(linhas)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Costureiro · poda com reabilitação: medir e cortar")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("medir")
    a1.add_argument("--modelo", required=True)
    a1.add_argument("--textos", required=True, help="jsonl de problemas resolvidos e conferidos")
    a1.add_argument("--max-textos", type=int, default=None)
    a1.add_argument("--max-tok", type=int, default=4096)
    a1.add_argument("--sem-neuronios", action="store_true")
    a1.add_argument("--saida", required=True)
    a2 = sub.add_parser("cortar")
    a2.add_argument("--modelo", required=True)
    a2.add_argument("--medida", required=True)
    a2.add_argument("--especialistas", type=int, required=True, help="quantos ficam em cada camada")
    a2.add_argument("--neuronios", type=int, default=None, help="quantos neurônios ficam em cada especialista")
    a2.add_argument("--manter-mtp", action="store_true")
    a2.add_argument("--so-texto", action="store_true", help="joga fora a visão (modelo só de texto)")
    a2.add_argument("--saida", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "medir":
        tok, m, _ = carregar_para_medir(a.modelo)
        r = medir(m, tok, ler_textos(Path(a.textos), a.max_textos), a.max_tok, not a.sem_neuronios)
        Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
        torch.save(r, a.saida)
        print(resumo_medida(r))
    else:
        med = torch.load(a.medida, weights_only=False)
        print(json.dumps(cortar(a.modelo, escolher(med, a.especialistas, a.neuronios), Path(a.saida),
                                manter_mtp=a.manter_mtp, so_texto=a.so_texto), indent=1))


if __name__ == "__main__":
    main()
