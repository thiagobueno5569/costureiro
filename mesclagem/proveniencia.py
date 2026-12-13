"""De onde veio cada peça da IA mesclada: os dados que o painel desenha.

Não carrega nenhuma IA: lê a pilha, as configurações das IAs (config.json) e as medidas salvas na cristalização.
"""
from __future__ import annotations

import json
from pathlib import Path

from .pilha import Pilha

# o âmbar fica reservado para avisos (cristal turvo); as doadoras usam as outras cores
CORES = ["#4fd8ff", "#7dffb0", "#ff6f91", "#b28dff", "#5ef1e8", "#f6a6ff", "#a3e635", "#ff9f6b"]


def _cfg(nome: str) -> dict:
    try:
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(nome)
        c = getattr(c, "text_config", None) or c
        return c.to_dict()
    except Exception:
        return {}


def params_por_camada(c: dict) -> int:
    """Conta aproximada dos números de uma camada (atenção + FFN, inclusive MoE)."""
    d = c.get("hidden_size") or 0
    if not d:
        return 0
    h = c.get("num_attention_heads") or 1
    kv = c.get("num_key_value_heads") or h
    hd = c.get("head_dim") or d // h
    att = d * h * hd + 2 * d * kv * hd + h * hd * d
    ff = c.get("intermediate_size") or 4 * d
    n_esp = c.get("num_local_experts") or c.get("num_experts") or 0
    if n_esp:
        ff_e = c.get("moe_intermediate_size") or ff
        ffn = n_esp * 3 * d * ff_e + d * n_esp + 3 * d * (c.get("shared_expert_intermediate_size") or 0)
    else:
        ffn = 3 * d * ff
    return att + ffn


def montar(pilha: Pilha, traco: list | None = None, simulado: bool = False) -> dict:
    cb = _cfg(pilha.base)
    nb = cb.get("num_hidden_layers") or 0
    pc_base = params_por_camada(cb)
    origens = {pilha.base: {"nome": pilha.base, "curto": Path(pilha.base).name, "camadas": nb,
                            "dimensao": cb.get("hidden_size"), "cor": CORES[0], "papel": "base"}}
    cristais = []
    for i, c in enumerate(pilha.cristais):
        if c.origem not in origens:
            co = _cfg(c.origem)
            origens[c.origem] = {"nome": c.origem, "curto": Path(c.origem).name, "camadas": co.get("num_hidden_layers"),
                                 "dimensao": co.get("hidden_size"), "cor": CORES[len(origens) % len(CORES)],
                                 "papel": "doadora", "_pc": params_por_camada(co)}
        o = origens[c.origem]
        m = c.medidas or {}
        tarefa = m.get("tarefa", c.tarefa)
        g = (m.get("portao_medio") or {})
        cristais.append({
            "id": c.id, "nome": c.nome, "origem": c.origem, "cor": o["cor"], "de": c.de, "ate": c.ate, "na": c.na,
            "fim_na_base": c.fim_na_base, "modo": c.modo, "cobre": c.cobre, "tarefa": tarefa, "estado": c.estado,
            "portao": g, "portao_tarefa": g.get(tarefa),
            "bpc_sem": (m.get("bpc_sem") or {}).get(tarefa), "bpc_com": (m.get("bpc_com") or {}).get(tarefa),
            "bpc_controle": (m.get("bpc_controle") or {}).get(tarefa),
            "ganho": m.get("ganho"), "ganho_controle": m.get("ganho_controle"), "motivo": m.get("motivo", ""),
            "curva": m.get("curva", []), "parametros_bloco": o.get("_pc", 0) * c.n_camadas,
            "parametros_treinados": m.get("parametros_treinados", 0), "quando": m.get("quando", c.criado),
        })

    ativos = [x for x in cristais if x["estado"] == "cristalizado"]
    # cada camada da base: quanto vem da base e quanto de cada cristal (pelo portão médio na tarefa do cristal)
    camadas = []
    for l in range(nb):
        fontes = []
        resto = 1.0
        for x in ativos:
            gx = x["portao_tarefa"] if x["portao_tarefa"] is not None else 0.5
            if x["modo"] == "sobrepor" and x["na"] <= l <= x["fim_na_base"]:
                fontes.append({"fonte": x["id"], "peso": gx, "tipo": "sobrepor"})
                resto *= (1 - gx)
            elif x["modo"] == "adicionar" and x["na"] == l:
                fontes.append({"fonte": x["id"], "peso": gx, "tipo": "adicionar"})
        fontes.insert(0, {"fonte": "base", "peso": resto, "tipo": "base"})
        camadas.append({"indice": l, "fontes": fontes})

    # composição em números (parâmetros que trabalham na IA nova)
    # a base conta pelo quanto ainda trabalha em cada camada (uma camada sobreposta com portão em 94% conta 6%)
    composicao = {pilha.base: round(pc_base * sum(c["fontes"][0]["peso"] for c in camadas))}
    for x in ativos:
        composicao[x["origem"]] = composicao.get(x["origem"], 0) + x["parametros_bloco"]
    treinados = sum(x["parametros_treinados"] or 0 for x in ativos)
    total = sum(composicao.values()) + treinados or 1
    partes = [{"origem": k, "curto": origens[k]["curto"], "cor": origens[k]["cor"], "parametros": v, "fracao": v / total}
              for k, v in composicao.items()]
    partes.append({"origem": "tradutores", "curto": "tradutores treinados", "cor": "#e8f6ff",
                   "parametros": treinados, "fracao": treinados / total})
    for o in origens.values():
        o.pop("_pc", None)
    return {
        "nome": pilha.nome, "base": pilha.base, "tarefas": list(pilha.tarefas), "simulado": simulado,
        "origens": list(origens.values()), "cristais": cristais, "camadas": camadas, "composicao": partes,
        "parametros_total": total, "traco": traco or [], "criado": pilha.criado,
    }


def salvar(dados: dict, arquivo: Path):
    Path(arquivo).write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
