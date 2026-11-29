"""Costureiro · poda com reabilitação (parte 2): a "fisioterapia" depois de cada corte.

O modelo podado refaz exercícios resolvidos e conferidos (professor_mat.py). Em cada palavra da resposta ele
aprende duas coisas ao mesmo tempo:
  * a palavra certa (entropia cruzada no texto da solução);
  * o "jeito de pensar" do professor: as 20 palavras que o professor achava mais prováveis ali, com as
    probabilidades dele (só quando professor e aluno têm o mesmo vocabulário — ver professor_mat.anotar).

Treina pouco e com leveza (LoRA r=16 por padrão) na atenção, na atenção linear, no especialista compartilhado, no
roteador e nos próprios especialistas (tensores 3D), e no fim funde tudo de volta no modelo — que continua sendo um
modelo comum, convertível para .gguf.

    python reabilitar.py --modelo poda/q36-192 --solucoes dados/solucoes.jsonl --notas dados/notas --saida poda/q36-192-reab
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch

LINEARES = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
            "gate_proj", "up_proj", "down_proj"]
ROTEADOR = ["mlp.gate.weight"]                                          # pequeno: sempre treina
ESPECIALISTAS_3D = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]  # caro em modelos grandes: opcional


def rapido(m):
    """Especialistas todos de uma vez (grouped_mm) em vez de um por um; mesma conta (teste em teste_poda.py)."""
    for c in {id(m.config): m.config, id(getattr(m.config, "text_config", m.config)): getattr(m.config, "text_config", m.config)}.values():
        try:
            c._experts_implementation = "grouped_mm"
        except Exception:  # noqa: BLE001
            pass
    return m


def carregar_modelo(pasta, dtype):
    """Abre no mesmo formato em que está (multimodal ou só texto)."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    cfg = json.loads((Path(pasta) / "config.json").read_text(encoding="utf-8")) if (Path(pasta) / "config.json").exists() else {}
    if any("ConditionalGeneration" in a for a in cfg.get("architectures", [])):
        return AutoModelForImageTextToText.from_pretrained(pasta, dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(pasta, dtype=dtype)


def salvar_como_original(modelo, origem: Path, saida: Path):
    """Grava os pesos com os nomes que o modelo usa na memória — que são os do checkpoint oficial (especialistas
    juntos em tensores 3D) — em vez do save_pretrained, que no transformers 5 separa cada especialista. Assim o
    modelo reabilitado abre em qualquer motor que abre o original. Config, tokenizador etc. vêm da origem."""
    from fusao import Escritor
    saida = Path(saida)
    if saida.exists():
        shutil.rmtree(saida)
    W = Escritor(saida)
    vistos = set()
    for k, t in modelo.state_dict().items():
        if t.data_ptr() in vistos and k == "lm_head.weight":
            continue                                          # pesos amarrados: grava uma vez só
        vistos.add(t.data_ptr())
        W.add(k, t.detach().to("cpu").contiguous())
    W.fechar()
    for f in Path(origem).iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, saida / f.name)


def carregar_exemplos(solucoes: Path, notas: Path | None, tok, max_tok: int) -> list[dict]:
    regs = [json.loads(l) for l in Path(solucoes).read_text(encoding="utf-8").split("\n") if l.strip()]
    tabela = {}
    if notas and Path(notas).exists():
        for arq in sorted(Path(notas).glob("notas_*.pt")):
            tabela.update(torch.load(arq, weights_only=False))
    ex, com_notas = [], 0
    for r in regs:
        pi = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        ri = tok(r["resposta"], add_special_tokens=False)["input_ids"]
        ids = (pi + ri)[:max_tok]
        if len(ids) <= len(pi) + 1:
            continue
        e = {"id": r["id"], "fonte": r.get("fonte"), "ids": torch.tensor(ids), "ini": len(pi), "notas": None}
        n = tabela.get(r["id"])
        if n is not None and n[0] == len(pi) and n[3] == hashlib.md5(str(ids).encode()).hexdigest():
            e["notas"] = (n[1].long(), n[2].float())         # só usa se os tokens forem exatamente os mesmos
            com_notas += 1
        ex.append(e)
    return ex, com_notas


def _pedaco(lg, alvo, I, V, tem_notas: bool):
    """Soma da entropia cruzada (e das notas do professor) num pedaço de posições, em float32."""
    lp = lg.float().log_softmax(-1)
    ce = -lp.gather(1, alvo[:, None]).sum()
    if not tem_notas:
        return ce, ce * 0
    kd = -(V.float().softmax(-1) * lp.gather(1, I)).sum()
    return ce, kd


def perda(logits: torch.Tensor, ex: dict, alfa: float, pedaco: int = 1024) -> tuple[torch.Tensor, float, float]:
    """logits [L, V] do aluno; perda só nas palavras da resposta.

    Com vocabulários grandes (248 mil palavras no Qwen3.5/3.6) a conta em float32 de uma solução longa não caberia
    na memória: faz em pedaços de `pedaco` posições, e cada pedaço é recalculado na volta do gradiente."""
    from torch.utils.checkpoint import checkpoint
    ids, ini = ex["ids"].to(logits.device), ex["ini"]
    lg = logits[ini - 1: len(ids) - 1]                                   # prevê os tokens ini..L-1
    alvo = ids[ini:]
    tem = ex["notas"] is not None and alfa > 0
    if tem:
        I, V = ex["notas"]
        I, V = I[: len(alvo)].to(logits.device), V[: len(alvo)].to(logits.device)
    ce_t = kd_t = 0
    for a in range(0, len(alvo), pedaco):
        sl = slice(a, a + pedaco)
        args = (lg[sl], alvo[sl], I[sl] if tem else alvo[sl, None], V[sl] if tem else alvo[sl, None])
        if lg.requires_grad:
            ce, kd = checkpoint(_pedaco, *args, tem, use_reentrant=False)
        else:
            ce, kd = _pedaco(*args, tem)
        ce_t, kd_t = ce_t + ce, kd_t + kd
    n = len(alvo)
    ce_m = ce_t / n
    if not tem:
        return ce_m, ce_m.item(), float("nan")
    kd_m = kd_t / n
    return (1 - alfa) * ce_m + alfa * kd_m, ce_m.item(), kd_m.item()


@torch.no_grad()
def medir_perda(m, exs: list[dict], dev) -> float:
    m.eval()
    tot, n = 0.0, 0
    for e in exs:
        lg = m(input_ids=e["ids"][None].to(dev)).logits[0]
        c, _, _ = perda(lg, {**e, "notas": None}, 0.0)
        tot += float(c) * (len(e["ids"]) - e["ini"])
        n += len(e["ids"]) - e["ini"]
    m.train()
    return tot / max(n, 1)


def reabilitar(modelo: str, solucoes: Path, saida: Path, notas: Path | None = None, passos: int = 1000,
               acumular: int = 8, lr: float = 1e-4, rank: int = 16, alfa: float = 0.5, max_tok: int = 8192,
               especialistas: bool = False, dispositivo: str | None = None, dtype=None, log=print) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    dev = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    dt = dtype or (torch.bfloat16 if dev == "cuda" else torch.float32)
    tok = AutoTokenizer.from_pretrained(modelo)
    exs, com_notas = carregar_exemplos(solucoes, notas, tok, max_tok)
    if not exs:
        raise ValueError("nenhum exemplo de treino (solucoes.jsonl vazio?)")
    rng = random.Random(0)
    rng.shuffle(exs)
    n_val = max(1, min(64, len(exs) // 20))
    val, treino = exs[:n_val], exs[n_val:] or exs
    log(f"  reabilitação: {len(treino)} exemplos para treinar e {n_val} para conferir; {com_notas} de {len(exs)} "
        "com as notas do professor")
    m = rapido(carregar_modelo(modelo, dt).to(dev))
    m.config.use_cache = False
    antes = medir_perda(m, val, dev)
    log(f"  perda na conferência antes: {antes:.4f}")
    nomes = {n.split(".")[-1] for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)}
    alvo = [a for a in LINEARES if a in nomes]
    multimodal = any("language_model" in n for n, _ in m.named_modules())
    alvo_mods = (r".*language_model.*\.(" + "|".join(alvo) + r")$") if multimodal else alvo   # só no texto
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=alvo_mods,
                     target_parameters=ROTEADOR + (ESPECIALISTAS_3D if especialistas else []))
    pm = get_peft_model(m, cfg)
    pm.gradient_checkpointing_enable() if dev == "cuda" else None
    pm.enable_input_require_grads()
    params = [p for p in pm.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in params)
    log(f"  treinando {n_tr / 1e6:.1f} milhões de parâmetros (LoRA r={rank}; {len(alvo)} tipos de camada"
        + " + roteador" + (" + especialistas" if especialistas else "") + ")")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    aquec = max(1, passos // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / aquec) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(passos, 1)))))
    pm.train()
    t0, acc_ce, acc_kd, k = time.time(), 0.0, 0.0, 0
    # começa guardando o ponto de partida: se o treino nunca melhorar, o modelo sai como entrou (LoRA zerado)
    melhor, estado = antes, {n_: p.detach().clone() for n_, p in pm.named_parameters() if p.requires_grad}
    for passo in range(passos):
        for _ in range(acumular):
            e = treino[k % len(treino)]
            k += 1
            lg = pm(input_ids=e["ids"][None].to(dev)).logits[0]
            l, ce, kd = perda(lg, e, alfa)
            (l / acumular).backward()
            acc_ce += ce
            acc_kd += 0 if math.isnan(kd) else kd
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (passo + 1) % max(1, passos // 10) == 0 or passo + 1 == passos:
            v = medir_perda(pm, val, dev)
            n = max(1, (passo + 1) * acumular)
            marca = ""
            if v < melhor - 1e-6:
                melhor, marca = v, "  ← melhor"
                estado = {n_: p.detach().clone() for n_, p in pm.named_parameters() if p.requires_grad}
            log(f"  passo {passo + 1}/{passos} · texto {acc_ce / n:.3f} · professor {acc_kd / n:.3f} · "
                f"conferência {v:.4f}{marca} · {(time.time() - t0) / 60:.0f} min")
    with torch.no_grad():
        for n_, p in pm.named_parameters():
            if n_ in estado:
                p.copy_(estado[n_])
    pm.gradient_checkpointing_disable() if dev == "cuda" else None
    pm.eval()
    with torch.no_grad():
        amostra = val[0]["ids"][None].to(dev)
        com_lora = pm(input_ids=amostra).logits.float()
        final = pm.merge_and_unload()
        fundido = final(input_ids=amostra).logits.float()
    dif = float((com_lora - fundido).abs().max() / com_lora.abs().max().clamp(min=1e-6))
    log(f"  LoRA fundido no modelo: diferença relativa {dif:.1e}")
    if dif > (5e-2 if dt != torch.float32 else 1e-3):
        raise RuntimeError(f"fundir o LoRA mudou a saída (diferença relativa {dif:.2e}); não salvo")
    saida = Path(saida)
    salvar_como_original(final, Path(modelo), saida)
    info = {"modelo": str(modelo), "exemplos": len(treino), "com_notas": com_notas, "passos": passos,
            "lora_rank": rank, "alfa_professor": alfa, "perda_antes": antes, "perda_depois": melhor,
            "minutos": (time.time() - t0) / 60}
    (saida / "reabilitacao.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    del pm, final, m
    gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
    log(f"  reabilitação: perda {antes:.4f} → {melhor:.4f}")
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="Costureiro · reabilitação do modelo podado")
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--solucoes", required=True)
    ap.add_argument("--notas", default=None)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--passos", type=int, default=1000)
    ap.add_argument("--acumular", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alfa", type=float, default=0.5, help="peso das notas do professor (0 = só o texto)")
    ap.add_argument("--max-tok", type=int, default=8192)
    ap.add_argument("--especialistas", action="store_true",
                    help="LoRA também dentro dos especialistas (memória extra grande em modelos de dezenas de bilhões)")
    a = ap.parse_args(argv)
    print(json.dumps(reabilitar(a.modelo, Path(a.solucoes), Path(a.saida), Path(a.notas) if a.notas else None,
                                a.passos, a.acumular, a.lr, a.rank, a.alfa, a.max_tok, a.especialistas),
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
