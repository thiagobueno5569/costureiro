"""O professor resolve os exercícios, só as soluções certas ficam, e depois ele "anota" cada solução.

1. resolver: o professor (ex.: Qwen3.8-27B) resolve cada problema (dados_mat.treino) algumas vezes; ficam só as
   soluções conferidas (gabarito ou SymPy), a mais curta de cada problema. Saída: solucoes.jsonl com o texto já no
   formato de conversa do ALUNO (o modelo podado), para o treino usar exatamente esses tokens.
2. anotar: o professor lê cada solução inteira e guarda, em cada palavra da resposta, as 20 palavras que ele
   achava mais prováveis (com as probabilidades). Só faz sentido se professor e aluno têm o mesmo vocabulário —
   isso é conferido (tokenizer idêntico); se não for, o treino usa só o texto.

Motores: vllm (no pod, rápido) ou hf (transformers; para testes com modelos pequenos).

    python professor_mat.py resolver --professor Qwen/Qwen3.8-27B --aluno Qwen/Qwen3.6-35B-A3B --saida dados/solucoes.jsonl
    python professor_mat.py anotar --professor Qwen/Qwen3.8-27B --solucoes dados/solucoes.jsonl --saida dados/notas
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

import dados_mat

TOPK = 20


def _tok(nome):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(nome)


def mesmo_vocabulario(a: str, b: str) -> bool:
    """Professor e aluno partem o texto nas mesmas palavras (mesmos ids)?"""
    ta, tb = _tok(a), _tok(b)
    if len(ta) != len(tb):
        return False
    va, vb = ta.get_vocab(), tb.get_vocab()
    if va != vb:
        return False
    amostra = "Seja f(x) = x^2 + 3x. Então f'(x) = 2x + 3 \\boxed{2x+3} ∫ e^{-t} dt 日本 😀"
    return ta(amostra)["input_ids"] == tb(amostra)["input_ids"]


def formato_aluno(tok_aluno, enunciado: str) -> str:
    msgs = [{"role": "user", "content": enunciado}]
    try:
        return tok_aluno.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=True)
    except Exception:  # noqa: BLE001 — tokenizador sem template de conversa (modelos de teste)
        return f"<|im_start|>user\n{enunciado}<|im_end|>\n<|im_start|>assistant\n"


# ------------------------------------------------------------------------------------------------ motores
class MotorVLLM:
    def __init__(self, nome: str, max_len: int = 16384, gpu_mem: float = 0.90, fp8: bool = False):
        from vllm import LLM
        kw = {"quantization": "fp8"} if fp8 else {}              # mais rápido para gerar; as notas usam bf16
        self.llm = LLM(model=nome, max_model_len=max_len, gpu_memory_utilization=gpu_mem, max_logprobs=TOPK,
                       trust_remote_code=False, enable_prefix_caching=True, **kw)
        self.tok = self.llm.get_tokenizer()

    def gerar(self, prompts_conversa: list[str], n: int, max_novos: int, temperatura: float, semente: int) -> list[list[str]]:
        from vllm import SamplingParams
        sp = SamplingParams(n=n, max_tokens=max_novos, temperature=temperatura, top_p=0.95, seed=semente)
        msgs = [[{"role": "user", "content": p}] for p in prompts_conversa]
        outs = self.llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": True}, use_tqdm=True)
        return [[o.text if o.finish_reason == "stop" else "" for o in r.outputs] for r in outs]

    def notas(self, ids_lista: list[list[int]], inicio: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        sp = SamplingParams(max_tokens=1, prompt_logprobs=TOPK)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=i) for i in ids_lista], sp, use_tqdm=True)
        res = []
        for o, ids, ini in zip(outs, ids_lista, inicio):
            pl = o.prompt_logprobs                           # pl[p]: distribuição do token p dado os anteriores
            I = torch.zeros(len(ids) - ini, TOPK, dtype=torch.int32)
            V = torch.full((len(ids) - ini, TOPK), -1e4, dtype=torch.float16)
            for a, p in enumerate(range(ini, len(ids))):
                d = sorted(pl[p].items(), key=lambda kv: -kv[1].logprob)[:TOPK]
                for b, (tid, lp) in enumerate(d):
                    I[a, b], V[a, b] = tid, lp.logprob
            res.append((I, V))
        return res


class MotorHF:
    """Mesmo papel, com o transformers (lento; para testes)."""

    def __init__(self, nome: str, **_):
        from transformers import AutoModelForCausalLM
        self.tok = _tok(nome)
        self.m = AutoModelForCausalLM.from_pretrained(nome).eval()

    @torch.no_grad()
    def gerar(self, prompts_conversa, n, max_novos, temperatura, semente):
        torch.manual_seed(semente)
        res = []
        for p in prompts_conversa:
            x = self.tok(formato_aluno(self.tok, p), return_tensors="pt", add_special_tokens=False)
            o = self.m.generate(**x, max_new_tokens=max_novos, do_sample=temperatura > 0, temperature=temperatura or None,
                                num_return_sequences=n, pad_token_id=self.tok.eos_token_id)
            res.append([self.tok.decode(s[x["input_ids"].shape[1]:], skip_special_tokens=True) for s in o])
        return res

    @torch.no_grad()
    def notas(self, ids_lista, inicio):
        res = []
        for ids, ini in zip(ids_lista, inicio):
            lg = self.m(input_ids=torch.tensor([ids])).logits[0].float().log_softmax(-1)
            lp = lg[ini - 1: len(ids) - 1]                   # o logit da posição p-1 prevê o token p
            V, I = lp.topk(TOPK, dim=-1)
            res.append((I.int(), V.half()))
        return res


def motor(nome: str, tipo: str, **kw):
    return MotorVLLM(nome, **kw) if tipo == "vllm" else MotorHF(nome, **kw)


# ------------------------------------------------------------------------------------------------ etapas
def resolver(professor: str, aluno: str, saida: Path, itens: list[dict], tipo_motor: str = "vllm", n: int = 2,
             max_novos: int = 8192, temperatura: float = 0.6, lote: int = 512, fp8: bool = False, log=print) -> dict:
    saida = Path(saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    tok_aluno = _tok(aluno)
    M = motor(professor, tipo_motor, max_len=max_novos + 2048, fp8=fp8) if tipo_motor == "vllm" else motor(professor, tipo_motor)
    feitos = set()
    if saida.exists():                                       # retoma de onde parou
        feitos = {json.loads(l)["id"] for l in saida.read_text(encoding="utf-8").split("\n") if l.strip()}
    pend = [it for it in itens if it["id"] not in feitos]
    t0, certos, tentados = time.time(), 0, 0
    por_fonte = {}
    with saida.open("a", encoding="utf-8") as f:
        for i in range(0, len(pend), lote):
            bloco = pend[i:i + lote]
            outs = M.gerar([dados_mat.prompt(it) for it in bloco], n, max_novos, temperatura, semente=i)
            for it, cands in zip(bloco, outs):
                tentados += 1
                ok = [c for c in cands if c and dados_mat.conferir(it, c)]
                pf = por_fonte.setdefault(it["fonte"], [0, 0])
                pf[1] += 1
                if not ok:
                    continue
                pf[0] += 1
                certos += 1
                melhor = min(ok, key=len)
                eos = tok_aluno.eos_token or "<|im_end|>"
                reg = {"id": it["id"], "fonte": it["fonte"], "prompt": formato_aluno(tok_aluno, dados_mat.prompt(it)),
                       "resposta": melhor + eos, "tentativas_certas": f"{len(ok)}/{len(cands)}"}
                f.write(json.dumps(reg, ensure_ascii=False) + "\n")
            f.flush()
            log(f"  professor: {i + len(bloco)}/{len(pend)} problemas · {certos} soluções conferidas · "
                f"{(time.time() - t0) / 60:.0f} min")
    resumo = {"professor": professor, "tentados": tentados, "certos": certos,
              "por_fonte": {k: f"{a}/{b}" for k, (a, b) in por_fonte.items()}, "minutos": (time.time() - t0) / 60}
    (saida.with_suffix(".resumo.json")).write_text(json.dumps(resumo, indent=1, ensure_ascii=False), encoding="utf-8")
    return resumo


def gravar_prontas(itens: list[dict], aluno: str, saida: Path, max_tok: int = 8192, log=print) -> int:
    """Soluções já escritas (coleções abertas, conferidas de novo) → mesmo formato das do professor."""
    tok = _tok(aluno)
    eos = tok.eos_token or "<|im_end|>"
    saida = Path(saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    feitos = set()
    if saida.exists():
        feitos = {json.loads(l)["id"] for l in saida.read_text(encoding="utf-8").split("\n") if l.strip()}
    n, longas = 0, 0
    with saida.open("a", encoding="utf-8") as f:
        for it in itens:
            if it["id"] in feitos:
                continue
            pr = formato_aluno(tok, dados_mat.prompt(it))
            resp = it["solucao"] + eos
            if len(tok(pr + resp, add_special_tokens=False)["input_ids"]) > max_tok:
                longas += 1                                  # seria cortada no treino (e perderia a resposta)
                continue
            f.write(json.dumps({"id": it["id"], "fonte": it["fonte"], "prompt": pr, "resposta": resp,
                                "origem": "coleção aberta"}, ensure_ascii=False) + "\n")
            n += 1
    log(f"  soluções prontas gravadas: {n} (descartadas {longas} longas demais para {max_tok} tokens)")
    return n


def misto(professor: str, aluno: str, saida: Path, n_openmath: int = 4000, n_nemotron: int = 3000,
          n_dificeis: int = 1500, n_aime: int = 900, n_edp: int = 1500, n_pt: int = 600, max_tok: int = 8192,
          tipo_motor: str = "vllm", n: int = 2, max_novos: int = 7168, fp8: bool = False, log=print) -> dict:
    """Modo misto (o padrão): soluções prontas de coleções abertas, conferidas de novo e descontaminadas, e o
    professor escrevendo só onde ele faz mais diferença — problemas difíceis, AIME antigos, EDOs/EDPs e uma parte
    em português."""
    import random as _r
    rng = _r.Random(0)
    prontas, sobra_dificeis = dados_mat.prontas_openmath(n_openmath, log=log) if n_openmath else ([], [])
    prontas += dados_mat.prontas_nemotron(n_nemotron, log=log) if n_nemotron else []
    prontas = dados_mat.descontaminar(prontas, log=log)
    n_prontas = gravar_prontas(prontas, aluno, saida, max_tok, log)
    # o que o professor resolve
    prof = [{k: v for k, v in it.items() if k not in ("solucao",)} for it in sobra_dificeis[:n_dificeis]]
    base = dados_mat.treino(n_gsm8k=0, n_math=n_pt, n_aime=n_aime, n_numina=0, n_edp=n_edp, log=log)
    pt = []
    for it in base:
        if it["fonte"] == "math" and len(pt) < n_pt:
            pt.append({**it, "id": it["id"] + "-pt", "pt": True})
        elif it["fonte"] != "math":
            prof.append(it)
    edps = [it for it in prof if it["fonte"] == "edp"]
    for it in rng.sample(edps, min(len(edps), n_pt // 3)):
        pt.append({**it, "id": it["id"] + "-pt", "pt": True})
    prof = dados_mat.descontaminar(prof + pt, log=log)
    log(f"  o professor vai resolver {len(prof)} problemas ({sum(1 for x in prof if x.get('pt'))} em português)")
    res = resolver(professor, aluno, saida, prof, tipo_motor, n, max_novos, fp8=fp8, log=log)
    res["prontas"] = n_prontas
    Path(saida).with_suffix(".resumo.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def anotar(professor: str, solucoes: Path, saida: Path, tipo_motor: str = "vllm", max_tok: int = 12288,
           pedaco: int = 256, log=print) -> dict:
    """Notas do professor (top-20 por palavra da resposta), em pedaços .pt: {id: (inicio, ids[L,20], logp[L,20])}."""
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    regs = [json.loads(l) for l in Path(solucoes).read_text(encoding="utf-8").split("\n") if l.strip()]
    M = motor(professor, tipo_motor, max_len=max_tok + 16) if tipo_motor == "vllm" else motor(professor, tipo_motor)
    tok = M.tok
    t0 = time.time()
    for k in range(0, len(regs), pedaco):
        arq = saida / f"notas_{k // pedaco:05d}.pt"
        if arq.exists():
            continue
        bloco = regs[k:k + pedaco]
        ids_l, ini_l, ids_ok = [], [], []
        for r in bloco:
            pi = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            ri = tok(r["resposta"], add_special_tokens=False)["input_ids"]
            ids = (pi + ri)[:max_tok]
            if len(ids) <= len(pi):
                continue
            ids_l.append(ids); ini_l.append(len(pi)); ids_ok.append(r["id"])
        notas = M.notas(ids_l, ini_l)
        torch.save({i: (ini, I, V, hashlib.md5(str(ids).encode()).hexdigest())
                    for i, ini, (I, V), ids in zip(ids_ok, ini_l, notas, ids_l)}, arq)
        log(f"  notas: {min(k + pedaco, len(regs))}/{len(regs)} soluções · {(time.time() - t0) / 60:.0f} min")
    return {"solucoes": len(regs), "pedacos": len(list(saida.glob("notas_*.pt")))}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Costureiro · o professor resolve e anota exercícios de matemática")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolver")
    r.add_argument("--professor", required=True)
    r.add_argument("--aluno", required=True, help="o modelo que vai estudar (o template de conversa dele é usado)")
    r.add_argument("--saida", required=True)
    r.add_argument("--motor", default="vllm", choices=["vllm", "hf"])
    r.add_argument("--n", type=int, default=2, help="tentativas por problema")
    r.add_argument("--max-novos", type=int, default=8192)
    r.add_argument("--fp8", action="store_true", help="professor em FP8 ao gerar (mais rápido)")
    for f, d in [("gsm8k", 2000), ("math", 3000), ("aime", 900), ("numina", 2000), ("edp", 1500)]:
        r.add_argument(f"--n-{f}", type=int, default=d)
    mi = sub.add_parser("misto", help="soluções prontas conferidas + professor nos difíceis, EDPs e português")
    mi.add_argument("--professor", required=True)
    mi.add_argument("--aluno", required=True)
    mi.add_argument("--saida", required=True)
    mi.add_argument("--motor", default="vllm", choices=["vllm", "hf"])
    mi.add_argument("--n", type=int, default=2)
    mi.add_argument("--max-novos", type=int, default=7168)
    mi.add_argument("--max-tok", type=int, default=8192)
    mi.add_argument("--fp8", action="store_true")
    for f, d in [("openmath", 4000), ("nemotron", 3000), ("dificeis", 1500), ("aime", 900), ("edp", 1500), ("pt", 600)]:
        mi.add_argument(f"--n-{f}", type=int, default=d)
    a = sub.add_parser("anotar")
    a.add_argument("--professor", required=True)
    a.add_argument("--solucoes", required=True)
    a.add_argument("--saida", required=True)
    a.add_argument("--motor", default="vllm", choices=["vllm", "hf"])
    v = sub.add_parser("vocabulario")
    v.add_argument("a"); v.add_argument("b")
    x = ap.parse_args(argv)
    if x.cmd == "resolver":
        itens = dados_mat.treino(x.n_gsm8k, x.n_math, x.n_aime, x.n_numina, x.n_edp)
        print(json.dumps(resolver(x.professor, x.aluno, Path(x.saida), itens, x.motor, x.n, x.max_novos, fp8=x.fp8), indent=1))
    elif x.cmd == "misto":
        print(json.dumps(misto(x.professor, x.aluno, Path(x.saida), x.n_openmath, x.n_nemotron, x.n_dificeis, x.n_aime,
                               x.n_edp, x.n_pt, x.max_tok, x.motor, x.n, x.max_novos, x.fp8), indent=1))
    elif x.cmd == "anotar":
        print(json.dumps(anotar(x.professor, Path(x.solucoes), Path(x.saida), x.motor), indent=1))
    else:
        ok = mesmo_vocabulario(x.a, x.b)
        print("mesmo vocabulário" if ok else "vocabulários diferentes")
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
