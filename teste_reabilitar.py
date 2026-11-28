"""Ponta a ponta (modelos minúsculos): ensinar → podar (piora) → professor anota → reabilitar (recupera) → .gguf-ready.

Também confere o filtro do professor (professor_mat.resolver): só soluções certas, a mais curta de cada problema.
"""
import json
import random
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

import poda
import professor_mat
import reabilitar

torch.manual_seed(0)
rng = random.Random(0)
tmp = Path(tempfile.mkdtemp())

# --- dados: contas com solução (o "assunto" do modelo)
probs = []
for i in range(120):
    a, b = rng.randint(1, 40), rng.randint(1, 40)
    probs.append({"id": f"c{i}", "fonte": "gsm8k", "enunciado": f"What is {a} + {b}?", "gabarito": str(a + b),
                  "sol": f"{a} + {b} = {a + b}. \\boxed{{{a + b}}}"})
t = Tokenizer(models.BPE(unk_token="<unk>"))
t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
t.train_from_iterator([p["enunciado"] + p["sol"] for p in probs] * 5 + ["<|im_start|>user\nassistant<|im_end|>"],
                      trainers.BpeTrainer(vocab_size=400, special_tokens=["<unk>", "<|im_end|>"],
                                          initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
TOK = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>")

# --- filtro do professor, com um motor de mentira (2 tentativas: uma errada e uma certa, ou duas certas)
class Falso:
    tok = TOK
    def gerar(self, ps, n, *_a, **_k):
        out = []
        for p in ps:
            pr = next(x for x in probs if x["enunciado"] in p)
            certa = pr["sol"]
            out.append([f"<think>hmm</think> \\boxed{{{int(pr['gabarito']) + 1}}}", certa] if pr["id"] != "c0"
                       else [certa + " (long " + "x" * 50 + ")", certa])
        return out
professor_mat.motor = lambda *a, **k: Falso()
pa = tmp / "aluno"
TOK.save_pretrained(pa)
(pa / "config.json").write_text("{}")
res = professor_mat.resolver("falso", str(pa), tmp / "sol.jsonl", probs, tipo_motor="hf", n=2, log=lambda *_: None)
regs = [json.loads(l) for l in (tmp / "sol.jsonl").read_text().split("\n") if l.strip()]
assert res["certos"] == len(probs) == len(regs)
assert all("\\boxed{" + p["gabarito"] + "}" in r["resposta"] for p, r in zip(probs, regs))
assert regs[0]["resposta"].startswith(probs[0]["sol"]) and "long" not in regs[0]["resposta"]   # a mais curta
assert regs[1]["tentativas_certas"] == "1/2"
print("filtro do professor: só as certas ficam, a mais curta de cada problema; retomada:",
      professor_mat.resolver("falso", str(pa), tmp / "sol.jsonl", probs, "hf", log=lambda *_: None)["tentados"], "refeitos")

# --- modelo que aprendeu o assunto
cfg = Qwen3_5MoeTextConfig(vocab_size=len(TOK), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                           num_key_value_heads=2, head_dim=16, num_experts=16, num_experts_per_tok=2,
                           moe_intermediate_size=32, shared_expert_intermediate_size=16,
                           layer_types=["linear_attention", "full_attention"], linear_num_key_heads=2,
                           linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                           linear_conv_kernel_dim=4, tie_word_embeddings=False)
m = Qwen3_5MoeForCausalLM(cfg)
opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
exs, _ = reabilitar.carregar_exemplos(tmp / "sol.jsonl", None, TOK, 256)
m.train()
for passo in range(900):
    e = exs[passo % len(exs)]
    l, _, _ = reabilitar.perda(m(input_ids=e["ids"][None]).logits[0], e, 0.0)
    l.backward(); opt.step(); opt.zero_grad()
m.eval()
po = tmp / "original"
m.save_pretrained(po)
TOK.save_pretrained(po)
base = reabilitar.medir_perda(m, exs[:30], "cpu")

# --- professor (o original inteiro) anota as soluções
professor_mat.motor = lambda nome, tipo, **k: professor_mat.MotorHF(nome)
professor_mat.anotar(str(po), tmp / "sol.jsonl", tmp / "notas", "hf", log=lambda *_: None)

# --- poda: metade dos especialistas
med = poda.medir(m, TOK, [TOK.decode(e["ids"]) for e in exs[:60]], log=lambda *_: None)
pp = tmp / "podado"
poda.cortar(str(po), poda.escolher(med, 4), pp, log=lambda *_: None)   # fica 1/4
mp = AutoModelForCausalLM.from_pretrained(pp).eval()
podado = reabilitar.medir_perda(mp, exs[:30], "cpu")
print(f"perda: original {base:.3f} → podado {podado:.3f}")
assert podado > base

# --- reabilitação (com as notas do professor)
info = reabilitar.reabilitar(str(pp), tmp / "sol.jsonl", tmp / "reab", notas=tmp / "notas", passos=120, acumular=2,
                             lr=1e-3, rank=8, alfa=0.5, max_tok=256, especialistas=True, log=lambda *_: None)
assert info["com_notas"] == len(regs), info   # todas as soluções com as notas do professor (mesmo vocabulário)
mr = AutoModelForCausalLM.from_pretrained(tmp / "reab").eval()
reab = reabilitar.medir_perda(mr, exs[:30], "cpu")
print(f"depois da reabilitação: {reab:.3f}  (notas do professor em {info['com_notas']} exemplos)")
assert reab < podado
c = json.loads((tmp / "reab" / "config.json").read_text())
assert c["num_experts"] == 4                                  # continua podado (a reabilitação não desfaz o corte)
assert (tmp / "reab" / "poda.json").exists()                 # o .gguf sabe que o MTP foi removido
print("OK")
