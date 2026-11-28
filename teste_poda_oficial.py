"""O caminho inteiro no formato do checkpoint OFICIAL do Qwen3.6 (multimodal, especialistas juntos em 3D):
medir → cortar → reabilitar → salvar no mesmo formato → abre no transformers → .gguf → roda no llama.cpp.

    python teste_poda_oficial.py <pasta com tokenizer.json do Qwen> <caminho do llama-completion>
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer, Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

import exportar
import poda
import professor_mat
import reabilitar

pasta_tok, llama = Path(sys.argv[1]), sys.argv[2]
torch.manual_seed(0)
tmp = Path(tempfile.mkdtemp())
tok = AutoTokenizer.from_pretrained(pasta_tok)
E = 16
tc = dict(vocab_size=len(tok), hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
          head_dim=256, num_experts=E, num_experts_per_tok=4, moe_intermediate_size=32,
          shared_expert_intermediate_size=32, layer_types=["linear_attention"] * 3 + ["full_attention"],
          linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
          linear_conv_kernel_dim=4, mtp_num_hidden_layers=0)
cfg = Qwen3_5MoeConfig(text_config=tc, vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                                                         out_hidden_size=64, patch_size=4, spatial_merge_size=2),
                       tie_word_embeddings=False)
m = Qwen3_5MoeForConditionalGeneration(cfg).eval()
salvo = tmp / "salvo"
m.save_pretrained(salvo)
tok.save_pretrained(salvo)

# reescreve no formato oficial (especialistas juntos), como o Qwen/Qwen3.6-35B-A3B no Hugging Face
of = tmp / "oficial"
of.mkdir()
sd = {}
for f in salvo.glob("*.safetensors"):
    sd.update(load_file(str(f)))
for l in range(4):
    pre = f"model.language_model.layers.{l}.mlp.experts"
    g = torch.stack([sd.pop(f"{pre}.{j}.gate_proj.weight") for j in range(E)])
    u = torch.stack([sd.pop(f"{pre}.{j}.up_proj.weight") for j in range(E)])
    d = torch.stack([sd.pop(f"{pre}.{j}.down_proj.weight") for j in range(E)])
    sd[f"{pre}.gate_up_proj"], sd[f"{pre}.down_proj"] = torch.cat([g, u], 1).contiguous(), d.contiguous()
save_file(sd, str(of / "model.safetensors"), metadata={"format": "pt"})
for f in salvo.iterdir():
    if not f.name.endswith(".safetensors"):
        (of / f.name).write_bytes(f.read_bytes())
chaves_oficiais = set(sd)
assert "model.language_model.layers.0.mlp.experts.gate_up_proj" in chaves_oficiais

# soluções de mentira para medir e reabilitar
rng = random.Random(0)
with open(tmp / "sol.jsonl", "w") as f:
    for i in range(24):
        a, b = rng.randint(1, 50), rng.randint(1, 50)
        f.write(json.dumps({"id": f"c{i}", "fonte": "gsm8k",
                            "prompt": professor_mat.formato_aluno(tok, f"What is {a}+{b}?"),
                            "resposta": f"{a}+{b}={a + b}. \\boxed{{{a + b}}}<|im_end|>"}) + "\n")
mo = AutoModelForImageTextToText.from_pretrained(of).eval()
med = poda.medir(mo, tok, poda.ler_textos(tmp / "sol.jsonl"), log=lambda *_: None)
pp = tmp / "podado"
poda.cortar(str(of), poda.escolher(med, 8, 24), pp, log=lambda *_: None)
c = json.loads((pp / "config.json").read_text())
assert c["architectures"] == ["Qwen3_5MoeForConditionalGeneration"] and c["text_config"]["num_experts"] == 8
pr = tmp / "reab"
info = reabilitar.reabilitar(str(pp), tmp / "sol.jsonl", pr, passos=4, acumular=1, lr=1e-3, rank=4, max_tok=128,
                             log=print)
chaves = set()
for f in pr.glob("*.safetensors"):
    chaves |= set(safe_open(str(f), "pt").keys())
assert chaves == chaves_oficiais, (sorted(chaves - chaves_oficiais)[:5], sorted(chaves_oficiais - chaves)[:5])
with safe_open(str(next(pr.glob("*.safetensors"))), "pt") as f:
    pass
formas = {}
for f in pr.glob("*.safetensors"):
    s = safe_open(str(f), "pt")
    for k in s.keys():
        formas[k] = s.get_slice(k).get_shape()
assert formas["model.language_model.layers.0.mlp.experts.gate_up_proj"] == [8, 48, 64]
assert formas["model.language_model.layers.0.mlp.gate.weight"] == [8, 64]
print("reabilitado e salvo com os MESMOS nomes de tensor do checkpoint oficial (só os tamanhos mudaram)")
mr = AutoModelForImageTextToText.from_pretrained(pr).eval()
with torch.no_grad():
    assert torch.isfinite(mr(input_ids=torch.tensor([[1, 2, 3]])).logits).all()
arq = exportar.para_gguf(pr, tmp / "reab.f16.gguf", "f16")
p = subprocess.run([llama, "-m", str(arq), "-p", "What is 2+2?", "-n", "8", "--temp", "0", "-no-cnv"],
                   capture_output=True, text=True, timeout=300)
assert p.returncode == 0, (p.stdout + p.stderr)[-1500:]
print(f".gguf {arq.stat().st_size / 1e6:.1f} MB abre e gera texto no llama.cpp")
print("OK")
