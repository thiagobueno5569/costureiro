"""Poda → .gguf → llama.cpp, com um Qwen3.5-MoE minúsculo (a arquitetura do Qwen3.6-35B-A3B).

Precisa de um tokenizador Qwen de verdade (o conversor só aceita tokenizadores que conhece) e de um llama.cpp
compilado. Uso:
    python teste_poda_gguf.py <pasta com tokenizer.json do Qwen> <caminho do llama-completion>
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

import exportar
import poda

pasta_tok, llama = Path(sys.argv[1]), sys.argv[2]
torch.manual_seed(0)
tmp = Path(tempfile.mkdtemp())
tok = AutoTokenizer.from_pretrained(pasta_tok)
cfg = Qwen3_5MoeTextConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                           num_key_value_heads=2, head_dim=256,  # como no Qwen3.6 real (a divisão do mrope depende disso)
                           num_experts=16, num_experts_per_tok=4,
                           moe_intermediate_size=32, shared_expert_intermediate_size=32,
                           layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                           linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                           linear_value_head_dim=16, linear_conv_kernel_dim=4, max_position_embeddings=512,
                           tie_word_embeddings=False, mtp_num_hidden_layers=0)
m = Qwen3_5MoeForCausalLM(cfg).eval()
pa = tmp / "orig"
m.save_pretrained(pa)
tok.save_pretrained(pa)
textos = ["Problem: 12 + 30 = ?\nSolution: 42", "Solve y' = 2y.\nSolution: y = C exp(2x)"] * 3
med = poda.medir(m, tok, textos, log=lambda *_: None)
pp = tmp / "podado"
poda.cortar(str(pa), poda.escolher(med, 8, 24), pp)
assert json.loads((pp / "config.json").read_text())["num_experts"] == 8
arq = exportar.para_gguf(pp, tmp / "podado.f16.gguf", "f16")
print(".gguf:", arq, f"{arq.stat().st_size / 1e6:.1f} MB")
p = subprocess.run([llama, "-m", str(arq), "-p", "Problem: 2 + 2 =", "-n", "12", "--temp", "0", "-no-cnv"],
                   capture_output=True, text=True, timeout=300)
saida = (p.stdout + p.stderr)
print(saida[-800:])
assert p.returncode == 0, "llama.cpp falhou"
from gguf import GGUFReader
campos = GGUFReader(str(arq)).fields
valor = lambda k: int(campos[k].parts[campos[k].data[0]][0])
assert valor("qwen35moe.expert_count") == 8 and valor("qwen35moe.expert_feed_forward_length") == 24
print("no .gguf: 8 especialistas por camada (eram 16), 24 neurônios cada (eram 32)")
print("OK: o modelo podado abre e gera texto no llama.cpp")
