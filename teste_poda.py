"""Testes da poda (poda.py) com um Qwen3.5-MoE minúsculo — a mesma arquitetura do Qwen3.6-35B-A3B.

1. Cortar especialistas que o roteador nunca escolhe não muda a saída (o roteador renormaliza entre os top-k).
2. Cortar neurônios mortos (coluna de saída zerada) não muda a saída.
3. A medição dá saliência ~0 a especialistas nunca escolhidos e a neurônios mortos (são os primeiros a sair).
4. Uma poda de verdade (metade) gera um modelo que abre, roda e tem a config certa.
"""
import json
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

import poda

torch.manual_seed(0)
tmp = Path(tempfile.mkdtemp())
TEXTOS = ["Problem: 12 + 30 = ?\nSolution: 12 + 30 = 42. Answer: 42",
          "Problem: solve y' = 2y, y(0)=1.\nSolution: y = exp(2x). Answer: exp(2*x)",
          "Problem: 7 * 6 = ?\nSolution: 7 * 6 = 42. Answer: 42"] * 4

t = Tokenizer(models.BPE(unk_token="<unk>"))
t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
t.train_from_iterator(TEXTOS * 20, trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
TOK = PreTrainedTokenizerFast(tokenizer_object=t)

E, K, I = 16, 4, 32
cfg = Qwen3_5MoeTextConfig(vocab_size=320, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                           num_key_value_heads=2, head_dim=16, num_experts=E, num_experts_per_tok=K,
                           moe_intermediate_size=I, shared_expert_intermediate_size=32,
                           layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                           linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                           linear_value_head_dim=16, linear_conv_kernel_dim=4, max_position_embeddings=512,
                           tie_word_embeddings=False)
m = Qwen3_5MoeForCausalLM(cfg).eval()
with torch.no_grad():
    for p in m.parameters():                                 # pesos com escala parecida com a de um modelo treinado
        if p.ndim >= 2:
            p.normal_(0, 0.05)
    blocos = list(poda.blocos_moe(m))
    assert len(blocos) == 4, len(blocos)
    NEUR_MORTOS = list(range(24, 32))
    for _, exp, gate in blocos:
        exp.down_proj[:, :, NEUR_MORTOS] = 0                 # estes neurônios não contribuem com nada
pa = tmp / "orig"
m.save_pretrained(pa)
TOK.save_pretrained(pa)
# 3 tokens × top-4 = no máximo 12 dos 16 especialistas por camada: ao menos 4 nunca são escolhidos nesta entrada
ids = TOK(TEXTOS[1], return_tensors="pt")["input_ids"][:, :3]
with torch.no_grad():
    ref = m(input_ids=ids).logits

# 3. medição
med_ids = poda.Medidor(m)
with torch.no_grad():
    m(input_ids=ids)
med_ids.remover()
med = med_ids.resultado()
nao_usados = []
for l in range(4):
    r = med[l]
    nunca = r["freq"] == 0
    assert int(nunca.sum()) >= 4, int(nunca.sum())
    assert float(r["reap"][nunca].abs().max()) == 0
    assert float(r["reap"][~nunca].min()) > 0
    assert float(r["neur"][~nunca][:, NEUR_MORTOS].abs().max()) == 0
    assert float(r["neur"][~nunca][:, :24].max()) > 0
    nao_usados.append(int(nunca.sum()))
print("medição: especialistas nunca escolhidos e neurônios mortos têm saliência 0")
from reabilitar import rapido
mg = rapido(AutoModelForCausalLM.from_pretrained(pa).eval())
assert mg.config._experts_implementation == "grouped_mm"
med_g = poda.Medidor(mg)
with torch.no_grad():
    assert float((mg(input_ids=ids).logits - ref).abs().max()) < 1e-4
med_g.remover()
rg = med_g.resultado()
for l in range(4):
    assert torch.equal(rg[l]["freq"], med[l]["freq"]) and torch.allclose(rg[l]["reap"], med[l]["reap"], rtol=1e-4)
print("medição igual com os especialistas rodando todos de uma vez (grouped_mm)")
print(poda.resumo_medida(med))
N = E - min(nao_usados)

# 1 + 2. corte exato: ficam só os escolhidos (e os neurônios vivos)
esc = poda.escolher(med, N, 24)
for l in range(4):
    assert set(torch.where(med[l]["freq"] > 0)[0].tolist()) <= set(esc[l]["especialistas"].tolist())
    for j, x in zip(esc[l]["especialistas"].tolist(), esc[l]["neuronios"].tolist()):
        if med[l]["freq"][j] > 0:                            # nos usados, só os neurônios vivos ficam
            assert sorted(x) == list(range(24)), (l, j, x)
pc = tmp / "podado"
info = poda.cortar(str(pa), esc, pc, log=lambda *_: None)
mc = AutoModelForCausalLM.from_pretrained(pc).eval()
c2 = json.loads((pc / "config.json").read_text())
assert c2["num_experts"] == N and c2["moe_intermediate_size"] == 24, c2
with torch.no_grad():
    out = mc(input_ids=ids).logits
err = float((out - ref).abs().max())
print(f"corte de {E - N} especialistas nunca escolhidos + 8 neurônios mortos: erro máximo {err:.2e}")
assert err < 1e-4, err
assert info["parametros_depois"] < info["parametros_antes"]

# 1b. o mesmo corte no formato do checkpoint oficial do Qwen3.6 (especialistas juntos em tensores 3D)
from safetensors.torch import load_file, save_file
pf = tmp / "orig_fundido"
pf.mkdir()
sd = {}
for f in pa.glob("*.safetensors"):
    sd.update(load_file(str(f)))
fund = {}
for l in range(4):
    pre = f"model.layers.{l}.mlp.experts"
    g = torch.stack([sd.pop(f"{pre}.{j}.gate_proj.weight") for j in range(E)])
    u = torch.stack([sd.pop(f"{pre}.{j}.up_proj.weight") for j in range(E)])
    d = torch.stack([sd.pop(f"{pre}.{j}.down_proj.weight") for j in range(E)])
    fund[f"{pre}.gate_up_proj"] = torch.cat([g, u], dim=1).contiguous()   # [E, 2I, H]
    fund[f"{pre}.down_proj"] = d.contiguous()                             # [E, H, I]
sd.update(fund)
save_file(sd, str(pf / "model.safetensors"), metadata={"format": "pt"})
for f in pa.iterdir():
    if not f.name.endswith(".safetensors"):
        (pf / f.name).write_bytes(f.read_bytes())
mf = AutoModelForCausalLM.from_pretrained(pf).eval()
with torch.no_grad():
    assert float((mf(input_ids=ids).logits - ref).abs().max()) < 1e-5     # o formato junto abre igual
pcf = tmp / "podado_fundido"
poda.cortar(str(pf), esc, pcf, log=lambda *_: None)
with torch.no_grad():
    errf = float((AutoModelForCausalLM.from_pretrained(pcf).eval()(input_ids=ids).logits - ref).abs().max())
print(f"mesmo corte no formato junto (o do Qwen3.6 oficial): erro máximo {errf:.2e}")
assert errf < 1e-4, errf

# 4. poda de verdade (6 de 16), medindo em vários textos
med_t = poda.medir(m, TOK, TEXTOS, log=lambda *_: None)
assert med_t["_info"]["textos"] == len(TEXTOS)
esc2 = poda.escolher(med_t, 6)
pd = tmp / "metade"
poda.cortar(str(pa), esc2, pd, log=print)
md = AutoModelForCausalLM.from_pretrained(pd).eval()
with torch.no_grad():
    o2 = md(input_ids=ids).logits
assert torch.isfinite(o2).all()
assert json.loads((pd / "config.json").read_text())["num_experts"] == 6
assert md.config.num_experts_per_tok == 4
print("poda de verdade (6 de 16): abre, roda e a saída é finita")
print("OK")

# 5. checkpoint multimodal (texto + visão, como o Qwen3.6 oficial) → modelo só de texto, mesma saída
from transformers import AutoModelForImageTextToText, Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration
tc = cfg.to_dict()
for k in ("architectures", "model_type", "transformers_version", "dtype", "torch_dtype"):
    tc.pop(k, None)
mmc = Qwen3_5MoeConfig(text_config=tc, vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                                                         out_hidden_size=64, patch_size=4, spatial_merge_size=2),
                       tie_word_embeddings=False)
mm = Qwen3_5MoeForConditionalGeneration(mmc).eval()
pmm = tmp / "multimodal"
mm.save_pretrained(pmm)
TOK.save_pretrained(pmm)
with torch.no_grad():
    ref_mm = mm(input_ids=ids).logits
med_mm = poda.Medidor(mm)
with torch.no_grad():
    mm(input_ids=ids)
med_mm.remover()
r_mm = med_mm.resultado()
N_mm = E - min(int((r_mm[l]["freq"] == 0).sum()) for l in r_mm)
pmt = tmp / "multimodal_podado"
info_mm = poda.cortar(str(pmm), poda.escolher(r_mm, N_mm), pmt, so_texto=True, log=lambda *_: None)
c_mm = json.loads((pmt / "config.json").read_text())
assert c_mm["architectures"] == ["Qwen3_5MoeForCausalLM"] and c_mm["model_type"] == "qwen3_5_moe_text"
assert info_mm["visao"] == "removida" and c_mm["num_experts"] == N_mm
mt = AutoModelForCausalLM.from_pretrained(pmt).eval()
with torch.no_grad():
    err_mm = float((mt(input_ids=ids).logits - ref_mm).abs().max())
print(f"multimodal → só texto, com {E - N_mm} especialistas cortados: {type(mt).__name__}, erro máximo {err_mm:.2e}")
assert err_mm < 1e-4
print("OK (multimodal)")
