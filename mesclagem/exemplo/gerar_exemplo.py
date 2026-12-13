"""Gera mesclagem/exemplo/proveniencia.json: dados SIMULADOS, só para mostrar o painel."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mesclagem import proveniencia
from mesclagem.pilha import Pilha

CFG = {
 "Qwen/Qwen2.5-1.5B-Instruct": dict(hidden_size=1536, num_hidden_layers=28, num_attention_heads=12, num_key_value_heads=2, intermediate_size=8960),
 "Qwen/Qwen2.5-Math-1.5B-Instruct": dict(hidden_size=1536, num_hidden_layers=28, num_attention_heads=12, num_key_value_heads=2, intermediate_size=8960),
 "Qwen/Qwen2.5-Coder-1.5B-Instruct": dict(hidden_size=1536, num_hidden_layers=28, num_attention_heads=12, num_key_value_heads=2, intermediate_size=8960),
 "HuggingFaceTB/SmolLM2-1.7B-Instruct": dict(hidden_size=2048, num_hidden_layers=24, num_attention_heads=32, num_key_value_heads=32, intermediate_size=8192),
}
proveniencia._cfg = lambda n: CFG[n]
p = Pilha("exemplo", "Qwen/Qwen2.5-1.5B-Instruct", tarefas={"matemática": [], "programação": [], "conversa": []})
p.criado = "2026-12-13 15:00"
def med(tarefa, sem, com, ctrl, g, motivo, curva, n):
    outras = {"matemática": 0.71, "programação": 0.64, "conversa": 0.88}
    return {"tarefa": tarefa, "bpc_sem": {**outras, tarefa: sem}, "bpc_com": {**outras, tarefa: com},
            "bpc_controle": {**outras, tarefa: ctrl}, "portao_medio": {**{k: 0.06 for k in outras}, tarefa: g},
            "ganho": sem - com, "ganho_controle": sem - ctrl, "motivo": motivo, "parametros_treinados": n,
            "curva": [{"epoca": i + 1, "treino": v + .03, "teste": v} for i, v in enumerate(curva)], "quando": "2026-12-13 14:40"}
c = p.adicionar("Qwen/Qwen2.5-Math-1.5B-Instruct", 11, 16, 11, "sobrepor", "matemática", nome="raciocínio do Math")
c.estado = "cristalizado"; c.medidas = med("matemática", .714, .662, .701, .94,
    "ganhou 0,052 bits/caractere em matemática, 0,039 a mais que o controle (exemplo simulado)", [.69, .671, .662], 6_300_000)
c = p.adicionar("Qwen/Qwen2.5-Coder-1.5B-Instruct", 8, 13, 9, "adicionar", "programação", nome="código do Coder")
c.estado = "cristalizado"; c.medidas = med("programação", .642, .611, .628, .58,
    "ganhou 0,031 bits/caractere em programação, 0,017 a mais que o controle (exemplo simulado)", [.63, .617, .611], 5_100_000)
c = p.adicionar("HuggingFaceTB/SmolLM2-1.7B-Instruct", 9, 13, 14, "adicionar", "conversa", nome="estilo do SmolLM")
c.estado = "turvo"; c.medidas = med("conversa", .881, .866, .864, .41,
    "ganho em conversa (0,015) não passou do controle (0,017): o ganho vinha do tradutor treinado, não da outra IA (exemplo simulado)", [.874, .868, .866], 7_900_000)
c = p.adicionar("Qwen/Qwen2.5-Math-1.5B-Instruct", 20, 23, 21, "adicionar", "matemática", nome="contas finais do Math")
d = proveniencia.montar(p, simulado=True)
d["traco_prompt"] = "Derive f(x) = x³ + 2x e escreva uma função em Python que calcule f'(x)."
pedacos = [("A derivada é ", {}), ("f'(x) = ", {"c1": .7}), ("3x²", {"c1": .96}), (" + 2", {"c1": .92}), (".", {}),
           (" Pela regra da potência, ", {"c1": .81}), ("x³ vira 3x²", {"c1": .95}), (" e 2x vira 2.\n\n", {"c1": .74}),
           ("```python\n", {"c2": .88}), ("def derivada(x):\n", {"c2": .93}), ("    return ", {"c2": .9}),
           ("3 * x ** 2", {"c2": .62, "c1": .71}), (" + 2\n", {"c2": .86}), ("```", {"c2": .8})]
d["traco"] = [{"texto": t, "portoes": {"c1": 0.04, "c2": 0.05, **g}} for t, g in pedacos]
proveniencia.salvar(d, Path(__file__).with_name("proveniencia.json"))
print("ok", len(d["camadas"]), [x["fracao"] for x in d["composicao"]])
