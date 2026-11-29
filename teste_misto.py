"""Modo misto (professor_mat.misto) com coleções e professor de mentira: prontas conferidas entram, longas e
contaminadas saem, o professor recebe difíceis + AIME + EDPs + parte em português, e retomar não duplica."""
import json
import tempfile
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

import dados_mat
import edp
import professor_mat

tmp = Path(tempfile.mkdtemp())
t = Tokenizer(models.BPE(unk_token="<unk>"))
t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
t.train_from_iterator(["abc 123 boxed think"] * 10, trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<|im_end|>"],
                                                                         initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
TOK = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>")
pa = tmp / "aluno"
TOK.save_pretrained(pa)
(pa / "config.json").write_text("{}")

PROVA = "Find the number of ordered pairs of positive integers a b with a plus b equal to one thousand exactly"
sol = lambda r: f"thinking...\n</think>\n\nSo \\boxed{{{r}}}"
prontas = [{"id": f"omr-{i}", "fonte": "openmath", "enunciado": f"Compute {i} plus {i}.", "gabarito": str(2 * i),
            "solucao": sol(2 * i)} for i in range(10)]
prontas.append({"id": "omr-longa", "fonte": "openmath", "enunciado": "Long one.", "gabarito": "1",
                "solucao": "x " * 5000 + sol(1)})
prontas.append({"id": "omr-prova", "fonte": "openmath", "enunciado": PROVA + ".", "gabarito": "7", "solucao": sol(7)})
dificeis = [{"id": f"omr-d{i}", "fonte": "openmath", "enunciado": f"Hard {i} times 3?", "gabarito": str(3 * i),
             "solucao": sol(3 * i), "taxa_72b": 0.1} for i in range(5)]
dados_mat.prontas_openmath = lambda n, **k: (prontas[:n], dificeis)
dados_mat.prontas_nemotron = lambda n, **k: [{"id": "nmv2-0", "fonte": "nemotron", "enunciado": "Compute 5 plus 6.",
                                              "gabarito": "11", "solucao": sol(11)}][:n]
math_tr = [{"id": f"math-a-{i}", "fonte": "math", "enunciado": f"Solve x = {i}.", "gabarito": str(i)} for i in range(6)]
aime_tr = [{"id": f"aime-{i}", "fonte": "aime_antigo", "enunciado": f"AIME old {i}?", "gabarito": str(i)} for i in range(3)]
dados_mat.treino = lambda n_gsm8k, n_math, n_aime, n_numina, n_edp, **k: (
    math_tr[:n_math] + aime_tr[:n_aime] + [dict(p, fonte="edp") for p in edp.problemas(n_edp, 5)])
dados_mat.teste = lambda pr, n=None: [{"enunciado": PROVA}] if pr == "aime_2025" else []

recebidos = []


class Falso:
    tok = TOK

    def gerar(self, ps, n, *_a, **_k):
        out = []
        for p in ps:
            recebidos.append(p)
            it = next(x for x in todos if dados_mat.prompt(x) == p)
            if it["fonte"] == "edp":
                out.append([f"\\boxed{{{it['ref']}}}"] * n)
            else:
                out.append([f"... \\boxed{{{it['gabarito']}}}", "\\boxed{errado}"])
        return out


todos = []
_orig_resolver = professor_mat.resolver


def resolver_espiao(professor, aluno, saida, itens, *a, **k):
    todos.extend(itens)
    return _orig_resolver(professor, aluno, saida, itens, *a, **k)


professor_mat.resolver = resolver_espiao
professor_mat.motor = lambda *a, **k: Falso()
saida = tmp / "sol.jsonl"
res = professor_mat.misto("falso", str(pa), saida, n_openmath=12, n_nemotron=1, n_dificeis=3, n_aime=3, n_edp=6,
                          n_pt=4, max_tok=2000, tipo_motor="hf", log=print)
regs = [json.loads(l) for l in saida.read_text().split("\n") if l.strip()]
ids = [r["id"] for r in regs]
assert len(ids) == len(set(ids))
assert "omr-longa" not in ids and "omr-prova" not in ids
assert sum(1 for r in regs if r.get("origem") == "coleção aberta") == 11          # 10 + nemotron
assert {f"omr-d{i}" for i in range(3)} <= set(ids)                               # difíceis refeitos pelo professor
assert sum(1 for i in ids if i.startswith("aime-")) == 3
assert sum(1 for r in regs if r["fonte"] == "edp") >= 6
pts = [r for r in regs if r["id"].endswith("-pt")]
assert len(pts) >= 4 and all("português" in r["prompt"] for r in pts)
assert all("\\boxed{errado}" not in r["resposta"] for r in regs)
print(f"misto: {len(regs)} soluções ({res['prontas']} prontas da coleção após tirar 1 longa e 1 contaminada; "
      f"{len(regs) - 11} do professor, {len(pts)} em português)")
n_antes = len(regs)
professor_mat.misto("falso", str(pa), saida, n_openmath=12, n_nemotron=1, n_dificeis=3, n_aime=3, n_edp=6, n_pt=4,
                    max_tok=2000, tipo_motor="hf", log=lambda *_: None)
assert len([l for l in saida.read_text().split("\n") if l.strip()]) == n_antes
print("retomar não duplica nada")
print("OK")
