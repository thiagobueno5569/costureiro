"""Teste da Mesclagem, sem internet e sem placa de vídeo (IAs minúsculas criadas aqui).

    python teste_mesclagem.py

Confere:
  1. a pilha salva e abre igual, e acha camadas fora do lugar;
  2. um cristal "adicionar" recém-criado não muda nada (a IA nasce igual à base);
  3. "sobrepor" com a própria base, tradutor identidade e portão aberto devolve exatamente a base (os ganchos estão certos);
  4. o tradutor universal recupera a mudança de base: IAs que são a mesma em bases diferentes se traduzem com R² ≈ 1,
     inclusive por uma IA que entrou depois no atlas, e entre dimensões diferentes;
  5. cristalizar de ponta a ponta entre IAs de tamanhos e tokenizers diferentes (treino, controle, veredito, arquivos);
  6. a proveniência e o painel (servidor e rotas);
  7. selar: recusa o que não cabe num modelo comum e, quando cabe, a fusão devolve o modelo certo;
  8. as sugestões do mapa ficam dentro das camadas;
  9. o treino pelo painel: criar, adicionar, ajustar, cristalizar com passos ao vivo, parar, mapa e sugestões.
"""
import json
import random
import shutil
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch
from safetensors.torch import load_file, save_file

import fusao
import nucleo
from mesclagem import espaco, mapa, proveniencia, selar
from mesclagem.cristalizar import cristalizar
from mesclagem.ia import IAMesclada
from mesclagem.pilha import Cristal, Pilha

torch.manual_seed(0)
TMP = Path(tempfile.mkdtemp(prefix="mesclagem_"))
ok = 0


def confere(cond, msg):
    global ok
    if not cond:
        raise AssertionError(msg)
    ok += 1
    print(f"  ok  {msg}")


# ------------------------------------------------------------------ IAs minúsculas
def tokenizador(n, amostra):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.train_from_iterator(amostra, trainers.BpeTrainer(vocab_size=n, special_tokens=["[UNK]"],
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return PreTrainedTokenizerFast(tokenizer_object=t, eos_token="[UNK]")


rng = random.Random(0)
MAT = "\n".join(f"A derivada de {a}x^{b} é {a * b}x^{b - 1}. Logo {a}+{b} = {a + b} e {a}*{b} = {a * b}."
                for a, b in ((rng.randint(2, 9), rng.randint(2, 6)) for _ in range(500)))
COD = "\n".join(f"def f{i}(x, y):\n    return x {'+-*'[i % 3]} y * {i % 7}\n" for i in range(500))
for nome, txt in (("matematica", MAT), ("programacao", COD)):
    (TMP / "textos" / nome).mkdir(parents=True)
    (TMP / "textos" / nome / "a.txt").write_text(txt, encoding="utf-8")

TOK_A = tokenizador(300, [MAT[:20000], COD[:20000]] * 3)
TOK_B = tokenizador(400, [COD[:20000], MAT[:20000]] * 3)     # outro tokenizer, outro tamanho


def criar(pasta, tok, d, n, semente):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(semente)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=d, num_hidden_layers=n, num_attention_heads=4,
                                     num_key_value_heads=2, intermediate_size=2 * d, tie_word_embeddings=True)).eval()
    with torch.no_grad():
        for k, p in m.named_parameters():
            if "norm" in k:
                p.copy_(0.5 + torch.rand_like(p))
            if k.endswith("bias"):
                p.normal_(0, 0.1)
            if "embed_tokens" in k:
                p.mul_(30)
    m.save_pretrained(pasta); tok.save_pretrained(pasta)
    return str(pasta)


def em_outra_base(pa: Path, destino: Path, R: torch.Tensor, s: float):
    """O mesmo modelo de `pa`, escrito na base y = s·x·R (como no teste_fusao)."""
    sd = load_file(str(pa / "model.safetensors"))
    novo = {"model.embed_tokens.weight": s * sd["model.embed_tokens.weight"] @ R}
    for k, v in sd.items():
        if ".layers." not in k:
            continue
        l = k.split(".layers.")[1].split(".")[0]
        nome = k.split(f".layers.{l}.")[1]
        g1, g2 = sd[f"model.layers.{l}.input_layernorm.weight"], sd[f"model.layers.{l}.post_attention_layernorm.weight"]
        papel = fusao._papel(nome)
        if papel in ("norma1", "norma2"):
            novo[k] = torch.ones_like(v)
        elif papel == "entrada":
            novo[k] = (v * (g1 if nome.startswith("self_attn.") else g2)) @ R
        elif papel == "saida":
            novo[k] = s * (R.T @ v)
        else:
            novo[k] = v
    novo["model.norm.weight"] = torch.ones_like(sd["model.norm.weight"])
    novo["lm_head.weight"] = (sd.get("lm_head.weight", sd["model.embed_tokens.weight"]) * sd["model.norm.weight"]) @ R
    destino.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in novo.items()}, str(destino / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((pa / "config.json").read_text()); cfg["tie_word_embeddings"] = False
    (destino / "config.json").write_text(json.dumps(cfg))
    TOK_A.save_pretrained(destino)
    return str(destino)


A = criar(TMP / "ia_A", TOK_A, 64, 6, 1)                    # base
B = criar(TMP / "ia_B", TOK_B, 48, 5, 2)                    # doadora diferente (dimensão, camadas, tokenizer)
R, _ = torch.linalg.qr(torch.randn(64, 64))
C = em_outra_base(Path(A), TMP / "ia_C", R, 1.7)           # a mesma A, noutra base
TAREFAS = {"matemática": [str(TMP / "textos" / "matematica")], "programação": [str(TMP / "textos" / "programacao")]}
FRASE = "A derivada de 3x^2 é 6x. def f(x, y): return x + y"


def logits_base(texto):
    tok, m = nucleo.carregar_modelo(A)
    ids = tok(texto, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        return ids, m(torch.tensor([ids])).logits[0].float()


# ------------------------------------------------------------------ 1. pilha
print("1. pilha")
p = Pilha("t1", A, tarefas=TAREFAS)
c1 = p.adicionar(B, 1, 3, 2, "adicionar", "matemática")
c2 = p.adicionar(C, 2, 3, 2, "sobrepor", "programação")
p.salvar(TMP / "mesclas" / "t1")
q = Pilha.abrir(TMP / "mesclas" / "t1")
confere([c.__dict__ for c in q.cristais] == [c.__dict__ for c in p.cristais] and q.base == A, "salva e abre igual")
confere(c2.cobre == 2 and c2.fim_na_base == 3, "sobrepor cobre o mesmo número de camadas do bloco")
p.adicionar(B, 3, 9, 7, "adicionar")
prob = p.conferir(6, {B: 5, C: 6})
confere(len(prob) == 2, f"acha camadas fora do lugar ({len(prob)} problemas)")
try:
    Cristal("x", B, 3, 1, 0)
    confere(False, "recusa de > ate")
except ValueError:
    confere(True, "recusa faixa de camadas invertida")

# ------------------------------------------------------------------ 2. adicionar nasce igual à base
print("2. adicionar nasce igual")
p = Pilha("t2", A, tarefas=TAREFAS); p.salvar(TMP / "mesclas" / "t2")
c = p.adicionar(B, 1, 3, 2, "adicionar", "matemática")
ia = IAMesclada(p, ativos=[c.id], iniciar=[MAT[:900], COD[:900]], log=lambda m: None)
ids, lb = logits_base(FRASE)
with torch.no_grad():
    lm = ia.logits(ids)
confere((lm - lb).abs().max() < 1e-4, f"diferença {float((lm - lb).abs().max()):.2e}")
confere(ia.portoes[c.id].shape[0] == len(ids), "portão por palavra registrado")

# ------------------------------------------------------------------ 3. sobrepor identidade
print("3. sobrepor com a própria base")
p = Pilha("t3", A); p.salvar(TMP / "mesclas" / "t3")
c = p.adicionar(A, 2, 4, 2, "sobrepor")
ia = IAMesclada(p, ativos=[c.id], log=lambda m: None)
j = ia.juntas[c.id]
with torch.no_grad():
    for t in (j.ida, j.volta):
        t.W.copy_(torch.eye(64)); t.mx.zero_(); t.my.zero_()
    j.portao[2].bias.fill_(40.0)
    lm = ia.logits(ids)
confere((lm - lb).abs().max() < 1e-3, f"substituir 2–4 por 2–4 devolve a base (diferença {float((lm - lb).abs().max()):.2e})")
with torch.no_grad():
    j.portao[2].bias.fill_(-40.0)
    j.volta.W.mul_(0.0)
    lm = ia.logits(ids)
confere((lm - lb).abs().max() < 1e-3, "portão fechado ignora o bloco")
with torch.no_grad():
    j.portao[2].bias.fill_(40.0)
    lm = ia.logits(ids)
confere((lm - lb).abs().max() > 1e-2, "portão aberto com volta zerada muda a saída (o gancho de saída age)")

# ------------------------------------------------------------------ 4. tradutor universal
print("4. tradutor universal")
X = torch.randn(600, 64)
Ys = [X @ torch.linalg.qr(torch.randn(64, 64))[0] * 3 + 5, X @ torch.linalg.qr(torch.randn(80, 64))[0].T * 0.5]
xs = [espaco.normalizar(v)[0] for v in [X] + Ys]
Z, Es, r2s = espaco.procrustes_generalizado(xs, 64)
confere(min(r2s) > 0.999, f"Procrustes generalizado encontra o consenso (R² {min(r2s):.4f})")
ent = [{"E": E, "mu": espaco.normalizar(v)[1], "s": espaco.normalizar(v)[2]} for E, v in zip(Es, [X] + Ys)]
W, ma, mb = espaco.mudanca_de_base(ent[0], ent[2])
confere(espaco.r2((X - ma) @ W + mb, Ys[1]) > 0.999, "traduz 64 → 80 dimensões sem nunca treinar o par")

D = criar(TMP / "ia_D", TOK_A, 64, 6, 1)                     # cópia de A, entra depois no atlas
R2, _ = torch.linalg.qr(torch.randn(64, 64))
D = em_outra_base(Path(A), TMP / "ia_D", R2, 0.6)
esp = espaco.Espaco(TMP / "espaco")
textos_cal = [MAT[i:i + 700] for i in range(0, 14000, 700)] + [COD[i:i + 700] for i in range(0, 14000, 700)]
esp.construir([A, C, B], textos_cal, k=48, max_tok=200, log=lambda m: None)
esp.adicionar_modelo(D, log=lambda m: None)
confere(set(esp.modelos()) == {A, B, C, D}, "atlas com 3 fundadoras + 1 que entrou depois")
tok, mA = nucleo.carregar_modelo(A)
_, mD = nucleo.carregar_modelo(D)
_, mC = nucleo.carregar_modelo(C)
novo = [tok(t, add_special_tokens=False)["input_ids"][:120] for t in (MAT[16000:17000], COD[16000:17000])]
with torch.no_grad():
    hA = torch.cat([mA(torch.tensor([i]), output_hidden_states=True).hidden_states[3][0] for i in novo])
    hD = torch.cat([mD(torch.tensor([i]), output_hidden_states=True).hidden_states[3][0] for i in novo])
    hC = torch.cat([mC(torch.tensor([i]), output_hidden_states=True).hidden_states[3][0] for i in novo])
W, ma, mb, _, _ = esp.tradutor(C, 3, D, 3)
r2cd = espaco.r2((hC - ma) @ W + mb, hD)
confere(r2cd > 0.9, f"C → D pelo espaço comum (D entrou depois; nunca vistas juntas): R² {r2cd:.3f} em texto novo")
confere(espaco.r2(hA @ R2 * 0.6, hD) > 0.999, "(sanidade: D é mesmo A noutra base)")

# ------------------------------------------------------------------ 5. cristalizar de ponta a ponta
print("5. cristalizar")
p = Pilha("t5", A, tarefas=TAREFAS, epocas=2, max_trechos=24, max_tok=96, oculto=32)
p.salvar(TMP / "mesclas" / "t5")
c = p.adicionar(B, 1, 3, 2, "adicionar", "matemática")
logs = []
med = cristalizar(p, c.id, espaco=esp, log=logs.append)
confere(c.estado in ("cristalizado", "turvo"), f"veredito: {c.estado} ({med['motivo']})")
confere(set(med["bpc_com"]) == {"matemática", "programação"} and med["bpc_controle"] is not None,
        "mediu com, sem e controle nas duas tarefas")
confere(any("espaço comum" in l for l in logs), "o tradutor começou pelo espaço comum")
confere(p.arquivo_cristal(c.id).exists(), "tradutores salvos em cristais/")
q = Pilha.abrir(TMP / "mesclas" / "t5")
confere(q.cristal(c.id).estado == c.estado and q.cristal(c.id).medidas["motivo"], "estado e medidas no pilha.json")
q.cristal(c.id).estado = "cristalizado"                      # força entrar, para conferir a reabertura
ia1 = IAMesclada(q, log=lambda m: None)
ia2 = IAMesclada(q, log=lambda m: None)
with torch.no_grad():
    confere((ia1.logits(ids) - ia2.logits(ids)).abs().max() < 1e-5, "reabre do arquivo igual")
    confere((ia1.logits(ids) - lb).abs().max() > 1e-4, "o cristal treinado muda a saída")
texto, pedacos = ia1.gerar("A derivada de 4x^3 é", n=12)
confere(pedacos and all(c.id in pd["portoes"] for pd in pedacos), f"gera e diz qual cristal agiu em cada pedaço ({len(pedacos)} pedaços)")

# ------------------------------------------------------------------ 6. proveniência e painel
print("6. proveniência e painel")
q.salvar()
dados = proveniencia.montar(q)
confere(len(dados["camadas"]) == 6 and dados["cristais"][0]["origem"] == B, "camadas e cristais na proveniência")
confere(abs(sum(x["fracao"] for x in dados["composicao"]) - 1) < 1e-6, "composição soma 100%")
na = dados["cristais"][0]["na"]
confere(any(f["fonte"] == c.id for f in dados["camadas"][na]["fontes"]), "a camada onde o cristal entra aponta para ele")
from mesclagem import painel
srv = painel.fazer_servidor(0, TMP / "mesclas")
porta = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{porta}"
lista = json.loads(urllib.request.urlopen(url + "/api/mesclas").read())
confere({"t1", "t5", "exemplo"} <= {m["nome"] for m in lista}, "lista as mesclas e o exemplo")
d = json.loads(urllib.request.urlopen(url + "/api/mescla?nome=t5").read())
confere(d["nome"] == "t5" and d["cristais"], "rota da mescla")
ex = json.loads(urllib.request.urlopen(url + "/api/mescla?nome=exemplo").read())
confere(ex["simulado"] is True and ex["cristais"], "exemplo marcado como simulado")
html = urllib.request.urlopen(url + "/").read().decode()
confere("Mesclagem" in html, "página do painel")
req = urllib.request.Request(url + "/api/gerar", data=json.dumps({"nome": "t5", "prompt": "def f(x", "n": 6}).encode(),
                             headers={"Content-Type": "application/json"})
g = json.loads(urllib.request.urlopen(req).read())
confere("pedacos" in g, "gera pelo painel")
srv.shutdown()

# ------------------------------------------------------------------ 7. selar
print("7. selar")
p = Pilha("t7", A, tarefas=TAREFAS); p.salvar(TMP / "mesclas" / "t7")
ca = p.adicionar(B, 1, 2, 2, "adicionar", "matemática"); ca.estado = "cristalizado"
pecas, prob = selar.pecas_do_selo(p, 6)
confere(not pecas and any("adicionar" in x for x in prob), "recusa selar cristal 'adicionar'")
p.cristais.clear()
cs = p.adicionar(C, 2, 3, 2, "sobrepor", "matemática"); cs.estado = "cristalizado"
cs.medidas = {"tarefa": "matemática", "portao_medio": {"matemática": 0.5}}
confere(selar.pecas_do_selo(p, 6)[1], "recusa selar com portão meio aberto")
cs.medidas["portao_medio"]["matemática"] = 0.98
pecas, prob = selar.pecas_do_selo(p, 6)
confere(not prob and [(Path(x.modelo).name, x.inicio, x.fim) for x in pecas] ==
        [("ia_A", 0, 1), ("ia_C", 2, 3), ("ia_A", 4, 5)], "peças: base 0–1 + C 2–3 + base 4–5")
res = fusao.fundir(pecas, TMP / "selo", textos_cal, log=lambda m: None, dispositivo="cpu")
from transformers import AutoModelForCausalLM
ms = AutoModelForCausalLM.from_pretrained(TMP / "selo", dtype=torch.float32).eval()
with torch.no_grad():
    dif = float((ms(torch.tensor([ids])).logits[0] - lb).abs().max())
confere(dif < 1e-2, f"o selo de A + (A noutra base) devolve A (diferença {dif:.1e})")

# ------------------------------------------------------------------ 8. mapa
print("8. mapa")
m = {"assuntos": ["matemática", "programação"], "modelos": {
    A: {"camadas": 6, "bpc": {"matemática": 2.0, "programação": 1.0}, "importancia": {"matemática": [0] * 6, "programação": [0] * 6}},
    B: {"camadas": 10, "bpc": {"matemática": 1.5, "programação": 1.4},
        "importancia": {"matemática": [0, 0, .1, .9, .8, .7, 0, 0, 0, 0], "programação": [0, 0, 0, 0, 0, 0, .5, .5, 0, 0]}}}}
s = mapa.sugerir(m, A, "matemática")[0]
confere((s["de"], s["ate"]) == (3, 4) and 1 <= s["na"] < 6 and s["vantagem_bpc"] > 0, f"sugere B 3–4 na camada {s['na']}")

# ------------------------------------------------------------------ 9. treino pelo painel
print("9. treino pelo painel")
import time as _t
srv = painel.fazer_servidor(0, TMP / "painel")
url = f"http://127.0.0.1:{srv.server_address[1]}"
threading.Thread(target=srv.serve_forever, daemon=True).start()


def post(rota, corpo):
    req = urllib.request.Request(url + rota, data=json.dumps(corpo).encode(), headers={"Content-Type": "application/json"})
    try:
        return 200, json.loads(urllib.request.urlopen(req).read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def esperar(maximo=600):
    fim = _t.time() + maximo
    while _t.time() < fim:
        t = json.loads(urllib.request.urlopen(url + "/api/tarefa").read())
        if not t["rodando"]:
            return t
        _t.sleep(0.3)
    raise AssertionError("o treino não terminou")


import urllib.error
import urllib.parse
cod, r = post("/api/nova", {"nome": "tem espaço", "base": A, "tarefas": []})
confere(cod == 400 and "nome" in r["erro"], f"recusa nome inválido ({r['erro']})")
cod, r = post("/api/nova", {"nome": "p9", "base": A, "tarefas": [{"nome": "matemática", "pasta": str(TMP / "nao_existe")}]})
confere(cod == 400 and "não achei" in r["erro"], "recusa pasta de texto que não existe")
cod, r = post("/api/nova", {"nome": "p9", "base": A, "tarefas": [
    {"nome": "matemática", "pasta": TAREFAS["matemática"][0]}, {"nome": "programação", "pasta": TAREFAS["programação"][0]}]})
confere(cod == 200 and r["camadas"] == 6, "cria a mescla pelo painel")
cod, r = post("/api/cristal", {"nome": "p9", "origem": B, "de": 2, "ate": 9, "na": 2, "modo": "adicionar", "tarefa": "matemática"})
confere(cod == 400 and "5 camadas" in r["erro"], f"recusa camadas que a doadora não tem ({r['erro']})")
cod, r = post("/api/cristal", {"nome": "p9", "origem": B, "de": "1", "ate": "3", "na": "2", "modo": "adicionar", "tarefa": "matemática"})
confere(cod == 200 and r["cristal"] == "c1", "adiciona cristal pelo painel")
cod, r = post("/api/ajustes", {"nome": "p9", "epocas": 0})
confere(cod == 400, "recusa ajuste fora da faixa")
cod, r = post("/api/ajustes", {"nome": "p9", "epocas": "2", "max_trechos": "16", "max_tok": "80", "oculto": "32"})
confere(cod == 200 and r["ajustes"]["epocas"] == 2, "salva ajustes do treino")
cod, r = post("/api/cristalizar", {"nome": "p9", "controle": True})
confere(cod == 200 and r["cristais"] == ["c1"], "começa a cristalizar os líquidos")
cod, r2 = post("/api/cristalizar", {"nome": "p9"})
confere(cod == 400, "não deixa começar dois treinos ao mesmo tempo")
t = esperar()
confere(not t["erro"], f"treino sem erro {t['erro']}")
series = {p["serie"] for p in t["pontos"]}
confere(series == {"cristal", "controle"} and len(t["pontos"]) > 10, f"passos ao vivo do cristal e do controle ({len(t['pontos'])})")
confere(len(t["epocas"]) == 4 and set(t["medidas"]["c1"]) == {"sem", "com", "controle"}, "épocas e medidas ao vivo")
confere(t["resultado"][0]["estado"] in ("cristalizado", "turvo"), f"veredito: {t['resultado'][0]['estado']}")
d = json.loads(urllib.request.urlopen(url + "/api/mescla?nome=p9").read())
confere(d["cristais"][0]["estado"] == t["resultado"][0]["estado"] and d["cristais"][0]["curva"], "a mescla mostra o resultado salvo")
cod, r = post("/api/reabrir", {"nome": "p9", "cristal": "c1"})
confere(cod == 200, "volta o cristal a líquido para treinar de novo")
post("/api/ajustes", {"nome": "p9", "epocas": "40"})
cod, r = post("/api/cristalizar", {"nome": "p9", "cristais": ["c1"]})
_t.sleep(1.5)
post("/api/parar", {})
t = esperar(120)
d = json.loads(urllib.request.urlopen(url + "/api/mescla?nome=p9").read())
confere(d["cristais"][0]["estado"] == "liquido" and any("parado" in l for l in t["log"]), "parar deixa o cristal líquido")
cod, r = post("/api/mapa", {"nome": "p9", "doadoras": [B], "trechos": 3})
t = esperar()
sug = t["resultado"]
confere(not t["erro"] and set(sug) == {"matemática", "programação"} and sug["matemática"][0]["origem"] == B,
        "o mapa mede e sugere cristais")
s0 = sug["matemática"][0]
cod, r = post("/api/cristal", {"nome": "p9", **s0})
confere(cod == 200, "adiciona a sugestão do mapa")
cod, r = post("/api/remover", {"nome": "p9", "cristal": r["cristal"]})
confere(cod == 200 and len(json.loads(urllib.request.urlopen(url + "/api/mescla?nome=p9").read())["cristais"]) == 1, "remove cristal")

# caminhos como o navegador copia, explorador de pastas e textos
from mesclagem.painel import normalizar_caminho
pdir = TMP / "minha pasta é"
pdir.mkdir()
(pdir / "Lista pré-prova AV3.txt").write_text(MAT[:5000], encoding="utf-8")
(pdir / "foto.png").write_bytes(b"x")
url_arq = (pdir / "Lista pré-prova AV3.txt").as_uri()
confere("%20" in url_arq and normalizar_caminho(url_arq) == pdir / "Lista pré-prova AV3.txt", f"entende {url_arq[-40:]}")
confere(str(normalizar_caminho('"' + str(pdir) + '"')) == str(pdir), "tira aspas do caminho colado")
confere(normalizar_caminho("file:///C:/Users/thiago/Desktop/Lista%20pr%C3%A9-prova%20AV3.pdf").as_posix()
        == "C:/Users/thiago/Desktop/Lista pré-prova AV3.pdf", "file:///C:/… do Windows vira C:/…")
ex = json.loads(urllib.request.urlopen(url + "/api/arquivos?caminho=" + urllib.parse.quote(str(pdir))).read())
confere([a["nome"] for a in ex["arquivos"]] == ["Lista pré-prova AV3.txt"] and ex["pai"] == str(TMP),
        "o explorador lista só os textos que o treino lê, e a pasta de cima")
confere(any(r["nome"] == "Início" for r in ex["raizes"]), "atalhos de pastas")
cod, r = post("/api/medir_textos", {"pastas": [url_arq, TAREFAS["programação"][0]]})
confere(cod == 200 and r["arquivos"] == 2 and r["caracteres"] > 20000 and r["trechos"] > 10, f"conta o texto ({r.get('trechos')} trechos)")
cod, r = post("/api/medir_textos", {"pastas": [url_arq]})
confere(r["aviso"].startswith("Pouco texto"), "avisa quando o texto é pouco")
cod, r = post("/api/medir_textos", {"pastas": [str(pdir / "foto.png")]})
confere(cod == 400 and "não é um tipo de texto" in r["erro"], "recusa arquivo que não é texto")
cod, r = post("/api/nova", {"nome": "p9b", "base": A, "tarefas": [{"nome": "matemática", "pastas": [url_arq, TAREFAS["matemática"][0]]}]})
confere(cod == 200, "cria mescla com várias pastas e um file:// por tarefa")
cod, r = post("/api/tarefas", {"nome": "p9", "tarefas": [{"nome": "programação", "pastas": TAREFAS["programação"]}]})
confere(cod == 400 and "matemática" in r["erro"], "não tira a tarefa de um cristal que existe")
cod, r = post("/api/tarefas", {"nome": "p9", "tarefas": [{"nome": "matemática", "pastas": [str(pdir)] + TAREFAS["matemática"]},
                                                       {"nome": "programação", "pastas": TAREFAS["programação"]}]})
confere(cod == 200 and len(r["tarefas"]["matemática"]) == 2, "troca os textos de uma mescla existente")
cod, r = post("/api/cristalizar", {"nome": "exemplo"})
confere(cod == 400, "o exemplo simulado não treina")
srv.shutdown()

shutil.rmtree(TMP, ignore_errors=True)
print(f"\ntudo certo: {ok} conferências")
