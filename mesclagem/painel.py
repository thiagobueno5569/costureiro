"""Painel da Mesclagem no navegador: python -m mesclagem painel   (abre em http://127.0.0.1:7862)

Sem dependências além do Python. O painel:
  * mostra de onde veio cada peça da IA nova;
  * monta a mescla: cria, adiciona/remove cristais, ajusta o treino, mede o mapa e aceita sugestões;
  * treina: cristaliza um cristal (ou todos os líquidos) e manda cada passo ao vivo para a tela; dá para parar;
  * conversa com a IA nova, colorindo cada pedaço pelo cristal que o escreveu.
Só uma tarefa pesada por vez (treino ou mapa); a conversa espera o treino acabar.
"""
from __future__ import annotations

import json
import re
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import proveniencia
from .pilha import MESCLAS, MODOS, RAIZ, Pilha

AQUI = Path(__file__).resolve().parent
EXEMPLO = AQUI / "exemplo" / "proveniencia.json"
TEXTOS = RAIZ / "textos"
SUGESTOES = [
    "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B",
    "HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-Coder-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-Math-7B-Instruct",
]
AJUSTES = {   # campo: (tipo, mínimo, máximo)
    "epocas": (int, 1, 50), "lr": (float, 1e-6, 1e-1), "max_tok": (int, 16, 4096), "max_trechos": (int, 4, 100000),
    "oculto": (int, 8, 8192), "esparsidade": (float, 0.0, 1.0), "margem": (float, 0.0, 1.0), "tolerancia": (float, 0.0, 5.0),
}
NOME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class Erro(Exception):
    """Erro para mostrar na tela (o usuário consegue corrigir)."""


class Estado:
    def __init__(self):
        self.trava = threading.Lock()          # uma tarefa pesada por vez
        self.parar = threading.Event()
        self.ias = {}                          # cache da IA para conversar
        self.zerar()

    def zerar(self, tipo: str = "", mescla: str = ""):
        self.rodando = False
        self.tipo, self.mescla = tipo, mescla
        self.cristal, self.fila = "", []
        self.fase, self.texto, self.progresso = "", "", 0.0
        self.log: list[str] = []
        self.pontos: list[dict] = []           # passos de treino (serie, passo, bits, portao)
        self.epocas: list[dict] = []
        self.medidas: dict = {}
        self.resultado = None                  # mapa: sugestões; cristalizar: vereditos
        self.erro = ""
        self.inicio = time.time()

    def registrar(self, msg):
        self.log.append(str(msg))
        del self.log[:-400]

    def foto(self, desde: int = 0) -> dict:
        return {"rodando": self.rodando, "tipo": self.tipo, "mescla": self.mescla, "cristal": self.cristal,
                "fila": self.fila, "fase": self.fase, "texto": self.texto, "progresso": self.progresso,
                "log": self.log[-80:], "pontos": self.pontos[desde:], "n_pontos": len(self.pontos), "epocas": self.epocas,
                "medidas": self.medidas, "resultado": self.resultado, "erro": self.erro,
                "segundos": time.time() - self.inicio, "parando": self.parar.is_set(), "inicio": self.inicio}


ESTADO = Estado()


# ============================================================================ leitura

def listar(pasta: Path = MESCLAS) -> list[dict]:
    out = []
    if pasta.exists():
        for p in sorted(pasta.iterdir()):
            if (p / "pilha.json").exists():
                out.append({"nome": p.name, "simulado": False})
    if EXEMPLO.exists():
        out.append({"nome": "exemplo", "simulado": True})
    return out


def dados_da_mescla(nome: str, pasta: Path = MESCLAS) -> dict:
    if nome == "exemplo" and not (pasta / "exemplo" / "pilha.json").exists():
        return json.loads(EXEMPLO.read_text(encoding="utf-8"))
    p = Pilha.abrir(pasta / nome)
    d = proveniencia.montar(p)
    d["ajustes"] = {k: getattr(p, k) for k in AJUSTES}
    d["tarefas_pastas"] = p.tarefas
    mapa = pasta / nome / "mapa.json"
    d["tem_mapa"] = mapa.exists()
    return d


def opcoes() -> dict:
    pastas = []
    if TEXTOS.exists():
        pastas = [str(p) for p in sorted(TEXTOS.iterdir()) if p.is_dir()]
    return {"modelos": SUGESTOES, "pastas_texto": pastas, "modos": list(MODOS), "tem_janela": tem_janela(),
            "padrao": {k: getattr(Pilha("x", "x"), k) for k in AJUSTES}}


def info(modelo: str) -> dict:
    import sys
    sys.path.insert(0, str(RAIZ))
    import nucleo
    try:
        return nucleo.info_modelo(modelo)
    except Exception as e:
        raise Erro(f"não consegui ler a configuração de '{modelo}': {e}")


# ============================================================================ montar

def _pilha(nome: str, pasta: Path) -> Pilha:
    if nome == "exemplo" and not (pasta / "exemplo" / "pilha.json").exists():
        raise Erro("o exemplo é simulado e não treina; crie uma mescla nova")
    if not (pasta / nome / "pilha.json").exists():
        raise Erro(f"a mescla '{nome}' não existe")
    return Pilha.abrir(pasta / nome)


def _ocupada(nome: str):
    if ESTADO.rodando and ESTADO.mescla == nome:
        raise Erro("esta mescla está treinando agora; espere acabar ou pare o treino")


# ============================================================================ textos (caminhos, explorador e janela do sistema)

SUFIXOS = {".pdf", ".txt", ".md", ".py", ".js", ".ts", ".c", ".cpp", ".h", ".java", ".tex", ".rs", ".go", ".lua",
           ".json", ".csv", ".html", ".css", ".kt", ".cs", ".m", ".r", ".sql"}     # os que o nucleo.ler_textos lê


def normalizar_caminho(cam: str) -> Path:
    """Aceita caminho comum, entre aspas, ou como o navegador copia (file:///C:/Users/.../Lista%20pr%C3%A9-prova.pdf)."""
    from urllib.parse import unquote
    c = (cam or "").strip().strip('"').strip("'").strip()
    if c.lower().startswith("file:"):
        u = urlparse(c)
        c = unquote(u.path)
        if u.netloc and u.netloc not in ("", "localhost"):          # file://servidor/pasta (rede do Windows)
            c = f"//{u.netloc}{c}"
        if re.match(r"^/[A-Za-z]:[/\\]", c):                       # /C:/Users -> C:/Users
            c = c[1:]
    elif "%" in c and not Path(c).exists() and Path(unquote(c)).exists():
        c = unquote(c)
    p = Path(c).expanduser()
    if not p.is_absolute() and not p.exists() and (RAIZ / c).exists():
        p = RAIZ / c
    return p


def _resolver(cam: str) -> str:
    p = normalizar_caminho(cam)
    if not p.exists():
        raise Erro(f"não achei '{p}' neste computador")
    if p.is_file() and p.suffix.lower() not in SUFIXOS:
        raise Erro(f"'{p.name}' não é um tipo de texto que o treino lê ({', '.join(sorted(SUFIXOS))})")
    return str(p.resolve())


def _tarefas_de(lista) -> dict:
    """[{nome, pastas: [...]}] (ou pasta: '...') -> {nome: [caminhos absolutos]}"""
    tarefas = {}
    for t in lista or []:
        tn = (t.get("nome") or "").strip()
        cams = t.get("pastas") or ([t["pasta"]] if t.get("pasta") else [])
        cams = [c for c in cams if str(c).strip()]
        if not tn and not cams:
            continue
        if not tn:
            raise Erro("dê um nome para cada tarefa (ex.: matemática)")
        if not cams:
            raise Erro(f"escolha pelo menos uma pasta ou arquivo de texto para '{tn}'")
        for c in cams:
            r = _resolver(c)
            if r not in tarefas.setdefault(tn, []):
                tarefas[tn].append(r)
    if not tarefas:
        raise Erro("coloque pelo menos uma tarefa com texto")
    return tarefas


def medir_textos(d: dict, pasta: Path = None) -> dict:
    """Quanto texto tem nessas pastas/arquivos (para avisar quando é pouco)."""
    import random as _r
    import sys
    sys.path.insert(0, str(RAIZ))
    import nucleo
    cams = [_resolver(c) for c in d.get("pastas") or []]
    arquivos = 0
    for c in cams:
        p = Path(c)
        arquivos += sum(1 for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUFIXOS) if p.is_dir() else 1
    texto = nucleo.ler_textos(cams) if cams else ""
    trechos = len(nucleo.fatiar(texto, _r.Random(0))) if texto else 0
    aviso = ""
    if trechos < 30:
        aviso = ("Pouco texto: com menos de 30 trechos o treino quase não tem o que aprender e o teste fica com 3 trechos. "
                 "Junte mais arquivos (o ideal é 2 MB ou mais por tarefa)")
    elif len(texto) < 2_000_000:
        aviso = "Dá para treinar, mas com menos de 2 MB de texto o tradutor tende a decorar; mais texto ajuda"
    return {"caminhos": cams, "arquivos": arquivos, "caracteres": len(texto), "trechos": trechos, "aviso": aviso}


def _raizes() -> list[dict]:
    import os
    import string
    casa = Path.home()
    out = [{"nome": "Início", "caminho": str(casa)}]
    for n in ("Desktop", "Área de Trabalho", "Documents", "Documentos", "Downloads"):
        if (casa / n).is_dir():
            out.append({"nome": {"Desktop": "Área de trabalho", "Documents": "Documentos"}.get(n, n), "caminho": str(casa / n)})
    if (RAIZ / "textos").is_dir():
        out.append({"nome": "textos do Costureiro", "caminho": str(RAIZ / "textos")})
    if os.name == "nt":
        out += [{"nome": f"{l}:", "caminho": f"{l}:\\"} for l in string.ascii_uppercase if os.path.exists(f"{l}:\\")]
    else:
        out.append({"nome": "/", "caminho": "/"})
    return out


def explorar(caminho: str = "") -> dict:
    """Lista uma pasta deste computador: subpastas e arquivos de texto que o treino lê."""
    p = normalizar_caminho(caminho) if caminho else Path.home()
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        raise Erro(f"a pasta '{p}' não existe")
    pastas, arquivos = [], []
    try:
        itens = sorted(p.iterdir(), key=lambda x: x.name.lower())
    except PermissionError:
        raise Erro(f"sem permissão para abrir '{p}'")
    for x in itens:
        if x.name.startswith(".") or x.name.startswith("$"):
            continue
        try:
            if x.is_dir():
                pastas.append({"nome": x.name, "caminho": str(x)})
            elif x.suffix.lower() in SUFIXOS:
                arquivos.append({"nome": x.name, "caminho": str(x), "bytes": x.stat().st_size})
        except OSError:
            continue
    pai = str(p.parent) if p.parent != p else None
    return {"caminho": str(p), "pai": pai, "pastas": pastas[:2000], "arquivos": arquivos[:2000], "raizes": _raizes()}


_JANELA = r"""
import json, sys, tkinter as tk
from tkinter import filedialog
r = tk.Tk(); r.withdraw(); r.attributes("-topmost", True); r.update()
if sys.argv[1] == "pasta":
    x = filedialog.askdirectory(parent=r, title="Escolha a pasta com os textos da tarefa")
    out = [x] if x else []
else:
    out = list(filedialog.askopenfilenames(parent=r, title="Escolha os arquivos de texto da tarefa",
        filetypes=[("Textos", "*.pdf *.txt *.md *.py *.tex *.json *.csv *.html"), ("Todos", "*.*")]))
print(json.dumps(out))
"""


def tem_janela() -> bool:
    import importlib.util
    import os
    if importlib.util.find_spec("tkinter") is None:
        return False
    return os.name == "nt" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) or \
        __import__("sys").platform == "darwin"


def janela(d: dict, pasta: Path = None) -> dict:
    """Abre a janela de escolher pasta/arquivos do próprio sistema (Windows Explorer etc.), num processo à parte."""
    import subprocess
    import sys
    if not tem_janela():
        raise Erro("a janela do sistema não está disponível aqui; use o explorador do painel")
    tipo = "pasta" if d.get("tipo") == "pasta" else "arquivos"
    try:
        r = subprocess.run([sys.executable, "-c", _JANELA, tipo], capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        raise Erro("a janela ficou aberta tempo demais")
    try:
        return {"caminhos": [str(Path(x)) for x in json.loads(r.stdout.strip().splitlines()[-1])]}
    except Exception:
        raise Erro(f"a janela do sistema não abriu: {(r.stderr or '').strip()[-300:]}")


# ============================================================================ montar

def nova(d: dict, pasta: Path) -> dict:
    nome = (d.get("nome") or "").strip()
    if not NOME_OK.match(nome) or nome == "exemplo":
        raise Erro("nome inválido: use letras, números, - ou _ (até 64), sem espaço")
    if (pasta / nome / "pilha.json").exists():
        raise Erro(f"já existe uma mescla '{nome}'")
    base = (d.get("base") or "").strip()
    if not base:
        raise Erro("escolha a IA base")
    tarefas = _tarefas_de(d.get("tarefas"))
    n = info(base)
    p = Pilha(nome, base, tarefas=tarefas)
    p.salvar(pasta / nome)
    return {"ok": True, "nome": nome, "camadas": n["camadas"]}


def mudar_tarefas(d: dict, pasta: Path) -> dict:
    """Troca os textos das tarefas de uma mescla que já existe (não mexe nos cristais já treinados)."""
    p = _pilha(d.get("nome", ""), pasta)
    _ocupada(p.nome)
    novas = _tarefas_de(d.get("tarefas"))
    sem_texto = sorted({c.tarefa for c in p.cristais if c.tarefa and c.tarefa not in novas})
    if sem_texto:
        raise Erro(f"há cristais da tarefa {', '.join(sem_texto)}; mantenha essa tarefa ou remova esses cristais antes")
    p.tarefas = novas
    p.salvar(pasta / p.nome)
    return {"ok": True, "tarefas": novas}


def adicionar_cristal(d: dict, pasta: Path) -> dict:
    p = _pilha(d.get("nome", ""), pasta)
    _ocupada(p.nome)
    try:
        origem = (d.get("origem") or "").strip()
        de, ate, na = int(d["de"]), int(d["ate"]), int(d["na"])
        cobre = int(d.get("cobre") or 0)
    except (KeyError, ValueError, TypeError):
        raise Erro("preencha a IA doadora e as camadas (de, até e onde entra) com números")
    if not origem:
        raise Erro("escolha a IA doadora")
    tarefa = d.get("tarefa") or next(iter(p.tarefas), "")
    try:
        c = p.adicionar(origem, de, ate, na, d.get("modo", "adicionar"), tarefa, cobre, (d.get("rotulo") or "").strip())
    except ValueError as e:
        raise Erro(str(e))
    nb = info(p.base)["camadas"]
    prob = [x for x in p.conferir(nb, {origem: info(origem)["camadas"]}) if x.startswith(c.id)
            or c.id in x.split(" e ")]
    if prob:
        raise Erro("; ".join(prob))
    p.salvar(pasta / p.nome)
    return {"ok": True, "cristal": c.id}


def remover(d: dict, pasta: Path) -> dict:
    p = _pilha(d.get("nome", ""), pasta)
    _ocupada(p.nome)
    c = p.cristal(d.get("cristal", ""))
    p.cristais.remove(c)
    arq = p.arquivo_cristal(c.id, pasta / p.nome)
    if arq.exists():
        arq.unlink()
    p.salvar(pasta / p.nome)
    return {"ok": True}


def reabrir(d: dict, pasta: Path) -> dict:
    """Um cristal turvo (ou cristalizado) volta a líquido para treinar de novo, com outros ajustes."""
    p = _pilha(d.get("nome", ""), pasta)
    _ocupada(p.nome)
    c = p.cristal(d.get("cristal", ""))
    c.estado, c.medidas = "liquido", {}
    p.salvar(pasta / p.nome)
    return {"ok": True}


def ajustar(d: dict, pasta: Path) -> dict:
    p = _pilha(d.get("nome", ""), pasta)
    _ocupada(p.nome)
    for k, (tipo, mn, mx) in AJUSTES.items():
        if k in d and d[k] not in (None, ""):
            try:
                v = tipo(d[k])
            except (TypeError, ValueError):
                raise Erro(f"'{k}' precisa ser um número")
            if not mn <= v <= mx:
                raise Erro(f"'{k}' precisa ficar entre {mn} e {mx}")
            setattr(p, k, v)
    p.salvar(pasta / p.nome)
    return {"ok": True, "ajustes": {k: getattr(p, k) for k in AJUSTES}}


# ============================================================================ tarefas pesadas (thread)

def _comecar(tipo: str, mescla: str, alvo, *args):
    if not ESTADO.trava.acquire(blocking=False):
        raise Erro("já tem uma tarefa rodando (treino ou mapa); espere ou pare")
    ESTADO.zerar(tipo, mescla)
    ESTADO.parar.clear()
    ESTADO.rodando = True

    def correr():
        try:
            alvo(*args)
        except Exception as e:
            from .cristalizar import Parado
            if isinstance(e, Parado):
                ESTADO.texto = "parado"
                ESTADO.registrar("parado a pedido; o cristal em treino continua líquido")
            else:
                ESTADO.erro = str(e)
                ESTADO.registrar(f"erro: {e}")
                ESTADO.registrar(traceback.format_exc(limit=4))
        finally:
            ESTADO.rodando = False
            ESTADO.ias.clear()
            ESTADO.trava.release()
    threading.Thread(target=correr, daemon=True).start()


def _evento(tipo, dados):
    if tipo == "fase":
        ESTADO.fase, ESTADO.texto = dados["fase"], dados["texto"]
    elif tipo == "passo":
        ESTADO.pontos.append({"cristal": ESTADO.cristal, **dados})
        del ESTADO.pontos[:-20000]
    elif tipo == "epoca":
        ESTADO.epocas.append({"cristal": ESTADO.cristal, **dados})
    elif tipo == "medida":
        ESTADO.medidas.setdefault(ESTADO.cristal, {})[dados["quando"]] = dados


def _rodar_cristalizar(nome: str, ids: list[str], controle: bool, pasta: Path):
    from . import cristalizar
    from .espaco import Espaco
    pilha = Pilha.abrir(pasta / nome)
    esp = Espaco()
    esp = esp if esp.atlas is not None else None
    vereditos = []
    for i, cid in enumerate(ids):
        if ESTADO.parar.is_set():
            break
        ESTADO.cristal, ESTADO.fila = cid, ids[i + 1:]
        parte = (i / len(ids), (i + 1) / len(ids))
        med = cristalizar.cristalizar(
            pilha, cid, controle=controle, espaco=esp, log=ESTADO.registrar, parar=ESTADO.parar.is_set,
            progresso=lambda f, m: setattr(ESTADO, "progresso", parte[0] + (parte[1] - parte[0]) * f),
            evento=_evento)
        vereditos.append({"cristal": cid, "estado": pilha.cristal(cid).estado, "motivo": med["motivo"]})
        ESTADO.resultado = vereditos
    ESTADO.cristal, ESTADO.fila, ESTADO.progresso = "", [], 1.0
    ESTADO.fase, ESTADO.texto = "pronto", "pronto"


def cristalizar(d: dict, pasta: Path) -> dict:
    p = _pilha(d.get("nome", ""), pasta)
    ids = d.get("cristais") or [c.id for c in p.cristais if c.estado == "liquido"]
    if isinstance(ids, str):
        ids = [ids]
    for cid in ids:
        if p.cristal(cid).estado != "liquido":
            raise Erro(f"{cid} já foi treinado ({p.cristal(cid).estado}); use 'treinar de novo' para voltar a líquido")
    if not ids:
        raise Erro("nenhum cristal líquido para treinar; adicione um cristal primeiro")
    _comecar("cristalizar", p.nome, _rodar_cristalizar, p.nome, ids, bool(d.get("controle", True)), pasta)
    return {"ok": True, "cristais": ids}


def _rodar_mapa(nome: str, doadoras: list[str], trechos: int, pasta: Path):
    from . import mapa
    from .cristalizar import Parado
    pilha = Pilha.abrir(pasta / nome)
    ESTADO.fase, ESTADO.texto = "mapa", "medindo a importância de cada camada em cada tarefa"
    total = len(doadoras) + 1
    vistos = []

    def log(msg):
        if ESTADO.parar.is_set():
            raise Parado()
        ESTADO.registrar(msg)
        if str(msg).startswith("analisando"):
            vistos.append(msg)
            ESTADO.progresso = (len(vistos) - 1) / total
            ESTADO.texto = msg
    m = mapa.medir(pilha, doadoras, n_trechos=trechos, log=log)
    (pasta / nome / "mapa.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    ESTADO.resultado = {t: mapa.sugerir(m, pilha.base, t) for t in pilha.tarefas}
    ESTADO.progresso, ESTADO.fase, ESTADO.texto = 1.0, "pronto", "mapa pronto: veja as sugestões"


def medir_mapa(d: dict, pasta: Path) -> dict:
    p = _pilha(d.get("nome", ""), pasta)
    doadoras = [x.strip() for x in d.get("doadoras") or [] if x.strip()]
    if not doadoras:
        raise Erro("diga pelo menos uma IA doadora para comparar com a base")
    trechos = max(2, min(200, int(d.get("trechos") or 10)))
    _comecar("mapa", p.nome, _rodar_mapa, p.nome, doadoras, trechos, pasta)
    return {"ok": True}


def _gerar(nome: str, prompt: str, n: int, pasta: Path) -> dict:
    from .ia import IAMesclada
    if not ESTADO.trava.acquire(blocking=False):
        raise Erro("tem um treino ou mapa rodando; espere acabar para conversar")
    try:
        pilha = Pilha.abrir(pasta / nome)
        chave = (nome, tuple((c.id, c.estado) for c in pilha.cristais))
        ia = ESTADO.ias.get(chave)
        if ia is None:
            ESTADO.ias.clear()
            ia = IAMesclada(pilha, log=ESTADO.registrar)
            ESTADO.ias[chave] = ia
        texto, pedacos = ia.gerar(prompt, n=n)
        return {"texto": texto, "pedacos": pedacos}
    finally:
        ESTADO.trava.release()


# ============================================================================ servidor

def fazer_servidor(porta: int = 7862, pasta: Path = MESCLAS, host: str = "127.0.0.1"):
    pasta = Path(pasta)
    POSTS = {
        "/api/nova": nova, "/api/cristal": adicionar_cristal, "/api/remover": remover, "/api/reabrir": reabrir,
        "/api/ajustes": ajustar, "/api/tarefas": mudar_tarefas, "/api/medir_textos": medir_textos, "/api/janela": janela, "/api/cristalizar": cristalizar, "/api/mapa": medir_mapa,
        "/api/gerar": lambda d, pa: _gerar(d.get("nome", ""), d.get("prompt", ""), int(d.get("n", 120)), pa),
    }

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, codigo=200):
            corpo = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(codigo)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(corpo)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(corpo)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    corpo = (AQUI / "painel.html").read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(corpo)))
                    self.end_headers()
                    self.wfile.write(corpo)
                elif u.path == "/api/mesclas":
                    self._json(listar(pasta))
                elif u.path == "/api/mescla":
                    self._json(dados_da_mescla(q.get("nome", ""), pasta))
                elif u.path == "/api/tarefa":
                    self._json(ESTADO.foto(int(q.get("desde", 0))))
                elif u.path == "/api/opcoes":
                    self._json(opcoes())
                elif u.path == "/api/arquivos":
                    self._json(explorar(q.get("caminho", "")))
                elif u.path == "/api/info":
                    self._json(info(q.get("modelo", "")))
                else:
                    self._json({"erro": "não existe"}, 404)
            except FileNotFoundError:
                self._json({"erro": f"mescla '{q.get('nome')}' não encontrada"}, 404)
            except Erro as e:
                self._json({"erro": str(e)}, 400)
            except Exception as e:
                self._json({"erro": str(e)}, 500)

        def do_POST(self):
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                d = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/parar":
                    ESTADO.parar.set()
                    return self._json({"ok": True, "rodando": ESTADO.rodando})
                f = POSTS.get(u.path)
                if f is None:
                    return self._json({"erro": "não existe"}, 404)
                self._json(f(d, pasta))
            except (Erro, KeyError) as e:
                self._json({"erro": str(e).strip("'\"")}, 400)
            except Exception as e:
                self._json({"erro": str(e)}, 500)

    return ThreadingHTTPServer((host, porta), H)


def abrir(porta: int = 7862, pasta: Path = MESCLAS, navegador: bool = True):
    srv = fazer_servidor(porta, pasta)
    url = f"http://127.0.0.1:{porta}/"
    print(f"Painel da Mesclagem em {url}  (Ctrl+C para fechar)")
    if navegador:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
