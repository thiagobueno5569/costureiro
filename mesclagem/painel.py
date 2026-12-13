"""Painel da Mesclagem no navegador: python -m mesclagem painel   (abre em http://127.0.0.1:7862)

Sem dependências além do Python: o painel lê as mesclas de mesclas/, desenha de onde veio cada peça e,
quando pedido, carrega as IAs para gerar texto ou cristalizar um cristal (uma tarefa por vez).
"""
from __future__ import annotations

import json
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import proveniencia
from .pilha import MESCLAS, Pilha

AQUI = Path(__file__).resolve().parent
EXEMPLO = AQUI / "exemplo" / "proveniencia.json"


class Estado:
    def __init__(self):
        self.trava = threading.Lock()
        self.rodando = False
        self.log: list[str] = []
        self.ias = {}                 # nome -> IAMesclada (para gerar)

    def registrar(self, msg: str):
        self.log.append(str(msg))
        del self.log[:-400]


ESTADO = Estado()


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
    return proveniencia.montar(Pilha.abrir(pasta / nome))


def _gerar(nome: str, prompt: str, n: int, pasta: Path) -> dict:
    from .ia import IAMesclada
    pilha = Pilha.abrir(pasta / nome)
    chave = (nome, tuple((c.id, c.estado) for c in pilha.cristais))
    ia = ESTADO.ias.get(chave)
    if ia is None:
        ESTADO.ias.clear()
        ia = IAMesclada(pilha, log=ESTADO.registrar)
        ESTADO.ias[chave] = ia
    texto, pedacos = ia.gerar(prompt, n=n)
    return {"texto": texto, "pedacos": pedacos}


def _cristalizar(nome: str, cid: str, pasta: Path):
    from . import cristalizar
    from .espaco import Espaco
    try:
        pilha = Pilha.abrir(pasta / nome)
        esp = Espaco()
        cristalizar.cristalizar(pilha, cid, espaco=esp if esp.atlas is not None else None, log=ESTADO.registrar)
        ESTADO.ias.clear()
    except Exception as e:
        ESTADO.registrar(f"erro: {e}")
        ESTADO.registrar(traceback.format_exc(limit=3))
    finally:
        ESTADO.rodando = False


def fazer_servidor(porta: int = 7862, pasta: Path = MESCLAS, host: str = "127.0.0.1"):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, codigo=200):
            corpo = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(codigo)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)

        def _corpo(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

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
                    self._json({"rodando": ESTADO.rodando, "log": ESTADO.log[-60:]})
                else:
                    self._json({"erro": "não existe"}, 404)
            except FileNotFoundError:
                self._json({"erro": f"mescla '{q.get('nome')}' não encontrada em {pasta}"}, 404)
            except Exception as e:
                self._json({"erro": str(e)}, 500)

        def do_POST(self):
            u = urlparse(self.path)
            try:
                d = self._corpo()
                nome = d.get("nome", "")
                if nome == "exemplo" and not (pasta / "exemplo").exists():
                    return self._json({"erro": "o exemplo é simulado; crie uma mescla de verdade"}, 400)
                if u.path == "/api/gerar":
                    if ESTADO.rodando:
                        return self._json({"erro": "uma cristalização está rodando; espere ela acabar"}, 409)
                    with ESTADO.trava:
                        return self._json(_gerar(nome, d.get("prompt", ""), int(d.get("n", 120)), pasta))
                if u.path == "/api/cristalizar":
                    if ESTADO.rodando:
                        return self._json({"erro": "já tem uma cristalização rodando"}, 409)
                    ESTADO.rodando, ESTADO.log = True, []
                    threading.Thread(target=_cristalizar, args=(nome, d["cristal"], pasta), daemon=True).start()
                    return self._json({"ok": True})
                self._json({"erro": "não existe"}, 404)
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
