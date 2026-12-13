"""Linha de comando da Mesclagem.

    python -m mesclagem nova mat --base Qwen/Qwen2.5-1.5B-Instruct --tarefa matemática=textos/matematica --tarefa programação=textos/programacao
    python -m mesclagem mapa mat --doadora Qwen/Qwen2.5-Math-1.5B-Instruct          (mostra e sugere cristais)
    python -m mesclagem cristal mat --origem Qwen/Qwen2.5-Math-1.5B-Instruct --de 10 --ate 16 --na 10 --tarefa matemática
    python -m mesclagem cristalizar mat c1            (treina, compara com o controle, decide: cristalizado ou turvo)
    python -m mesclagem ver mat                       (a pilha e o estado de cada cristal)
    python -m mesclagem gerar mat "Quanto é a derivada de x³?"
    python -m mesclagem painel                        (painel no navegador: de onde veio cada peça)
    python -m mesclagem espaco --modelo A --modelo B --modelo C --texto textos/      (tradutor universal)
    python -m mesclagem espaco --adicionar D                                         (IA nova no espaço comum)
    python -m mesclagem selar mat --gguf q8_0         (vira um modelo comum, quando cabe num)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pilha import MESCLAS, Pilha


def _tarefas(lista):
    out = {}
    for t in lista or []:
        if "=" not in t:
            raise SystemExit(f"--tarefa precisa ser nome=pasta_ou_arquivo (veio '{t}')")
        nome, caminho = t.split("=", 1)
        out.setdefault(nome.strip(), []).append(caminho.strip())
    return out


def ver(p: Pilha) -> str:
    lin = [f"mescla {p.nome} · base {p.base}", f"tarefas: {', '.join(p.tarefas) or 'nenhuma'}", ""]
    if not p.cristais:
        lin.append("(nenhum cristal)")
    for i, c in enumerate(p.cristais, 1):
        onde = f"camadas {c.na}–{c.fim_na_base}" if c.modo == "sobrepor" else f"camada {c.na}"
        lin.append(f"{i}. [{c.estado:^12}] {c.id} {c.nome}: {c.origem} {c.de}–{c.ate} → {c.modo} na base, {onde}")
        if c.medidas.get("motivo"):
            lin.append(f"   {c.medidas['motivo']}")
    return "\n".join(lin)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mesclagem", description="Mesclagem: cristais de várias IAs sobre uma base")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("nova", help="cria uma mescla")
    a.add_argument("nome"); a.add_argument("--base", required=True)
    a.add_argument("--tarefa", action="append", help="nome=pasta_ou_arquivo (pode repetir)")
    a.add_argument("--epocas", type=int, default=3); a.add_argument("--max-tok", type=int, default=192)

    a = sub.add_parser("cristal", help="adiciona um cristal líquido à pilha")
    a.add_argument("nome"); a.add_argument("--origem", required=True)
    a.add_argument("--de", type=int, required=True); a.add_argument("--ate", type=int, required=True)
    a.add_argument("--na", type=int, required=True, help="camada da base onde ele entra")
    a.add_argument("--modo", choices=["adicionar", "sobrepor"], default="adicionar")
    a.add_argument("--cobre", type=int, default=0, help="sobrepor: quantas camadas da base substituir")
    a.add_argument("--tarefa", default=""); a.add_argument("--rotulo", default="")

    a = sub.add_parser("remover", help="tira um cristal da pilha"); a.add_argument("nome"); a.add_argument("cristal")

    a = sub.add_parser("mapa", help="mede onde cada IA é boa e sugere cristais")
    a.add_argument("nome"); a.add_argument("--doadora", action="append", required=True)
    a.add_argument("--trechos", type=int, default=10)
    a.add_argument("--adicionar", action="store_true", help="já coloca as sugestões na pilha (líquidas)")

    a = sub.add_parser("cristalizar", help="treina um cristal e decide se ele entra")
    a.add_argument("nome"); a.add_argument("cristal", nargs="?", help="id (padrão: todos os líquidos, em ordem)")
    a.add_argument("--sem-controle", action="store_true")
    a.add_argument("--sem-espaco", action="store_true", help="não começar pelo tradutor universal")

    a = sub.add_parser("ver", help="mostra a pilha"); a.add_argument("nome")
    a = sub.add_parser("gerar", help="gera texto mostrando qual cristal escreveu cada pedaço")
    a.add_argument("nome"); a.add_argument("prompt"); a.add_argument("-n", type=int, default=120)

    a = sub.add_parser("painel", help="abre o painel no navegador")
    a.add_argument("--porta", type=int, default=7862); a.add_argument("--sem-navegador", action="store_true")

    a = sub.add_parser("espaco", help="tradutor universal (espaço comum entre IAs)")
    a.add_argument("--modelo", action="append", help="IAs fundadoras do atlas")
    a.add_argument("--texto", action="append", help="textos de calibração")
    a.add_argument("--k", type=int, default=512, help="dimensões do espaço comum")
    a.add_argument("--adicionar", action="append", help="coloca uma IA nova num atlas que já existe")

    a = sub.add_parser("selar", help="vira um modelo comum / .gguf (só quando cabe)")
    a.add_argument("nome"); a.add_argument("--gguf", default="q8_0", help="q8_0, f16 ou 'nenhum'")
    a.add_argument("--lmstudio", action="store_true")

    r = ap.parse_args(argv)

    if r.cmd == "nova":
        if (MESCLAS / r.nome / "pilha.json").exists():
            raise SystemExit(f"a mescla '{r.nome}' já existe")
        p = Pilha(r.nome, r.base, tarefas=_tarefas(r.tarefa), epocas=r.epocas, max_tok=r.max_tok)
        print(f"criada em {p.salvar()}")
        return
    if r.cmd == "painel":
        from .painel import abrir
        abrir(r.porta, navegador=not r.sem_navegador)
        return
    if r.cmd == "espaco":
        from .espaco import Espaco
        import fusao
        e = Espaco()
        if r.adicionar:
            for m in r.adicionar:
                e.adicionar_modelo(m)
            return
        if not r.modelo or not r.texto:
            raise SystemExit("use --modelo (2 ou mais) e --texto, ou --adicionar")
        print(json.dumps(e.construir(r.modelo, fusao.textos_de(r.texto), k=r.k), ensure_ascii=False, indent=1)[:2000])
        return

    p = Pilha.abrir(r.nome)
    if r.cmd == "cristal":
        c = p.adicionar(r.origem, r.de, r.ate, r.na, r.modo, r.tarefa, r.cobre, r.rotulo)
        p.salvar(p._pasta)
        print(f"{c.id} adicionado (líquido): {c.nome}")
    elif r.cmd == "remover":
        c = p.cristal(r.cristal)
        p.cristais.remove(c)
        arq = p.arquivo_cristal(c.id)
        if arq.exists():
            arq.unlink()
        p.salvar(p._pasta)
        print(f"{c.id} removido")
    elif r.cmd == "mapa":
        from . import mapa
        m = mapa.medir(p, r.doadora, n_trechos=r.trechos)
        (p._pasta / "mapa.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
        for tarefa in p.tarefas:
            print(f"\n== {tarefa}")
            for s in mapa.sugerir(m, p.base, tarefa):
                print(f"  {s['origem']} {s['de']}–{s['ate']} → camada {s['na']}: {s['motivo']}")
                if r.adicionar:
                    c = p.adicionar(s["origem"], s["de"], s["ate"], s["na"], s["modo"], tarefa)
                    print(f"    adicionado como {c.id}")
        if r.adicionar:
            p.salvar(p._pasta)
    elif r.cmd == "cristalizar":
        from . import cristalizar
        from .espaco import Espaco
        esp = None if r.sem_espaco else Espaco()
        if esp is not None and esp.atlas is None:
            esp = None
        ids = [r.cristal] if r.cristal else [c.id for c in p.cristais if c.estado == "liquido"]
        if not ids:
            print("nenhum cristal líquido para cristalizar")
        for cid in ids:
            cristalizar.cristalizar(p, cid, controle=not r.sem_controle, espaco=esp)
        print("\n" + ver(p))
    elif r.cmd == "ver":
        print(ver(p))
    elif r.cmd == "gerar":
        from .ia import IAMesclada
        ia = IAMesclada(p)
        texto, pedacos = ia.gerar(r.prompt, n=r.n)
        cor = {c.id: 31 + i % 6 for i, c in enumerate(ia.cristais)}
        saida = []
        for pd in pedacos:
            top = max(pd["portoes"].items(), key=lambda kv: kv[1], default=(None, 0))
            saida.append(f"\033[{cor[top[0]]}m{pd['texto']}\033[0m" if top[0] and top[1] > 0.5 else pd["texto"])
        print(r.prompt + "".join(saida))
        print("\n" + "  ".join(f"\033[{v}m■ {k}\033[0m" for k, v in cor.items()) + "  (sem cor = só a base)")
    elif r.cmd == "selar":
        from . import selar
        import fusao
        textos = [t for v in p.tarefas.values() for t in fusao.textos_de(v)][:96]
        res = selar.selar(p, textos, gguf=None if r.gguf == "nenhum" else r.gguf, lmstudio=r.lmstudio)
        print(fusao.relatorio(res))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
