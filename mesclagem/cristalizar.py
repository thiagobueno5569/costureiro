"""Cristalizar um cristal: treinar, medir e decidir se ele entra na pilha.

1. Mede a pilha atual (só os cristais já cristalizados) em cada tarefa.
2. Treina SÓ os tradutores e o portão do cristal novo (todas as IAs e os cristais antigos ficam congelados).
3. Controle: treina o MESMO cristal, no mesmo lugar e pelo mesmo tempo, mas com o bloco vindo da própria base.
   Se o controle ganha quase o mesmo, o ganho era de "ajuste fino barato" (a ponte treinada), não da outra IA —
   foi exatamente o que a orquestra Coder + Coder mostrou no Costureiro.
4. Veredito:
     cristalizado  ganho na tarefa − ganho do controle ≥ margem  E  nenhuma outra tarefa piora mais que a tolerância
     turvo         caso contrário (o arquivo fica guardado, mas o cristal sai da pilha)

Bits por caractere são só uma pista: no Costureiro, perplexidade melhor não virou acerto melhor em HumanEval.
Antes de confiar num cristal, confira com o avaliar.py na prova de verdade.
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nucleo  # noqa: E402

from .ia import IAMesclada  # noqa: E402
from .pilha import Pilha  # noqa: E402


class Parado(Exception):
    pass


def dados(pilha: Pilha, seed: int = 0) -> tuple[dict, dict]:
    rng = random.Random(seed)
    treino, teste = {}, {}
    for t, arqs in pilha.tarefas.items():
        tr = nucleo.fatiar(nucleo.ler_textos(arqs), rng)
        rng.shuffle(tr)
        n_teste = max(3, len(tr) // 7)
        teste[t] = tr[:n_teste]
        treino[t] = tr[n_teste:n_teste + pilha.max_trechos]
    return treino, teste


def _nada(*a, **k):
    pass


def _treinar(ia: IAMesclada, cid: str, pilha: Pilha, treino: dict, teste: dict, tarefa: str,
             log=print, parar=lambda: False, progresso=lambda f, m: None, rotulo="cristal", parte=(0.0, 1.0),
             evento=_nada):
    """Treina a junta `cid`. Mistura 25% de texto das outras tarefas, para o portão aprender a ficar fechado nelas.
    Guarda a melhor época no texto de teste da tarefa."""
    j = ia.juntas[cid]
    opt = torch.optim.AdamW(j.parameters(), lr=pilha.lr, weight_decay=0.0)
    rng = random.Random(1)
    outras = [t for k, v in treino.items() if k != tarefa for t in v]
    lote = list(treino[tarefa]) + rng.sample(outras, min(len(outras), len(treino[tarefa]) // 3))
    if not lote:
        raise ValueError(f"sem texto de treino para a tarefa '{tarefa}'")
    melhor, estado, curva = float("inf"), None, []
    passos = pilha.epocas * len(lote)
    feito = 0
    for ep in range(pilha.epocas):
        rng.shuffle(lote)
        j.train()
        soma = 0.0
        for t in lote:
            if parar():
                raise Parado()
            ids, offs = ia.ids(t)
            if len(ids) < 8:
                continue
            nll, uso = ia.perda(ids, treinando=cid)
            bits = nll / max(offs[-1][1], 1) / 0.6931471805599453
            perda = bits + pilha.esparsidade * uso
            opt.zero_grad()
            perda.backward()
            torch.nn.utils.clip_grad_norm_(j.parameters(), 1.0)
            opt.step()
            soma += bits.item()
            feito += 1
            evento("passo", {"serie": rotulo, "passo": feito, "bits": bits.item(), "portao": uso.item()})
            if feito % 10 == 0:
                progresso(parte[0] + (parte[1] - parte[0]) * feito / passos, f"{rotulo}: época {ep + 1}, passo {feito}/{passos}")
        j.eval()
        bpc, _ = ia.medir(teste[tarefa])
        curva.append({"epoca": ep + 1, "treino": soma / max(len(lote), 1), "teste": bpc})
        evento("epoca", {"serie": rotulo, **curva[-1]})
        log(f"  {rotulo} época {ep + 1}: treino {soma / max(len(lote), 1):.3f}  teste {bpc:.3f} bits/caractere")
        if bpc < melhor:
            melhor, estado = bpc, {k: v.detach().clone() for k, v in j.state_dict().items()}
    j.load_state_dict(estado)
    return curva


def cristalizar(pilha: Pilha, cid: str, controle: bool = True, espaco=None, log=print, parar=lambda: False,
                progresso=lambda f, m: None, evento=_nada) -> dict:
    """evento(tipo, dados): 'fase' {fase, texto}, 'passo' {serie, passo, bits, portao}, 'epoca' {serie, epoca, treino, teste},
    'medida' {quando: sem|com|controle, bpc: {tarefa: valor}}. Usado pelo painel para desenhar o treino ao vivo."""
    t0 = time.time()
    L = lambda m: log(f"[{(time.time() - t0) / 60:5.1f} min] {m}")  # noqa: E731
    torch.manual_seed(0)
    c = pilha.cristal(cid)
    tarefa = c.tarefa or next(iter(pilha.tarefas), "")
    if tarefa not in pilha.tarefas:
        raise ValueError(f"o cristal {cid} não tem tarefa com texto (tarefas: {', '.join(pilha.tarefas) or 'nenhuma'})")
    treino, teste = dados(pilha)
    antes = [x.id for x in pilha.cristalizados() if x.id != cid]
    manter = [pilha.base] + [x.origem for x in pilha.cristais]
    nucleo.manter_so(manter)

    with nucleo.TRAVA:
        progresso(0.02, "medindo a pilha atual")
        L(f"pilha atual: {len(antes)} cristal(is) cristalizado(s)")
        ia0 = IAMesclada(pilha, ativos=antes, log=L)
        evento("fase", {"fase": "medindo", "texto": "medindo a pilha atual"})
        sem = {t: ia0.medir(v)[0] for t, v in teste.items()}
        evento("medida", {"quando": "sem", "bpc": sem})
        L("sem o cristal: " + ", ".join(f"{t} {b:.3f}" for t, b in sem.items()))
        del ia0

        L(f"treinando {cid} ({c.nome}): {c.origem} camadas {c.de}–{c.ate} → base camada {c.na} ({c.modo})")
        ini = treino[tarefa][:48]
        ia = IAMesclada(pilha, ativos=antes + [cid], iniciar=ini, espaco=espaco, trocas={cid: c.origem}, log=L)
        n_par = ia.juntas[cid].n_treinaveis()
        evento("fase", {"fase": "cristal", "texto": f"treinando os tradutores de {cid} ({n_par:,} números)".replace(",", ".")})
        curva = _treinar(ia, cid, pilha, treino, teste, tarefa, L, parar, progresso, "cristal",
                         (0.05, 0.5 if controle else 0.9), evento)
        com, portao = {}, {}
        for t, v in teste.items():
            com[t], uso = ia.medir(v)
            portao[t] = uso.get(cid, 0.0)
        evento("medida", {"quando": "com", "bpc": com, "portao": portao})
        L("com o cristal: " + ", ".join(f"{t} {b:.3f} (portão {100 * portao[t]:.0f}%)" for t, b in com.items()))
        ia.salvar_cristal(cid)
        del ia

        ctrl = None
        if controle:
            L(f"controle: o mesmo cristal, com o bloco vindo da própria base ({Path(pilha.base).name})")
            n_base = len(nucleo.camadas(nucleo.carregar_modelo(pilha.base)[1]))
            de, ate = min(c.de, n_base - 1), min(c.ate, n_base - 1)
            c_orig = (c.de, c.ate)
            c.de, c.ate = de, ate
            try:
                iac = IAMesclada(pilha, ativos=antes + [cid], iniciar=ini, trocas={cid: pilha.base}, log=L)
                evento("fase", {"fase": "controle", "texto": "treinando o controle (o mesmo cristal com o bloco da própria base)"})
                _treinar(iac, cid, pilha, treino, teste, tarefa, L, parar, progresso, "controle", (0.5, 0.92), evento)
                ctrl = {t: iac.medir(v)[0] for t, v in teste.items()}
                evento("medida", {"quando": "controle", "bpc": ctrl})
                del iac
            finally:
                c.de, c.ate = c_orig
            L("controle: " + ", ".join(f"{t} {b:.3f}" for t, b in ctrl.items()))

    ganho = sem[tarefa] - com[tarefa]
    ganho_ctrl = (sem[tarefa] - ctrl[tarefa]) if ctrl else 0.0
    piora = {t: com[t] - sem[t] for t in teste if t != tarefa}
    pior = max(piora.values(), default=0.0)
    if ganho - ganho_ctrl >= pilha.margem and pior <= pilha.tolerancia:
        c.estado = "cristalizado"
        motivo = (f"ganhou {ganho:.3f} bits/caractere em {tarefa}"
                  + (f", {ganho - ganho_ctrl:.3f} a mais que o controle" if ctrl else " (sem controle)"))
    else:
        c.estado = "turvo"
        if ganho - ganho_ctrl < pilha.margem:
            motivo = (f"ganho em {tarefa} ({ganho:.3f}) não passou do controle ({ganho_ctrl:.3f}) pela margem "
                      f"de {pilha.margem}: o ganho vinha do tradutor treinado, não da outra IA" if ctrl else
                      f"ganho em {tarefa} ({ganho:.3f}) menor que a margem de {pilha.margem}")
        else:
            t_pior = max(piora, key=piora.get)
            motivo = f"piorou {pior:.3f} bits/caractere em {t_pior} (tolerância {pilha.tolerancia})"
    c.medidas = {"tarefa": tarefa, "bpc_sem": sem, "bpc_com": com, "bpc_controle": ctrl, "portao_medio": portao,
                 "ganho": ganho, "ganho_controle": ganho_ctrl if ctrl else None, "curva": curva,
                 "parametros_treinados": n_par, "motivo": motivo, "minutos": (time.time() - t0) / 60,
                 "quando": time.strftime("%Y-%m-%d %H:%M")}
    pilha.salvar(getattr(pilha, "_pasta", None))
    L(f"{cid} → {c.estado.upper()}: {motivo}")
    progresso(1.0, c.estado)
    return c.medidas
