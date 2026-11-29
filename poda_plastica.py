"""Costureiro · poda com reabilitação, do começo ao fim (para rodar no RunPod).

  1. O professor (Qwen3.8-27B) resolve milhares de problemas — matemática e EDOs/EDPs; só as soluções certas ficam.
  2. O professor anota cada solução (as 20 palavras mais prováveis em cada ponto), se o vocabulário for o mesmo.
  3. Mede o aluno original (Qwen3.6-35B-A3B) em AIME 2025/2026, MATH-500 e EDPs.
  4. Em etapas (ex.: 256 → 192 → 128 especialistas por camada): mede quais especialistas trabalham nas soluções,
     corta os outros, reabilita com as soluções e as notas do professor, e mede de novo.
  5. Avaliação completa do modelo final e .gguf Q4_K_M (o que roda no PC), mais o relatório.

Cada passo pula se já estiver pronto (dá para parar e continuar). Cada um roda num processo separado, para a
memória da placa ficar livre entre o vLLM e o treino.

    python poda_plastica.py --etapas 192 128
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
PY = sys.executable
SAIDA = AQUI / "resultados" / "poda"
DADOS = AQUI / "dados_poda"
MODELOS = AQUI / "poda"


def log(msg):
    linha = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(linha, flush=True)
    SAIDA.mkdir(parents=True, exist_ok=True)
    with open(SAIDA / "gerente.log", "a", encoding="utf-8") as f:
        f.write(linha + "\n")


def rodar(nome: str, cmd: list[str], pronto: Path | None = None) -> None:
    if pronto is not None and pronto.exists():
        log(f"pulando {nome} (já feito)")
        return
    log(f"→ {nome}")
    t0 = time.time()
    with open(SAIDA / f"{nome}.log", "w", encoding="utf-8") as arq:
        p = subprocess.run(cmd, cwd=AQUI, stdout=arq, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
    if p.returncode != 0:
        log(f"✗ {nome} falhou (código {p.returncode}); veja {SAIDA / (nome + '.log')}")
        raise SystemExit(1)
    log(f"✓ {nome} ({(time.time() - t0) / 60:.0f} min)")


def apagar_do_cache(repo: str):
    """Libera o disco: tira um modelo do cache do Hugging Face depois de usado."""
    hf = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    d = hf / ("models--" + repo.replace("/", "--"))
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
        log(f"  {repo} apagado do cache (disco)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aluno", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--professor", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--etapas", type=int, nargs="+", default=[192, 128], help="especialistas por camada após cada corte")
    ap.add_argument("--neuronios-final", type=int, default=None, help="neurônios por especialista no último corte")
    ap.add_argument("--passos", type=int, default=300, help="passos de reabilitação por etapa")
    ap.add_argument("--acumular", type=int, default=8)
    ap.add_argument("--max-textos-medir", type=int, default=600)
    ap.add_argument("--tentativas", type=int, default=2)
    ap.add_argument("--max-novos-professor", type=int, default=6144)
    ap.add_argument("--amostras", type=int, default=4)
    ap.add_argument("--max-novos-prova", type=int, default=16384)
    ap.add_argument("--modo", default="misto", choices=["misto", "professor"],
                    help="misto: coleções abertas conferidas + professor nos difíceis/EDPs/português; professor: ele resolve tudo")
    ap.add_argument("--n-openmath", type=int, default=4000)
    ap.add_argument("--n-nemotron", type=int, default=3000)
    ap.add_argument("--n-dificeis", type=int, default=1500)
    ap.add_argument("--n-pt", type=int, default=600)
    ap.add_argument("--n-gsm8k", type=int, default=500)
    ap.add_argument("--n-math", type=int, default=2000)
    ap.add_argument("--n-aime", type=int, default=900)
    ap.add_argument("--n-numina", type=int, default=1000)
    ap.add_argument("--n-edp", type=int, default=1500)
    ap.add_argument("--amostras-aime", type=int, default=8)
    ap.add_argument("--limite-queda", type=float, default=3.0,
                    help="para de podar se a nota média cair mais que isto (pontos) em relação ao original")
    ap.add_argument("--manter-professor", action="store_true", help="não apaga o professor do cache depois de anotar")
    ap.add_argument("--fp8-professor", action="store_true", help="professor em FP8 ao resolver (mais rápido)")
    ap.add_argument("--motor", default="vllm", choices=["vllm", "hf"], help="hf só para testes com modelos pequenos")
    ap.add_argument("--provas", nargs="+", default=None, help="provas (padrão: todas)")
    a = ap.parse_args()
    for d in (SAIDA, DADOS, MODELOS):
        d.mkdir(parents=True, exist_ok=True)
    log(f"poda com reabilitação: aluno {a.aluno}, professor {a.professor}, etapas {a.etapas}")
    json.dump(vars(a), open(SAIDA / "config.json", "w"), indent=1)

    # 1-2. professor
    sol = DADOS / "solucoes.jsonl"
    comum = ["--professor", a.professor, "--aluno", a.aluno, "--saida", str(sol), "--n", str(a.tentativas),
             "--max-novos", str(a.max_novos_professor), "--motor", a.motor, *(["--fp8"] if a.fp8_professor else [])]
    if a.modo == "misto":
        cmd = [PY, "professor_mat.py", "misto", *comum, "--n-openmath", str(a.n_openmath), "--n-nemotron",
               str(a.n_nemotron), "--n-dificeis", str(a.n_dificeis), "--n-aime", str(a.n_aime), "--n-edp", str(a.n_edp),
               "--n-pt", str(a.n_pt)]
    else:
        cmd = [PY, "professor_mat.py", "resolver", *comum, "--n-gsm8k", str(a.n_gsm8k), "--n-math", str(a.n_math),
               "--n-aime", str(a.n_aime), "--n-numina", str(a.n_numina), "--n-edp", str(a.n_edp)]
    rodar("professor_resolve", cmd, pronto=sol.with_suffix(".resumo.json"))
    notas = DADOS / "notas"
    mesmo = subprocess.run([PY, "professor_mat.py", "vocabulario", a.aluno, a.professor], cwd=AQUI).returncode == 0
    log("professor e aluno com o mesmo vocabulário: a reabilitação usa as notas do professor" if mesmo else
        "vocabulários diferentes: a reabilitação usa só o texto das soluções")
    if mesmo:
        rodar("professor_anota", [PY, "professor_mat.py", "anotar", "--professor", a.professor, "--solucoes", str(sol),
                                  "--saida", str(notas), "--motor", a.motor], pronto=notas / "pronto")
        (notas / "pronto").touch()
    if not a.manter_professor:
        apagar_do_cache(a.professor)

    # 3. aluno original
    prova = ["--amostras", str(a.amostras), "--amostras-aime", str(a.amostras_aime), "--max-novos",
             str(a.max_novos_prova), "--motor", a.motor, *(["--provas", *a.provas] if a.provas else [])]
    rodar("aval_original", [PY, "aval_mat.py", "--modelo", a.aluno, "--rotulo", f"{a.aluno.split('/')[-1]} (original)",
                            *prova, "--saida", str(SAIDA / "aval_00_original")], pronto=SAIDA / "aval_00_original.json")

    # 4. cortar e reabilitar, em etapas (ao retomar, começa da última etapa já reabilitada)
    parada = SAIDA / "parada.json"
    if parada.exists():                                          # a trava já parou a poda numa rodada anterior
        a.etapas = json.loads(parada.read_text(encoding="utf-8"))["etapas"]
        log(f"retomando: a poda tinha parado nas etapas {a.etapas}")
    atual = a.aluno
    feitas = [i for i, n in enumerate(a.etapas, 1) if (MODELOS / f"e{i}-{n}-reab" / "reabilitacao.json").exists()]
    inicio = max(feitas) if feitas else 1
    if feitas:
        atual = str(MODELOS / f"e{inicio - 1}-{a.etapas[inicio - 2]}-reab") if inicio > 1 else a.aluno
    for i, n in enumerate(a.etapas, 1):
        if i < inicio:
            continue
        ultimo = i == len(a.etapas)
        podado, reab = MODELOS / f"e{i}-{n}", MODELOS / f"e{i}-{n}-reab"
        medida = MODELOS / f"medida_e{i}.pt"
        if not (reab / "reabilitacao.json").exists():
            rodar(f"e{i}_medir", [PY, "poda.py", "medir", "--modelo", str(atual), "--textos", str(sol),
                                  "--max-textos", str(a.max_textos_medir), "--saida", str(medida)], pronto=medida)
            corte = [PY, "poda.py", "cortar", "--modelo", str(atual), "--medida", str(medida), "--especialistas", str(n),
                     "--saida", str(podado)]
            if ultimo and a.neuronios_final:
                corte += ["--neuronios", str(a.neuronios_final)]
            rodar(f"e{i}_cortar", corte, pronto=podado / "poda.json")
            rodar(f"e{i}_reabilitar", [PY, "reabilitar.py", "--modelo", str(podado), "--solucoes", str(sol),
                                       *(["--notas", str(notas)] if mesmo else []), "--saida", str(reab),
                                       "--passos", str(a.passos), "--acumular", str(a.acumular)],
                  pronto=reab / "reabilitacao.json")
            shutil.rmtree(podado, ignore_errors=True)          # disco: o podado sem reabilitar não é mais preciso
        rotulo = f"podado {n} especialistas + reabilitação"
        av = SAIDA / f"aval_{i:02d}_e{i}"
        if ultimo:
            rodar(f"aval_e{i}", [PY, "aval_mat.py", "--modelo", str(reab), "--rotulo", rotulo, *prova,
                                 "--saida", str(av)], pronto=av.with_suffix(".json"))
        else:                                                    # etapa do meio: prova rápida
            rapida = a.provas or ["aime_2025", "math500", "edp"]
            rodar(f"aval_e{i}", [PY, "aval_mat.py", "--modelo", str(reab), "--rotulo", rotulo, "--provas", *rapida,
                                 "--n-math500", "200", "--amostras", "2", "--amostras-aime", "4", "--max-novos",
                                 str(a.max_novos_prova), "--motor", a.motor, "--saida", str(av)],
                  pronto=av.with_suffix(".json"))
        # trava: compara com o original nas mesmas questões
        import aval_mat
        dif = aval_mat.comparar(json.loads((SAIDA / "aval_00_original.json").read_text(encoding="utf-8")),
                                json.loads(av.with_suffix(".json").read_text(encoding="utf-8")))
        media = sum(dif.values()) / max(len(dif), 1)
        log(f"  etapa {i} ({n} especialistas) contra o original: " +
            ", ".join(f"{k} {v:+.1f}" for k, v in dif.items()) + f" · média {media:+.1f} pontos")
        if media < -a.limite_queda and i > 1:
            log(f"  caiu mais de {a.limite_queda} pontos: a poda para aqui e fica a etapa {i - 1}")
            shutil.rmtree(reab, ignore_errors=True)
            av.with_suffix(".json").rename(av.with_name(av.name + "_descartada.json"))
            atual = str(MODELOS / f"e{i - 1}-{a.etapas[i - 2]}-reab")
            a.etapas = a.etapas[: i - 1]
            parada.write_text(json.dumps({"etapas": a.etapas, "motivo": dif}, ensure_ascii=False), encoding="utf-8")
            break
        if media < -a.limite_queda:
            log("  já a primeira etapa caiu mais que o limite: sigo com ela (é o menor corte), mas veja o relatório")
        if i > 1:                                                # disco: a reabilitação anterior já serviu
            shutil.rmtree(MODELOS / f"e{i - 1}-{a.etapas[i - 2]}-reab", ignore_errors=True)
        atual = reab
        if media < -a.limite_queda:
            a.etapas = a.etapas[:i]
            parada.write_text(json.dumps({"etapas": a.etapas, "motivo": dif}, ensure_ascii=False), encoding="utf-8")
            break

    # 5. .gguf e relatório
    final = Path(atual)
    nome = f"costureiro-mat-{a.aluno.split('/')[-1]}-{a.etapas[-1]}esp"
    q4, q5 = MODELOS / f"{nome}.Q4_K_M.gguf", MODELOS / f"{nome}.Q5_K_M.gguf"
    rodar("gguf", [PY, "-c", "import exportar; from pathlib import Path; "
                   f"b = exportar.para_gguf(Path({str(final)!r}), Path({str(MODELOS / (nome + '.bf16.gguf'))!r}), 'bf16'); "
                   f"exportar.quantizar(b, Path({str(q5)!r}), 'Q5_K_M'); "
                   f"exportar.quantizar(b, Path({str(q4)!r}), 'Q4_K_M'); b.unlink()"], pronto=q4)
    avs = sorted(str(p) for p in SAIDA.glob("aval_*.json"))
    subprocess.run([PY, "aval_mat.py", "--juntar", *avs, "--saida", str(SAIDA / "RESULTADO")], cwd=AQUI)
    log(f"pronto: {q5.name} ({q5.stat().st_size / 1e9:.1f} GB) e {q4.name} ({q4.stat().st_size / 1e9:.1f} GB) · "
        f"relatório {SAIDA / 'RESULTADO.md'}")


if __name__ == "__main__":
    main()
