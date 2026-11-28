"""Problemas de equações diferenciais (EDOs e EDPs) com conferência automática pelo SymPy.

Cada problema nasce de uma solução conhecida (a equação é montada a partir dela), mas a conferência NÃO compara
com essa solução: ela substitui a resposta do professor na equação e nas condições. Qualquer resposta certa passa
(inclusive escrita de outro jeito), e qualquer resposta que não satisfaz a equação é descartada.

Tipos: EDO linear de 1ª ordem, EDO de 2ª ordem com coeficientes constantes, calor, onda, Laplace no retângulo
e transporte — todos com condições que tornam a solução única.

A resposta final deve vir em \\boxed{...} como expressão do SymPy, por exemplo \\boxed{u(x,t) = exp(-2*t)*sin(x)}.
"""
from __future__ import annotations

import random
import re

import sympy as sp

x, t, y = sp.symbols("x t y", real=True)
INSTRUCAO = ("Give the final answer as a SymPy-style expression inside \\boxed{}, for example "
             "\\boxed{u(x,t) = exp(-2*t)*sin(x)}. Use exp, sin, cos, sinh, cosh, sqrt, pi and ** for powers.")


def _expr_aleatoria(rng: random.Random, var):
    a = sp.Integer(rng.choice([1, 2, 3, -1, -2]))
    b = sp.Integer(rng.choice([1, 2, 3]))
    return rng.choice([a * sp.exp(b * var), a * var ** 2 + b, a * sp.sin(b * var), a * sp.cos(b * var) + b * var,
                       a * var * sp.exp(-var)])


def gerar(rng: random.Random) -> dict:
    tipo = rng.choice(["edo1", "edo2", "calor", "onda", "laplace", "transporte"])
    yf = sp.Function("y")
    if tipo == "edo1":
        p = sp.Integer(rng.choice([1, 2, 3, -1]))
        sol = _expr_aleatoria(rng, x) + sp.Integer(rng.choice([1, -1, 2])) * sp.exp(-p * x)
        q = sp.simplify(sp.diff(sol, x) + p * sol)
        y0 = sp.simplify(sol.subs(x, 0))
        enun = f"Solve the ODE y'(x) + {p}*y(x) = {sp.sstr(q)} with y(0) = {sp.sstr(y0)}. Find y(x)."
        return {"tipo": tipo, "enunciado": enun, "var": "y", "args": ["x"],
                "eq": f"Derivative(F, x) + ({sp.sstr(p)})*F - ({sp.sstr(q)})", "conds": [("0", sp.sstr(y0))],
                "conds_d": [], "ref": sp.sstr(sol)}
    if tipo == "edo2":
        r1, r2 = rng.sample([-3, -2, -1, 1, 2], 2)
        a, b = -(r1 + r2), r1 * r2                           # y'' + a y' + b y = f, raízes r1, r2
        part = _expr_aleatoria(rng, x)
        sol = sp.Integer(rng.choice([1, 2, -1])) * sp.exp(r1 * x) + sp.Integer(rng.choice([1, -1, 3])) * sp.exp(r2 * x) + part
        f = sp.simplify(sp.diff(sol, x, 2) + a * sp.diff(sol, x) + b * sol)
        y0, yp0 = sp.simplify(sol.subs(x, 0)), sp.simplify(sp.diff(sol, x).subs(x, 0))
        enun = (f"Solve y''(x) + ({a})*y'(x) + ({b})*y(x) = {sp.sstr(f)} with y(0) = {sp.sstr(y0)} and "
                f"y'(0) = {sp.sstr(yp0)}. Find y(x).")
        return {"tipo": tipo, "enunciado": enun, "var": "y", "args": ["x"],
                "eq": f"Derivative(F, x, 2) + ({a})*Derivative(F, x) + ({b})*F - ({sp.sstr(f)})",
                "conds": [("0", sp.sstr(y0))], "conds_d": [("0", sp.sstr(yp0))], "ref": sp.sstr(sol)}
    if tipo == "calor":
        k = sp.Integer(rng.choice([1, 2, 3]))
        n1, n2 = rng.sample([1, 2, 3, 4], 2)
        c1, c2 = sp.Integer(rng.choice([1, 2, 3])), sp.Integer(rng.choice([-1, 1, 2]))
        f0 = c1 * sp.sin(n1 * x) + c2 * sp.sin(n2 * x)
        sol = c1 * sp.exp(-k * n1 ** 2 * t) * sp.sin(n1 * x) + c2 * sp.exp(-k * n2 ** 2 * t) * sp.sin(n2 * x)
        enun = (f"Solve the heat equation u_t = {k}*u_xx for 0 < x < pi, t > 0, with u(0,t) = u(pi,t) = 0 and "
                f"u(x,0) = {sp.sstr(f0)}. Find u(x,t).")
        return {"tipo": tipo, "enunciado": enun, "var": "u", "args": ["x", "t"],
                "eq": f"Derivative(F, t) - ({k})*Derivative(F, x, 2)",
                "contorno": [("x", "0"), ("x", "pi")], "inicial": sp.sstr(f0), "ref": sp.sstr(sol)}
    if tipo == "onda":
        c = sp.Integer(rng.choice([1, 2, 3]))
        n = rng.choice([1, 2, 3])
        A, B = sp.Integer(rng.choice([1, 2, -1])), sp.Integer(rng.choice([0, 1, 2]))
        f0, g0 = A * sp.sin(n * x), B * c * n * sp.sin(n * x)
        sol = (A * sp.cos(c * n * t) + B * sp.sin(c * n * t)) * sp.sin(n * x)
        enun = (f"Solve the wave equation u_tt = {c**2}*u_xx for 0 < x < pi, t > 0, with u(0,t) = u(pi,t) = 0, "
                f"u(x,0) = {sp.sstr(f0)} and u_t(x,0) = {sp.sstr(g0)}. Find u(x,t).")
        return {"tipo": tipo, "enunciado": enun, "var": "u", "args": ["x", "t"],
                "eq": f"Derivative(F, t, 2) - ({c**2})*Derivative(F, x, 2)",
                "contorno": [("x", "0"), ("x", "pi")], "inicial": sp.sstr(f0), "inicial_d": sp.sstr(g0),
                "ref": sp.sstr(sol)}
    if tipo == "laplace":
        n = rng.choice([1, 2, 3])
        A = sp.Integer(rng.choice([1, 2, 3]))
        sol = A * sp.sin(n * x) * sp.sinh(n * y) / sp.sinh(n * sp.pi)
        enun = (f"Solve Laplace's equation u_xx + u_yy = 0 on the square 0 < x < pi, 0 < y < pi, with u(0,y) = "
                f"u(pi,y) = 0, u(x,0) = 0 and u(x,pi) = {sp.sstr(A * sp.sin(n * x))}. Find u(x,y).")
        return {"tipo": tipo, "enunciado": enun, "var": "u", "args": ["x", "y"],
                "eq": "Derivative(F, x, 2) + Derivative(F, y, 2)",
                "contorno": [("x", "0"), ("x", "pi"), ("y", "0")], "topo": sp.sstr(A * sp.sin(n * x)),
                "ref": sp.sstr(sol)}
    c = sp.Integer(rng.choice([1, 2, -1, 3]))
    f0 = _expr_aleatoria(rng, x)
    sol = f0.subs(x, x - c * t)
    enun = f"Solve the transport equation u_t + ({c})*u_x = 0 for all real x, t > 0, with u(x,0) = {sp.sstr(f0)}. Find u(x,t)."
    return {"tipo": "transporte", "enunciado": enun, "var": "u", "args": ["x", "t"],
            "eq": f"Derivative(F, t) + ({c})*Derivative(F, x)", "inicial": sp.sstr(f0), "ref": sp.sstr(sol)}


# ------------------------------------------------------------------------------------------------ conferência
_LOCAIS = {"x": x, "t": t, "y": y, "pi": sp.pi, "e": sp.E, "E": sp.E, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos,
           "tan": sp.tan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "sqrt": sp.sqrt, "log": sp.log,
           "ln": sp.log}


def ultima_caixa(texto: str) -> str | None:
    """Conteúdo do último \\boxed{...} (com chaves aninhadas)."""
    i = texto.rfind("\\boxed{")
    if i < 0:
        return None
    j, n = i + len("\\boxed{"), 1
    k = j
    while k < len(texto) and n:
        n += {"{": 1, "}": -1}.get(texto[k], 0)
        k += 1
    return texto[j:k - 1] if n == 0 else None


def interpretar(resp: str):
    """Texto da caixa → expressão do SymPy (aceita 'u(x,t) = ...', LaTeX simples e ^)."""
    s = resp.strip()
    if "=" in s:
        s = s.split("=")[-1]
    trocas = [(r"\\left|\\right", ""), (r"\\cdot|\\times", "*"), (r"\\pi", "pi"), (r"\\(sin|cos|tan|sinh|cosh|tanh|exp|ln|log)", r"\1"),
              (r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)"), (r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))"),
              (r"e\^\{([^{}]*)\}", r"exp(\1)"), (r"\^", "**"), (r"\{", "("), (r"\}", ")"), (r"\\,|\\;|\\!", "")]
    for a, b in trocas:
        s = re.sub(a, b, s)
    from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                            standard_transformations)
    return parse_expr(s, local_dict=dict(_LOCAIS), transformations=standard_transformations +
                      (implicit_multiplication_application, convert_xor))


def _zero(e, vars_, rng: random.Random, n: int = 6) -> bool:
    e = sp.simplify(e)
    if e == 0:
        return True
    f = sp.lambdify(vars_, e, "math")
    for _ in range(n):                                      # pontos ao acaso (simplify às vezes não basta)
        try:
            v = complex(f(*[rng.uniform(0.1, 3.0) for _ in vars_]))
        except (ZeroDivisionError, OverflowError, ValueError):
            continue
        if abs(v) > 1e-6:
            return False
    return True


def conferir(prob: dict, texto_resposta: str) -> bool:
    caixa = ultima_caixa(texto_resposta)
    if caixa is None:
        return False
    try:
        F = interpretar(caixa)
    except Exception:  # noqa: BLE001 — qualquer coisa que não vira expressão é resposta inválida
        return False
    rng = random.Random(0)
    vars_ = [_LOCAIS[a] for a in prob["args"]]
    try:
        eq = sp.sympify(prob["eq"], locals={"F": F, **_LOCAIS})
        if not _zero(eq.doit(), vars_, rng):
            return False
        if prob["args"] == ["x"]:
            for x0, v in prob.get("conds", []):
                if not _zero(F.subs(x, sp.sympify(x0)) - sp.sympify(v), [x], rng):
                    return False
            for x0, v in prob.get("conds_d", []):
                if not _zero(sp.diff(F, x).subs(x, sp.sympify(x0)) - sp.sympify(v), [x], rng):
                    return False
            return True
        outro = vars_[1]
        for var, val in prob.get("contorno", []):
            s = _LOCAIS[var]
            resto = [v for v in vars_ if v != s]
            if not _zero(F.subs(s, sp.sympify(val, locals=_LOCAIS)), resto, rng):
                return False
        if "inicial" in prob:
            if not _zero(F.subs(outro, 0) - sp.sympify(prob["inicial"], locals=_LOCAIS), [x], rng):
                return False
        if "inicial_d" in prob:
            if not _zero(sp.diff(F, outro).subs(outro, 0) - sp.sympify(prob["inicial_d"], locals=_LOCAIS), [x], rng):
                return False
        if "topo" in prob:
            if not _zero(F.subs(y, sp.pi) - sp.sympify(prob["topo"], locals=_LOCAIS), [x], rng):
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def problemas(n: int, semente: int = 0) -> list[dict]:
    rng = random.Random(semente)
    vistos, out = set(), []
    while len(out) < n:
        p = gerar(rng)
        if p["enunciado"] in vistos:
            continue
        vistos.add(p["enunciado"])
        p["id"] = f"edp-{semente}-{len(out)}"
        p["prompt"] = p["enunciado"] + "\n" + INSTRUCAO
        out.append(p)
    return out
