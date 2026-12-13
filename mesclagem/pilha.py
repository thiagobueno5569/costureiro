"""Receita de uma mescla: a IA base, a pilha de cristais e os textos de cada tarefa.

Fica em mesclas/<nome>/pilha.json; os tradutores treinados de cada cristal ficam em mesclas/<nome>/cristais/<id>.pt.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MESCLAS = RAIZ / "mesclas"

MODOS = ("adicionar", "sobrepor")
ESTADOS = ("liquido", "cristalizado", "turvo")


@dataclass
class Cristal:
    """Um bloco de camadas de outra IA, encaixado na base.

    adicionar: na entrada da camada `na` da base, soma  g·T_volta(bloco(T_ida(h)))  ao pensamento.
               T_volta começa em zero, então o cristal nasce desligado (a IA continua igual à base).
    sobrepor:  substitui as camadas na..na+cobre-1 da base pelo bloco:  saída = (1-g)·base + g·T_volta(bloco(T_ida(h))).
               O portão começa quase fechado (g≈0,05) e abre se o bloco for melhor que as camadas da base.
    """
    id: str
    origem: str                 # IA doadora (Hugging Face ou pasta)
    de: int                     # 1ª camada da doadora
    ate: int                    # última camada da doadora (inclusiva)
    na: int                     # camada da base onde o cristal entra
    modo: str = "adicionar"
    cobre: int = 0              # sobrepor: quantas camadas da base ele substitui (0 = o mesmo nº de camadas do bloco)
    tarefa: str = ""            # tarefa em que ele é treinado e julgado
    nome: str = ""              # ex.: "matemática do Math"
    estado: str = "liquido"
    medidas: dict = field(default_factory=dict)
    criado: str = ""

    def __post_init__(self):
        if self.modo not in MODOS:
            raise ValueError(f"modo '{self.modo}' não existe (use {' ou '.join(MODOS)})")
        if self.estado not in ESTADOS:
            raise ValueError(f"estado '{self.estado}' não existe")
        if self.de < 0 or self.ate < self.de:
            raise ValueError(f"camadas da doadora inválidas: {self.de}..{self.ate}")
        if self.modo == "sobrepor" and self.cobre <= 0:
            self.cobre = self.ate - self.de + 1
        if not self.nome:
            curto = self.origem.rstrip("/").split("/")[-1]
            self.nome = f"{self.tarefa or 'cristal'} · {curto} {self.de}–{self.ate}"

    @property
    def n_camadas(self) -> int:
        return self.ate - self.de + 1

    @property
    def fim_na_base(self) -> int:
        """Última camada da base afetada (sobrepor: a última substituída; adicionar: a própria `na`)."""
        return self.na + self.cobre - 1 if self.modo == "sobrepor" else self.na


@dataclass
class Pilha:
    nome: str
    base: str
    cristais: list[Cristal] = field(default_factory=list)
    tarefas: dict[str, list[str]] = field(default_factory=dict)     # tarefa -> arquivos/pastas de texto
    max_tok: int = 192
    epocas: int = 3
    lr: float = 5e-4
    oculto: int = 512             # tamanho da rede pequena de cada tradutor
    esparsidade: float = 0.02     # multa por acionar o cristal à toa
    max_trechos: int = 400
    margem: float = 0.005         # bits/caractere que o cristal precisa ganhar a mais que o controle
    tolerancia: float = 0.02      # quanto pode piorar nas outras tarefas
    criado: str = ""

    # ------------------------------------------------------------------ arquivos
    @property
    def pasta(self) -> Path:
        return MESCLAS / self.nome

    def salvar(self, pasta: Path | None = None) -> Path:
        pasta = Path(pasta or getattr(self, "_pasta", None) or self.pasta)
        self._pasta = pasta
        (pasta / "cristais").mkdir(parents=True, exist_ok=True)
        if not self.criado:
            self.criado = time.strftime("%Y-%m-%d %H:%M")
        d = asdict(self)
        d["tipo"] = "mesclagem"
        (pasta / "pilha.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        return pasta

    @staticmethod
    def abrir(nome_ou_pasta: str | Path) -> "Pilha":
        p = Path(nome_ou_pasta)
        if not (p / "pilha.json").exists():
            p = MESCLAS / str(nome_ou_pasta)
        d = json.loads((p / "pilha.json").read_text(encoding="utf-8"))
        d.pop("tipo", None)
        d["cristais"] = [Cristal(**c) for c in d.get("cristais", [])]
        pl = Pilha(**d)
        pl._pasta = p
        return pl

    def arquivo_cristal(self, cid: str, pasta: Path | None = None) -> Path:
        return Path(pasta or getattr(self, "_pasta", None) or self.pasta) / "cristais" / f"{cid}.pt"

    # ------------------------------------------------------------------ cristais
    def novo_id(self) -> str:
        usados = {c.id for c in self.cristais}
        i = 1
        while f"c{i}" in usados:
            i += 1
        return f"c{i}"

    def adicionar(self, origem: str, de: int, ate: int, na: int, modo: str = "adicionar", tarefa: str = "",
                  cobre: int = 0, nome: str = "") -> Cristal:
        if tarefa and self.tarefas and tarefa not in self.tarefas:
            raise ValueError(f"tarefa '{tarefa}' não existe nesta mescla ({', '.join(self.tarefas)})")
        c = Cristal(id=self.novo_id(), origem=origem, de=de, ate=ate, na=na, modo=modo, tarefa=tarefa,
                    cobre=cobre, nome=nome, criado=time.strftime("%Y-%m-%d %H:%M"))
        self.cristais.append(c)
        return c

    def cristal(self, cid: str) -> Cristal:
        for c in self.cristais:
            if c.id == cid:
                return c
        raise KeyError(f"cristal '{cid}' não existe ({', '.join(c.id for c in self.cristais) or 'pilha vazia'})")

    def cristalizados(self) -> list[Cristal]:
        return [c for c in self.cristais if c.estado == "cristalizado"]

    def conferir(self, n_base: int, n_por_origem: dict[str, int]) -> list[str]:
        """Problemas da pilha (camadas fora do lugar, sobreposições que se cruzam)."""
        prob = []
        for c in self.cristais:
            n = n_por_origem.get(c.origem)
            if n is not None and c.ate >= n:
                prob.append(f"{c.id}: a doadora tem {n} camadas (0..{n - 1}), pediu até {c.ate}")
            if not 0 <= c.na < n_base:
                prob.append(f"{c.id}: a base tem {n_base} camadas, não dá para entrar na {c.na}")
            if c.modo == "sobrepor" and c.fim_na_base >= n_base:
                prob.append(f"{c.id}: sobrepõe {c.na}..{c.fim_na_base}, mas a base vai só até {n_base - 1}")
        sob = sorted((c for c in self.cristais if c.modo == "sobrepor" and c.estado != "turvo"), key=lambda c: c.na)
        for a, b in zip(sob, sob[1:]):
            if b.na <= a.fim_na_base:
                prob.append(f"{a.id} e {b.id} sobrepõem as mesmas camadas da base ({b.na}..{a.fim_na_base})")
        return prob
