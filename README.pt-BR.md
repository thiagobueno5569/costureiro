# 🧵 Costureiro

[English](README.md) · **Português**

> **Crie uma IA nova juntando as melhores partes de outras IAs.** Pegue o começo de uma IA boa em programação, junte com o fim de uma IA boa em matemática, e deixe um *super agente tradutor* aprender a **mudança de base** entre os "pensamentos" das duas.

Funciona entre IAs de **empresas, tamanhos e tokenizers diferentes**. As IAs originais ficam congeladas; só o tradutor, de poucos MB, é treinado. Tudo roda num PC doméstico.

<p align="center"><img src="docs/img/costura.png" width="820" alt="Resultado da costura"></p>

```
texto ─► [IA 1: camadas 0..c] ─► ⇄ tradutor ─► [IA 2: camadas c'..fim] ─► próxima palavra
          lê com o próprio        W·x + MLP(x)     escolhe as palavras com
          tokenizer               (aprende)        o próprio vocabulário
```

Também funciona com 3 IAs: a primeira lê, a do meio pensa e a última escreve.

---

## 👀 Explicação visual: como o pensamento de uma IA entra na outra

> 🖱️ **Versão interativa:** [thiagobueno5569.github.io/costureiro](https://thiagobueno5569.github.io/costureiro/#pt), com controle deslizante e botões. O arquivo é [`docs/index.html`](docs/index.html).

Cada IA pensa num **"plano" próprio**: o mesmo conceito ("capacitor", "derivada", "for i in range") vira um vetor, mas em **coordenadas diferentes** em cada IA. É como duas pessoas descrevendo o mesmo mapa, uma usando norte/leste e a outra usando a direção da rua. O lugar é o mesmo; só a base muda.

<p align="center"><img src="docs/img/mudanca_de_base.gif" width="860" alt="O plano da IA A girando até encaixar no plano da IA B"></p>

Na animação, o quadro é o plano da IA B. ○ é onde a IA B guarda cada conceito, ● é o mesmo conceito vindo da IA A, e o **fio** entre os dois é o erro.

1. **Sem tradutor:** os pontos de A caem em lugares aleatórios do plano de B e os fios cruzam tudo. Para B, as coordenadas de A não significam nada.
2. **Rotação (Procrustes):** o plano de A **gira e estica por igual** até encaixar. Os grupos de assunto se alinham de uma vez, mas sobram fios nas regiões curvas.
3. **Super agente:** parte da rotação e **dobra o plano só onde precisa**. Os fios quase somem.

O desenho é uma ilustração em 2 dimensões com pontos simulados. As IAs de verdade pensam em 1024 e 2048 dimensões, mas o mecanismo é o mesmo. Medido de verdade (Qwen3-0.6B → SmolLM2-1.7B): sem tradutor, perplexidade **12.168**; com a rotação, **164**; com o super agente, **42,5**. O SmolLM inteiro faz 9,3.

### E o modo cérebro?

<p align="center"><img src="docs/img/modo_cerebro.gif" width="860" alt="A IA base acionando os especialistas palavra por palavra"></p>

A IA base lê a frase palavra por palavra. Na camada verde, um **portão** decide se aquela palavra precisa do bloco de **código** ou do de **matemática** de outra IA. A pergunta vai traduzida para o especialista (linha cheia) e a resposta volta traduzida (linha tracejada). Quanto mais grossa a linha, mais o portão está aberto. "Derivada" e "x³" chamam a matemática; "função" e "Python" chamam o código. Os valores dos portões na animação são ilustrativos; o Costureiro mede os reais.

---

## 🔬 O que descobrimos

**Experimento:** o Qwen3-0.6B (Alibaba; 28 camadas, vetor de 1024) lê o texto. Um tradutor leva o pensamento dele para dentro do SmolLM2-1.7B (Hugging Face; 24 camadas, vetor de 2048), que termina a frase. A tabela mostra a perplexidade em 66 trechos que o tradutor nunca viu. O SmolLM inteiro faz **9,3**.

| ponto da costura | sem tradutor | mínimos quadrados | rotação (Procrustes) | **super agente treinado** |
|---|---|---|---|---|
| 25% (camada 7 → 6) | 174.597 | 2.001 | 9.856 | — |
| **40% (11 → 10)** | 12.168 | 392 | 164 | **42,5** |
| 50% (14 → 12) | 3.863 | 279 | 177 | — |
| 60% (17 → 14) | 3.886 | 221 | 200 | 47,6 |
| 75% (21 → 18) | 7.025 | 213 | 236 | — |

1. **A geometria interna de IAs diferentes é quase a mesma, só girada.** Do meio para o fim do modelo, uma **rotação pura** explica 63% do pensamento da outra IA ($R^2$). No meio, ela ainda ganha da matriz livre (164 contra 392), mesmo com muito menos liberdade.
2. **O começo não se traduz** ($R^2 \approx 0{,}01$). Ali cada IA ainda está presa ao jeito como o próprio tokenizer corta as palavras.
3. **O super agente treinado é 4× melhor que a rotação** (164 → 42,5). O modelo costurado escreve: *"A lei de Ohm diz que a corrente de um ponto é dada por: I(t) = V(t/Rt)…"*. A fórmula ainda está errada, mas o assunto atravessou de uma IA para a outra.
4. **As "dimensões gigantes" carregam informação.** 99% da variância do SmolLM está em 8 dimensões. Normalizá-las antes de traduzir **piora** a costura (164 → 305).
5. **Limite atual:** com só 265 trechos de texto, o tradutor começa a decorar a partir da 3ª época (treino 7–10 contra teste 42). O próximo passo é usar mais texto.

### 🧪 Primeira IA nova: programação + matemática

Começo do **Qwen2.5-Coder-0.5B** (camadas 0–9) → tradutor → fim do **Qwen2.5-Math-1.5B** (camadas 11–27). O super agente escolheu sozinho o corte em 40%. Foram usados 3 MB de código Python e 7.473 problemas do GSM8K, com 3 épocas e 15 minutos de treino. Os números são bits por caractere em textos de teste (menor = melhor):

| assunto | só o Coder | só o Math | costurada (rotação) | **IA nova (treinada)** |
|---|---|---|---|---|
| programação | **0,730** | 1,360 | 1,391 | 1,283 |
| matemática | 0,866 | 0,864 | 1,031 | **0,722** |

6. **Em matemática, a IA nova ficou 16% melhor que as duas originais** (0,722 contra 0,864). Uma ressalva honesta: o tradutor foi treinado em problemas do mesmo estilo do teste (GSM8K) e as originais não. Parte do ganho é adaptação ao formato, não necessariamente raciocínio melhor.
7. **Em programação, ela ficou entre as duas:** melhor que o Math sozinho, mas longe do Coder (1,283 contra 0,730). A IA que escreve a resposta é a de matemática, e ela não conhece tão bem o vocabulário de código.
8. **Entre IAs da mesma família (Qwen2.5), a rotação sozinha já explica 94%** ($R^2$), contra 63% entre famílias diferentes.
9. O texto gerado já mistura as duas coisas: começa com `def area_circulo(r): return 3.14 * r * r` e segue com exemplos numéricos de cálculo de área.

Dados brutos em [`resultados/`](resultados/). Scripts dos experimentos em [`experimentos/`](experimentos/).

---

## 🧾 Tarefas de verdade (HumanEval, MBPP, GSM8K), com controle

Um leitor no X lembrou que perplexidade menor não quer dizer código melhor, então medimos: o código gerado roda contra os testes oficiais (pass@1), e na matemática conferimos o número final. Decodificação gulosa, os mesmos prompts e paradas para todos. O `avaliar.py` refaz tudo.

**1. A costura em fila não passa habilidade.** Coder-0.5B (camadas 0–6) → Math-1.5B (8–27), 40 questões por tarefa: HumanEval **20%** contra 67,5% do Coder sozinho; GSM8K **42,5%**, igual ao Math sozinho. O ganho de perplexidade era estatística de superfície do texto.

**2. Modo orquestra** ([`orquestra.py`](orquestra.py)): a IA base roda inteira. Uma segunda IA lê o mesmo texto em paralelo até uma camada funda, uma ponte (Procrustes + MLP) traduz o pensamento dela, e um portão por palavra mistura os dois. O portão começa com ~98% para a base, então a orquestra nasce *igual* à base. O treino imita, em cada palavra, o modelo original que acerta melhor, com dados no formato das tarefas (treino do MBPP, treino do GSM8K, código real; nunca os conjuntos de teste).

**Conjuntos completos** (RTX 4090, 17 trabalhos em paralelo, 3 h 14 min; [`resultados/bateria/`](resultados/bateria/)):

| modelo | HumanEval (164) | MBPP (257) | GSM8K (300) |
|---|---|---|---|
| **orquestra: Coder + Math** | **61,0%** | **63,8%** | 36,3% |
| **controle: Coder + Coder** (mesmo treino, sem o Math) | 58,5% | 63,8% | 37,7% |
| orquestra com 3 épocas e o dobro de dados | 54,9% | 61,1% | 41,0% |
| Qwen2.5-Coder-1.5B-Instruct | 46,3% | 57,6% | 39,3% |
| Qwen2.5-Math-1.5B-Instruct | 33,5% | 29,2% | **48,0%** |
| *roteador (a IA inteira por pergunta)* | 46,3% | 57,6% | 48,0% |
| *oráculo (alguma original acerta)* | 56,1% | 63,8% | 61,3% |

Teste pareado (McNemar exato) contra o Coder sozinho no HumanEval: Coder + Math **+31/−7, p < 0,001**; controle **+29/−9, p = 0,002**.

- **O ganho em código é real, mas não é fusão.** O controle, em que a "segunda IA" é uma cópia do próprio Coder (o portão dá só 2% da vez para ela), ganha quase o mesmo. A ponte treinada funciona como um **ajuste fino barato**: o modelo fica congelado, cerca de 6 milhões de números são treinados, em 17 minutos, e o HumanEval sobe 12 pontos.
- **A matemática não passou.** Nenhuma orquestra chega aos 48% do Math sozinho no GSM8K; ali o roteador simples continua melhor.
- **Sempre teste contra um controle e um roteador.** Sem o controle, isso teria parecido "habilidades de duas IAs somadas".

## 🖥️ O programa

```
python preparar_textos.py   # textos de exemplo: programação (código Python) e matemática (GSM8K)
python app.py               # abre em http://127.0.0.1:7861   (no Windows: ABRIR_COSTUREIRO.bat)
```

| Passo | O que faz |
|---|---|
| **① Escolher e analisar** | Mede no que cada IA é boa, em bits por caractere por assunto. Mostra um **mapa das melhores partes**: desliga cada camada e mede quanto a IA piora sem ela, em cada assunto. No fim, recomenda qual IA deve escrever a resposta. |
| **② Partes** | Escolhe as camadas de cada IA, com um desenho da IA nova que se atualiza ao mexer. O botão *achar o melhor ponto de corte* testa vários pontos só com a rotação e marca o melhor num gráfico. |
| **③ Costurar** | Treina os tradutores no texto do foco, com andamento ao vivo, curva de aprendizado e comparação da IA nova contra as originais em cada assunto. |
| **🧠 Modo cérebro** | Uma IA base com especialistas sob demanda (veja abaixo). Mostra quanto a base aciona cada especialista em cada assunto. |
| **④ Conversar** | Gera texto com a IA nova, lado a lado com as originais. |
| **⑤ Levar para o LM Studio** | Transforma a IA costurada num **`.gguf`** comum, que abre no LM Studio, Ollama e llama.cpp, e já copia para a pasta de modelos do LM Studio. |

Também dá para usar pela linha de comando:

```
python cli.py --a Qwen/Qwen2.5-Coder-0.5B-Instruct --b Qwen/Qwen2.5-Math-1.5B-Instruct \
    --assunto programação=textos/programacao --assunto matemática=textos/matematica --auto --nome codigo-mais-mat
```

A IA nova é salva como uma **receita** (`receita.json`, que guarda quais IAs e quais camadas) mais os **tradutores** (`tradutores.pt`).

### 📦 Levar para o LM Studio (`.gguf`)

Um `.gguf` descreve uma pilha de camadas iguais com um tokenizador só, e a costurada tem um tradutor no meio. Por isso o `exportar.py` tem dois caminhos e escolhe sozinho:

- **Fusão exata** (minutos): quando as partes têm a mesma família, o mesmo tamanho, o mesmo tokenizador e a mesma RoPE (ex.: Qwen2.5-1.5B + Math-1.5B + Coder-1.5B). Se a parte B espera `y = s·x·Q`, com `Q` ortogonal, as camadas de B são reescritas para trabalhar direto na base de A, porque a norma RMS não liga para rotação nem escala: entradas `W·diag(g)·Qᵀ`, saídas `Q·W/s`, cabeça final `W·diag(g_final)·Qᵀ`. Sai um Qwen/Llama comum. É exato para a parte linear do tradutor (o `teste_exportar.py` confere). A rede pequena e o deslocamento de média não cabem nos pesos, então o programa mede de novo e mostra quanto custou.
- **Destilação** (qualquer par, mais demorada): a costurada vira professora. Para cada trecho guardamos as 64 palavras mais prováveis que ela prevê, e o último modelo (mesmo tokenizador) aprende a imitar com LoRA, que depois é somada aos pesos.

Os dois terminam no conversor oficial do llama.cpp (`convert_hf_to_gguf.py`, baixado no primeiro uso), em `q8_0` por padrão.

### 🧬 Fusão direta (sem treinar, qualquer tamanho)

Para modelos da mesma arquitetura e do mesmo tamanho (normalmente versões do mesmo modelo-base, como um Instruct e um Coder), não precisa treinar nada. O `fusao.py` acha a rotação de cada junção com um pouco de texto de calibração e grava um modelo comum:

```bash
python fusao.py --peca Qwen/Qwen2.5-3B-Instruct:0-19 --peca Qwen/Qwen2.5-Coder-3B-Instruct:20-35 \
    --texto meus_textos/ --saida fusoes/instruct-coder --gguf q8_0 --lmstudio
python fusao.py --peca A:0-15 --peca B:16-31 --saida x --so-checar      # só verifica se combinam
```

- **Qualquer tamanho:** os pesos são lidos e gravados tensor por tensor (a memória usada é a de uma camada), e cada modelo é carregado sozinho, numa placa, em várias placas (`device_map="auto"`) ou só na RAM (`--dispositivo cpu`).
- **Arquiteturas:** Llama, Mistral, Qwen2/2.5, Qwen3 e MoE (Mixtral, Qwen2-MoE, Qwen3-MoE; os roteadores e todos os especialistas também são girados).
- **Verifica antes:** mesma arquitetura, tamanho, RoPE e tokenizador. Se algo for diferente, diz exatamente o quê, e aí o caminho é costurar + destilar.
- **Saída:** pasta do Hugging Face, ficha do modelo com cada peça e **as licenças que a fusão herda**, bits por caractere da fusão contra cada original, e o `.gguf`.
- **Testado:** o `teste_fusao.py` escreve um modelo em bases giradas aleatórias e funde os pedaços de volta (2 e 3 peças, densos e MoE). O resultado bate com o modelo original.

No programa: aba ⑤, parte *fusão direta*.

---

## 🧠 Modo cérebro: especialistas sob demanda

Na costura simples, o texto passa sempre pelas duas IAs, uma depois da outra. No **modo cérebro**, uma IA **base** (a que conversa e interpreta) roda inteira. Numa camada dela, um **portão** decide, palavra por palavra, se precisa chamar um **especialista**: um bloco de camadas de outra IA, por exemplo as camadas de código do Coder ou as de matemática do Math. É um *Mixture-of-Experts* feito de IAs diferentes.

$$g_k = \sigma(\text{portão}_k(x)),\qquad x \leftarrow x + \sum_k g_k \cdot T^{\text{volta}}_k\Big(\text{bloco}_k\big(T^{\text{ida}}_k(x)\big)\Big)$$

- $T^{\text{ida}}$ começa como a rotação de Procrustes. $T^{\text{volta}}$ começa em zero, então no início a IA é exatamente a base.
- O treino minimiza o erro da base **mais uma multa** $\lambda\sum_k \bar g_k$, para o portão só acionar o especialista quando isso ajuda.
- O especialista fica na memória só com as camadas que usa. As outras são podadas.
- Na conversa, cada pedaço de texto aparece **colorido pelo especialista que a base acionou** para escrevê-lo.

---

## 💎 Mesclagem: camadas de cristalização

Escolha uma IA base e uma tarefa (por exemplo, matemática) e vá **empilhando cristais**: blocos de camadas de outras IAs que são melhores nessa tarefa. Cada cristal entra por mudança de base, é treinado, congela (cristaliza) e só então vem o próximo. Um painel mostra de onde veio cada peça da IA nova.

<p align="center"><img src="docs/img/mesclagem_painel.png" width="860" alt="Painel da Mesclagem: anel com as camadas da IA nova e fios ligando cada cristal à IA de onde ele veio"></p>

*Na imagem, o exemplo do painel usa dados simulados, só para mostrar o desenho.* O anel central são as camadas da IA nova: a faixa azul é a base e as faixas de fora são os cristais. Cada fio sai das camadas de uma doadora e entra no lugar onde elas foram encaixadas. No centro aparece quanto de cada IA trabalha na IA nova. Embaixo, cada pedaço do texto gerado é colorido pelo cristal que o escreveu.

**Tudo pelo painel** (`python -m mesclagem painel`, abre em http://127.0.0.1:7862):

- **Nova mescla:** você escolhe a IA base e as tarefas, cada uma com a sua pasta de texto.
- **Montar:** adiciona cristais à mão ou mede o mapa e aceita as sugestões com um clique. Também ajusta o treino: épocas, taxa de aprendizado, margem sobre o controle e piora tolerada.
- **Treino:** cristaliza os cristais líquidos e mostra a curva ao vivo de cada passo, com o cristal e o controle lado a lado e o teste no fim de cada época. Mostra também as medidas sem e com o cristal e o veredito. Dá para **parar** a qualquer momento (o cristal continua líquido) ou **treinar de novo** um cristal turvo com outros ajustes.

<p align="center"><img src="docs/img/mesclagem_treino.png" width="860" alt="Aba Treino do painel: curva ao vivo, medidas e veredito"></p>

Ou pela linha de comando:

```
python -m mesclagem nova mat --base Qwen/Qwen2.5-1.5B-Instruct \
    --tarefa matemática=textos/matematica --tarefa programação=textos/programacao
python -m mesclagem mapa mat --doadora Qwen/Qwen2.5-Math-1.5B-Instruct --doadora Qwen/Qwen2.5-Coder-1.5B-Instruct --adicionar
python -m mesclagem cristalizar mat          # treina cada cristal líquido e decide se ele entra
python -m mesclagem painel                   # http://127.0.0.1:7862
```

**Dois jeitos de encaixar um cristal**

| modo | o que faz | começa como |
|---|---|---|
| **adicionar** | na camada `na` da base: $h \leftarrow h + g(h)\cdot T_{volta}\big(\text{bloco}(T_{ida}(h))\big)$ | igual à base (volta zerada) |
| **sobrepor** | troca as camadas `na..na+c−1`: $\text{saída} = (1-g)\cdot\text{base} + g\cdot T_{volta}(\text{bloco}(T_{ida}(h)))$ | quase a base (portão em 5%) |

O bloco da doadora roda sobre as **mesmas posições** da base, então IAs com tokenizers e tamanhos diferentes funcionam. Só os tradutores e o portão de cada cristal são treinados.

**Os três estados de um cristal**

- **líquido:** acabou de entrar na pilha e ainda não foi treinado.
- **cristalizado:** foi treinado, congelou e ganhou do **controle**. O controle é o mesmo cristal, no mesmo lugar e treinado pelo mesmo tempo, mas com o bloco vindo da própria base. Além disso, o cristal não pode piorar as outras tarefas além da tolerância.
- **turvo:** foi treinado, mas o ganho vinha do tradutor treinado, não da outra IA. Ele fica guardado, fora da pilha.

O controle existe por causa da orquestra: lá, o Coder + Coder ganhou quase o mesmo que o Coder + Math. Sem o controle, um ajuste fino barato parece "habilidade de outra IA".

**Tradutor universal (espaço comum)**

```
python -m mesclagem espaco --modelo Qwen/Qwen2.5-1.5B-Instruct --modelo Qwen/Qwen2.5-Math-1.5B-Instruct \
    --modelo HuggingFaceTB/SmolLM2-1.7B-Instruct --texto textos/ --k 512
python -m mesclagem espaco --adicionar Qwen/Qwen2.5-Coder-1.5B-Instruct      # IA nova entra depois, sem refazer nada
```

Em vez de um tradutor por **par** de IAs, cada IA ganha uma entrada para um espaço comum. Todas leem os mesmos textos e são comparadas pelos **caracteres** (fim de cada palavra), então o tokenizer não atrapalha. O consenso sai de um Procrustes generalizado, uma profundidade por vez. Para ir de A para B sem nunca ter visto as duas juntas:

$$W_{A\to B} = E_A\,E_B^\top\,\frac{s_B}{s_A}$$

Os tradutores dos cristais começam daí e aprendem a parte curva no treino. No teste, uma IA que entrou **depois** no atlas foi traduzida a partir de outra com $R^2 = 0{,}92$ em texto novo. O que faltou para 1 é a parte que não cabe nas $k$ dimensões do espaço comum.

**Selar em `.gguf`:** `python -m mesclagem selar mat` funciona quando todos os cristais cristalizados são do modo **sobrepor**, com o portão quase todo aberto (≥ 90%), e as IAs são da mesma família e do mesmo tamanho. Aí a pilha vira peças da fusão direta. Cristais do modo **adicionar** só rodam pelo Costureiro, porque um `.gguf` comum não tem caminho paralelo.

**Cuidado:** a decisão de cristalizar usa bits por caractere, e no Costureiro perplexidade melhor nem sempre virou acerto melhor. Antes de confiar num cristal, confira na prova de verdade com o `avaliar.py`. O `teste_mesclagem.py` confere a conta, os ganchos e o treino pelo painel com IAs minúsculas (55 conferências), mas nenhuma mescla com IAs de verdade foi medida ainda.

---

## 📐 A matemática

**1. Grade de tokens.** A sequência segue o tokenizer da **última** IA, que é a que escolhe a próxima palavra. Para cada token $j$ dessa grade, a primeira IA contribui com o último token $i$ que termina antes dele:

$$a(j) = \max\{\, i : \text{fim}_A(i) \le \text{fim}_B(j) \,\}$$

Assim nada do futuro vaza.

**2. Mudança de base por geometria (Procrustes).** Com os pares de vetores $X$ (saída da parte anterior) e $Y$ (o que a parte seguinte produziria lendo o mesmo texto sozinha), já centralizados:

$$X_c^\top Y_c = U\Sigma V^\top \quad\Rightarrow\quad W = UV^\top,\qquad s = \frac{\operatorname{tr}\Sigma}{\|X_c\|_F^2}$$

$W^\top W = I$: é uma rotação que preserva ângulos e distâncias.

**3. Super agente.** O tradutor começa na rotação e aprende por gradiente:

$$g_\theta(x) = s\,W(x-\bar x) + \text{MLP}(x-\bar x) + \bar y,\qquad \min_\theta\; -\tfrac1N\sum_j \log p_B\big(t_{j+1}\,\big|\, f^B_{\ge c'}(g_\theta(h_A^{(c)}))\big)$$

O gradiente atravessa as camadas congeladas da IA B e só muda $g_\theta$. O treino guarda a melhor época no texto de teste.

**4. Melhores partes.** A importância da camada $\ell$ para o assunto $a$ é quanto o erro sobe quando ela é desligada (a saída vira a própria entrada):

$$\text{imp}(\ell, a) = \text{BPC}_a(\text{sem } \ell) - \text{BPC}_a(\text{modelo inteiro})$$

**5. Medida justa.** Como os tokenizers são diferentes, tudo é comparado em **bits por caractere**.

---

## ⚖️ Limites (com honestidade)

- Todas as IAs ficam na placa ao mesmo tempo. Com 6 GB, cabem uns 2 a 3 bilhões de parâmetros somando todas.
- A geração não usa cache de atenção: é lenta em textos longos. Serve para experimentar, não para uso diário.
- Cada tradutor vale **só** para aquele par de IAs e aqueles pontos de corte.
- Ao virar `.gguf`, perde a parte não linear do tradutor (fusão) ou um pouco de qualidade (destilação). IAs do modo cérebro ainda não podem ser exportadas.
- Com pouco texto, o tradutor decora em vez de aprender. Use pelo menos uns 2 MB de texto por assunto.

## 🗺️ Próximos passos

- [ ] Treinar com 10 a 50× mais texto e medir quanto a costura chega perto da IA inteira
- [x] Resultado da costura **Coder + Math** (programação + matemática)
- [x] Exportar para `.gguf` (LM Studio, Ollama, llama.cpp): fusão exata ou destilação
- [ ] Modo cérebro com as IAs de verdade: base Qwen2.5-0.5B + especialistas Coder e Math
- [ ] Medir em problemas de outro estilo (não GSM8K), para separar adaptação de raciocínio
- [x] **Espaço comum:** uma entrada por IA para que qualquer par converse sem treinar um tradutor por par (Mesclagem; parte linear)
- [ ] Medir a Mesclagem com IAs de verdade (Qwen2.5-1.5B + cristais do Math e do Coder) no HumanEval e no GSM8K
- [ ] Transplantar especialistas de um MoE para outro através do tradutor (ligação com o [fatiador](https://github.com/thiagobueno5569/fatiador))

## 📚 Trabalhos relacionados

- Bansal, Nakkiran & Barak (2021), *Revisiting Model Stitching to Compare Neural Representations*
- Moschella et al. (2023), *Relative Representations Enable Zero-Shot Latent Space Communication*
- Huh et al. (2024), *The Platonic Representation Hypothesis*
- Ainsworth, Hayase & Srinivasa (2023), *Git Re-Basin: Merging Models modulo Permutation Symmetries*
- Sun et al. (2024), *Massive Activations in Large Language Models*
- Schönemann (1966), *A generalized solution of the orthogonal Procrustes problem*

## 👤 Autor

**Thiago Bueno da Silva**, estudante de Engenharia Elétrica na UFSJ. Projeto irmão: [fatiador](https://github.com/thiagobueno5569/fatiador), que roda IAs gigantes numa placa comum carregando só os especialistas do assunto.
