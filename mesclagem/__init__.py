"""Mesclagem: monte uma IA nova empilhando "cristais" (blocos de camadas de outras IAs) sobre uma IA base.

    base ──► camada na ──► [cristal: T_ida → camadas de..ate da IA doadora → T_volta] ──► resto da base
                              (mudança de base)                         (volta para a base)

Cada cristal passa por três estados:
    líquido       recém-adicionado, ainda não treinado
    cristalizado  treinado, congelado e aprovado: ganhou do controle na tarefa sem estragar as outras
    turvo         treinado, mas NÃO ganhou do controle: fica guardado, fora da pilha

Módulos:
    pilha        receita da mescla (pilha.json): a base, os cristais e as tarefas
    ia           a IA mesclada rodando (ganchos nas camadas da base)
    espaco       tradutor universal: um espaço comum onde cada IA tem a sua entrada e saída
    mapa         onde cada IA é boa em cada tarefa e sugestão de cristais
    cristalizar  treina um cristal, mede contra a pilha atual e contra um controle, decide o estado
    proveniencia de onde veio cada peça (dados do painel)
    selar        transforma a mescla num modelo comum / .gguf, quando ela cabe num
    painel       painel no navegador (python -m mesclagem painel)
"""
