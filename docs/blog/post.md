# Ensinando uma rede neural a imitar um solver de poker (e o que deu errado no caminho)

Este texto conta como o `poker-value-net` saiu de "o erro de treino está ótimo" para "a rede toma a mesma decisão que o
solver em 92,5% dos casos", incluindo os becos sem saída. Os números são todos medidos e estão em
[`checkpoints/`](../../checkpoints). A rede **não é um solver** e não deve ser chamada de solução de equilíbrio: é uma
aproximação aprendida, só para o river, heads-up.

## O problema

Um solver de poker resolve a árvore do jogo inteira, o que é caro. Uma ideia usada em sistemas como o DeepStack é
**limitar a profundidade**: resolver só até o fim da rua atual e, ali, trocar a subárvore que sobra por uma rede neural
que responde "quanto vale cada mão aqui?". Essa rede é a *value network*.

O que o projeto faz:

1. Um solver (o `gtoadvisor-engine`, em Rust) resolve milhares de spots de river e grava o valor de cada uma das 1326
   combinações de mão para os dois jogadores.
2. Uma rede aprende o mapa *(board, pot, stack, tamanhos de aposta, range do OOP, range do IP) → valor de cada combo*.
3. Exportamos para ONNX, para qualquer projeto usar sem depender do restante.

O valor é medido em fração do pot. A métrica de treino é o erro médio absoluto ponderado pelo range, em % do pot. Um
palpite constante dá 36%.

## Etapa 1: treinar e comemorar cedo demais

A primeira versão aprendeu com ranges sorteados ao acaso e chegou a **6,8% de erro** no teste. Parecia bom.

Não era. Criei um teste que mede o que importa: **a decisão**. Em 200 spots de turn, o jogador IP encara uma aposta.
O solver diz quanto vale pagar; a rede substitui a subárvore do river e vemos se a decisão de pagar ou desistir muda.

| modelo | mesma decisão | pot perdido | erro no valor de pagar |
|---|---|---|---|
| ranges sorteados | 83% | 2,2% | 27,8% |

O erro baixo de treino escondia o problema: ranges de equilíbrio são estreitos e polarizados, bem diferentes dos
sorteados. A rede nunca tinha visto aquilo. **Lição: meça no uso real, não só na métrica de treino.**

Corrigi gerando spots com **ranges que saem de equilíbrios de turn resolvidos** (32 mil spots) e juntando aos 100 mil
aleatórios. Resultado, no treino numa GPU T4 do Colab (v0.2): 87% / 0,83% / 14,3%. Melhor, longe da meta.

![v0.2 no Colab](img/01_colab_train_baseline_epoch17.jpg)

## Etapa 2: dar à rede o que ela não conseguia aprender

A rede era um MLP residual que recebia 2714 números de uma vez: o board, alguns escalares e os dois ranges. Para saber
"a minha mão é forte aqui?" ela precisava descobrir sozinha a ordem das mãos de poker a partir de exemplos, algo que um
avaliador de mãos faz exatamente.

Na fase 1 calculei, **dentro do modelo**, cinco números por combo: percentil de força da mão, *equity* contra o range do
OOP, equity contra o do IP (com remoção de cartas) e quanto a mão bloqueia cada range. Testei o avaliador contra uma
implementação independente em milhares de mãos e a equity contra força bruta.

Erro no teste: de 5,4% para 3,2%. Nos 200 spots: **91% / 0,24% / 7,1%**. Duas das três metas atingidas.

![v0.3 no Colab](img/06_colab_handfeatures_results.jpg)

## Etapa 3: a medição que me fez desconfiar de mim mesmo

Com 200 spots, o erro padrão da taxa de acerto é de cerca de ±2 pontos. A meta era 92% e eu tinha 91%: não dá para
dizer nada. Então gerei **600 spots novos** (semente diferente, nunca usados no treino) e medi todos os modelos neles.

| modelo | mesma decisão | pot perdido | erro no valor de pagar |
|---|---|---|---|
| v0.2 | 85,9% | 0,79% | 15,1% |
| v0.3 | 89,9% (±1,2) | 0,24% | 7,5% |
| meta | >92% | <0,3% | <8% |

Os 91% dos 200 spots e os 90% dos 600 estão dentro do ruído um do outro; o número mais confiável para o v0.3 é o dos 600, **90%**. Aposta de 1 pot era o ponto
fraco: 86% de acerto e 11,8% de erro no valor de pagar.

## Etapa 4: a hipótese que não funcionou

Hipótese razoável: a rede erra nas apostas grandes porque viu poucas. Gerei **10 mil spots novos** só com apostas de
0,66 e 1 pot no turn e treinei de novo, 40 épocas, mesma arquitetura.

| modelo | mesma decisão | pot perdido | erro no valor de pagar |
|---|---|---|---|
| v0.3 | 89,9% | 0,24% | 7,5% |
| mesma rede + dados de aposta grande | 89,9% | 0,24% | 7,3% |

**Praticamente nada mudou.** Apostas de 1 pot: 86% → 86%. O problema não era a falta de exemplos, era a forma da rede.

Também tentei uma perda auxiliar de soma zero (o valor dos dois jogadores, ponderado pelos ranges, soma o pot). Com
peso 1,0 o treino ficou muito mais lento (32% de erro na primeira época contra 15%); com 0,1, 20%. Não usei.

## Etapa 5: mudar a arquitetura

Um MLP trata as 1326 mãos como 1326 posições independentes e precisa reaprender a mesma coisa para cada uma. Mas "como
uma mão com esta força e esta equity se comporta" é a mesma regra para todas. Troquei por uma rede que roda **os mesmos
pesos em cada combo** (um token por mão: features, peso nos dois ranges e as duas cartas) e, a cada bloco, **junta a
informação por pooling** sob o range do OOP, do IP e das mãos válidas, devolvendo esse contexto a cada token.

Resultado de efeito imediato: com **0,96 milhão de parâmetros, um décimo do v0.3**, o erro de validação na época 4 já
era menor que o final do MLP.

![rede por combo, época 4](img/11_colab_combo_epoch4.jpg)

Treino completo (40 épocas, cerca de 2 horas numa T4):

| modelo | teste | difícil | parâmetros |
|---|---|---|---|
| v0.2 | 5,36% | 7,29% | 6,96 M |
| v0.3 | 3,16% | 4,72% | 10,35 M |
| **v0.4 (por combo)** | **1,06%** | **1,24%** | **0,96 M** |

E nos mesmos 600 spots de decisão:

| modelo | mesma decisão | pot perdido | erro no valor de pagar |
|---|---|---|---|
| v0.2 | 85,9% | 0,79% | 15,1% |
| v0.3 | 89,9% | 0,24% | 7,5% |
| mesma rede + aposta grande | 89,9% | 0,24% | 7,3% |
| **v0.4 (por combo)** | **92,5%** (±1,1) | **0,10%** | **4,4%** |
| meta | >92% | <0,3% | <8% |

Por tamanho de aposta (0,33 / 0,5 / 0,66 / 1 pot), o v0.4 acerta 94 / 93 / 91 / 91%. A aposta de 1 pot, que travava em
86%, foi para 91%, e o erro no valor de pagar nela caiu de 11,8% para 7,2%.

## O que isso não prova

- **92,5% ±1,1 está acima da meta de 92%, mas por menos de um erro padrão.** As outras duas metas passam com folga.
  Mais spots dariam um intervalo menor.
- O teste cobre só *IP paga ou desiste contra uma aposta, sem aumentos*, em spots de turn. **Exploitability da árvore
  completa não foi medida**: isso exigiria um solver de turn com a rede embutida.
- Só river, heads-up, sem rake, até 4 tamanhos de aposta. Os ranges vêm de geradores sintéticos.
- **Não é um solver.** É uma aproximação aprendida que, nesses testes, toma quase sempre a mesma decisão.

## Os bastidores (porque ninguém conta isso)

- **Máquina fraca.** O PC de desenvolvimento tem 6 GB de RAM, quase sempre com menos de 1 GB livre. O avaliador de mãos
  teve de ser processado em blocos; o motor chegou a morrer com "memory allocation failed"; a medição de decisões ganhou
  tentativa automática. Os testes às vezes falham só por memória e passam ao rodar de novo.
- **Treino no Colab gratuito.** Os dados (142 mil spots em 284 arquivos de dados, compactados em 97 zips) foram para o Drive e descompactados na máquina do
  Colab. O sistema de arquivos do Drive lista os arquivos aos poucos: uma célula rodou com dados incompletos até eu
  esperar todos aparecerem. Quando o limite diário de GPU acabou, o treino continuou numa nova sessão com GPU.
  ![limite de GPU](img/08_colab_gpu_limit.jpg)
  ![dados carregados](img/10_colab_data_loaded.jpg)
- **Reproduzir.** O comando que treinou o v0.4:
  `python -m model.run train --kind combo --data "data/river_eq/shard_?????.npz" "data/river_proto/shard_?????.npz" "data/river_big/shard_?????.npz" --epochs 40 --bs 128`.
  Os pesos ficam fora do git (hash em `checkpoints/v0.4/model.onnx.sha256`).

## Próximos passos

1. Um solver de turn para medir exploitability de verdade, não só decisões.
2. Flop e turn, não só river.
3. Mais spots de teste para estreitar o intervalo dos 92,5%.
