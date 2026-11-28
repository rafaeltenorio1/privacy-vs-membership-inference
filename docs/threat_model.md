# Modelo de ameaça

Este documento descreve **quem ataca, o que ele sabe e o que ele quer**. Ele define o que os resultados
significam: um ataque "forte" ou uma defesa "segura" só fazem sentido diante de um atacante bem definido.

## O cenário: ML como serviço

Uma organização (a **vítima**) tem dados privados, por exemplo o histórico de compras de clientes
(Purchase-100) ou fotos (CIFAR-10). Ela treina um classificador com esses dados e o oferece por uma
**API**: qualquer pessoa envia uma entrada e recebe a resposta do modelo.

## O que o atacante quer

Dado um registro (x, y), decidir se ele **estava no conjunto de treino** da vítima. Isso é um ataque de
**inferência de pertencimento** (*membership inference*). Por que isso importa: saber que o registro de
uma pessoa foi usado para treinar, por exemplo, um modelo de uma clínica de uma doença específica já
revela algo sensível sobre essa pessoa.

## O que o atacante consegue fazer (acesso)

- **Caixa-preta:** ele só envia entradas e lê as respostas. Não vê os pesos, os gradientes nem os dados
  de treino.
- **Resposta completa:** a API devolve o **vetor de probabilidades** (a confiança em cada classe).
  Esse é o caso comum em APIs reais e o mais favorável ao atacante.
- *(Variação, se houver tempo)* **Só rótulo:** a API devolve apenas a classe prevista.

## O que o atacante sabe (conhecimento)

- **A arquitetura e o procedimento de treino** do modelo (tipo de rede, otimizador, épocas, e se há DP,
  com quais parâmetros). Essa premissa é a padrão na literatura e é conservadora: segurança que depende
  de esconder o procedimento de treino não é confiável.
- **Dados da mesma distribuição** que os da vítima, com os quais ele treina **modelos sombra**
  (*shadow models*), cópias do modelo da vítima cujo conjunto de treino ele conhece.
- **Os registros candidatos:** como ele quer testar (x, y), ele tem esse registro em mãos.

### Duas versões do atacante

| | Atacante "padrão" | Atacante "forte" |
|---|---|---|
| Dados dos shadow models | Só registros que ele sabe que **não** estão no treino da vítima | Qualquer registro, inclusive o candidato |
| Ataques que se encaixam | Perda, confiança, entropia, Shokri, **LiRA offline** | **LiRA online** |
| Por que considerar | É o cenário mais realista | Dá o **pior caso** para a defesa |

No experimento, os shadow models de todos os ataques são treinados em metades aleatórias do mesmo pool
de dados da vítima (protocolo de Carlini et al., 2022; ver `docs/decisoes.md`). Isso coloca todos os
ataques do lado "forte" em relação aos dados disponíveis, o que é **conservador para a avaliação da
defesa**: se a privacidade diferencial resiste a esse atacante, resiste a um mais fraco.

## O que o defensor faz

A vítima pode treinar com **DP-SGD** (Abadi et al., 2016): a cada passo do treino, o gradiente de cada
exemplo é limitado (*clipping*) e recebe ruído. O resultado tem uma garantia matemática, a
privacidade diferencial (ε, δ): a saída do treino muda pouco (no máximo um fator e^ε, salvo uma
probabilidade δ) com ou sem qualquer registro individual. Isso limita **qualquer** ataque de
pertencimento, por mais esperto que seja: TPR ≤ e^ε · FPR + δ.

## Como medimos o sucesso do ataque

- **AUC** da curva ROC (0,5 = chute).
- **TPR com FPR baixo** (1% e 0,1%): quantos membros o atacante identifica com segurança. É a métrica que
  mais importa na prática: um ataque que acusa muitos inocentes é pouco útil.
- **ε empírico:** o menor ε compatível com o desempenho observado do ataque. Comparado com o ε teórico,
  ele mostra o quanto a garantia formal é "folgada" diante de ataques reais.
