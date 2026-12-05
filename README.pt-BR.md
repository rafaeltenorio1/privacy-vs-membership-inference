# Privacidade vs. Inferência de Pertencimento

[English](README.md) · **Português**

Um estudo empírico da **privacidade diferencial (DP-SGD) como defesa contra ataques de inferência de
pertencimento** (*membership inference attacks*, MIAs) e de quanto essa defesa custa em acurácia.

> **Pergunta.** Se um modelo é treinado com DP-SGD com orçamento de privacidade ε, quão bem um atacante
> realista ainda consegue dizer se um registro estava no conjunto de treino? E como o vazamento *medido*
> se compara com o limite *garantido* pela teoria?

Tudo roda na CPU de um notebook, sem GPU. Todas as tabelas e figuras são geradas por scripts a partir das
saídas brutas, e o experimento pode ser reproduzido com dois comandos.

## Principais resultados

1. **Sem DP, os dois modelos vazam de forma mensurável.** O ataque mais forte (LiRA) chega a AUC ≈ 0,70 e
   identifica de 1,7% a 2,2% dos membros do treino com 0,1% de falsos positivos, de 17 a 22 vezes o acaso.
   O limite inferior empírico de ε fica em ≈ 3,7.
2. **Com DP-SGD, o vazamento medido fica muito abaixo da garantia teórica.** Em todo ε, o melhor de seis
   ataques dá um ε empírico médio de no máximo 1,9. Em nenhum modelo-alvo ele passa de 30% do ε teórico. Com
   ε ≤ 1, todos os ataques ficam perto do chute aleatório (AUC ≤ 0,54).
3. **O custo em acurácia depende muito da tarefa.** No CIFAR-10 (features ScatterNet fixas + classificador
   linear), ε = 8 custa 1,5 ponto de acurácia (64,8% → 63,3%). No Purchase-100 (MLP treinada do zero,
   100 classes), o mesmo ε custa 19 pontos (79,7% → 60,3%).
4. **Dentro do limite da DP, os hiperparâmetros pesam tanto quanto o ε.** No Purchase-100, o modelo treinado
   com ε = 10 vaza *mais* que os de ε = 8 e ε = 50 (ε empírico de 1,25 contra 0,35 e 0,60). Comparado ao
   de ε = 8, o learning rate dele (8 contra 2, ambos escolhidos só pela acurácia) fez o modelo sobreajustar
   mais (lacuna treino−teste de 0,149 contra 0,053). O vazamento acompanha a lacuna de generalização, não
   só o ε.
5. **A AUC sozinha engana.** No modelo sem DP do CIFAR-10, o ataque por limiar de perda tem AUC 0,574, mas
   acha só 0,11% dos membros com 0,1% de falsos positivos, ou seja, o nível do acaso. Só o LiRA identifica
   membros com alta confiança. Com DP, a versão *offline* do LiRA tem a maior AUC.
6. **Com a mesma acurácia, uma regularização comum mede quase tão privada quanto a DP.** Early stopping,
   weight decay e dropout (sem DP), ajustados para chegar à acurácia dos modelos com DP, ficam sobre a curva
   da DP ou perto dela em todas as métricas. O que a DP acrescenta é a garantia formal, que limita
   *qualquer* ataque, e o controle suave de toda a faixa de acurácia. As defesas baratas só alcançam a
   faixa de acurácia alta, e o efeito delas muda de forma abrupta com a intensidade.

## Desenho do experimento

### Modelo de ameaça

Uma vítima treina um classificador com dados privados e o expõe por uma API (**ML como serviço**). O
atacante tem acesso caixa-preta e recebe o **vetor de probabilidades** completo de cada consulta. Ele
conhece a arquitetura e o procedimento de treino e consegue treinar **shadow models** com dados da mesma
distribuição. Seguindo Carlini et al. (2022), os shadow models são treinados em metades aleatórias do mesmo
conjunto de dados da vítima. Isso descreve um atacante forte e, portanto, um teste conservador para a
defesa. Descrição completa: [`docs/threat_model.md`](docs/threat_model.md).

### Dados e modelos

| | Purchase-100 | CIFAR-10 |
|---|---|---|
| Tipo | tabular, 600 atributos binários, 100 classes | imagens, 10 classes |
| Pool / teste | 40 000 / 10 000 registros | 50 000 / 10 000 imagens |
| Membros por modelo | 20 000 (metade aleatória do pool) | 25 000 (metade aleatória do pool) |
| Modelo | MLP 600→1024→512→256→128→100, Tanh | features ScatterNet fixas (Kymatio, J = 2) + camada linear |
| Sem DP | Adam, lr 1e-3, weight decay 1e-4, 30 épocas | Adam, lr 1e-4, weight decay 1e-3, 10 épocas |
| Com DP | SGD, lote 4 096, 100 épocas, C = 1 | SGD + momentum 0,9, lote 4 096, 30 épocas, C = 0,1 |

No CIFAR-10, a ScatterNet não tem parâmetros aprendidos e, portanto, nunca vê os dados privados. Todo o
custo de privacidade fica no classificador linear (Tramèr & Boneh, 2021), o que torna o treino com DP viável
numa CPU.

### Defesa: DP-SGD

DP-SGD com o [Opacus](https://opacus.ai), com amostragem de Poisson, *accountant* RDP e *ghost clipping*,
em **ε ∈ {∞, 50, 10, 8, 4, 2, 1, 0,5}** e **δ = 10⁻⁵**. O ε informado pelo *accountant* fica a menos de 2% do
alvo em todos os treinos.

Os hiperparâmetros foram calibrados **só pela acurácia** (acurácia nos não membros de um modelo), nunca
pelos resultados dos ataques. Lote, épocas e norma de corte C foram calibrados uma vez em ε = 4, e o
learning rate foi calibrado separadamente em cada ε, como faria quem publica um modelo com aquele ε. As
linhas de base sem DP foram calibradas do mesmo jeito, então o vazamento delas é o de um modelo bem
treinado, e não o de um modelo artificialmente sobreajustado.

### Ataques

| Ataque | Ideia | Referência |
|---|---|---|
| Limiar de perda | membros têm perda menor | Yeom et al., 2018 |
| Confiança / entropia modificada | limiares por classe na confiança e numa entropia que leva em conta o acerto | Song & Mittal, 2021 |
| Shadow models | classificador de ataque por classe, treinado nas saídas dos shadow models | Shokri et al., 2017 |
| LiRA (online e offline) | teste de razão de verossimilhança por exemplo, no logit escalado, com gaussianas ajustadas aos shadow models | Carlini et al., 2022 |

Os limiares são sempre calibrados num shadow model, nunca nos membros reais do alvo.

### Protocolo e métricas

- Para cada (dataset, ε), **K = 16 modelos** são treinados em metades aleatórias do pool, de modo que cada
  registro é membro de exatamente 8 modelos. Cada modelo faz, por vez, o papel de **alvo**, e os outros 15
  fazem o papel de **shadow models**. Os resultados são média ± desvio padrão entre os 16 alvos.
- Os conjuntos de avaliação são balanceados (50% de membros).
- **Métricas:** AUC do ataque, acurácia balanceada, **TPR com FPR de 1% e 0,1%** (a métrica recomendada por
  Carlini et al.), curvas ROC em escala log-log e o **ε empírico**. Todo treino (ε, δ)-DP satisfaz
  TPR ≤ e^ε·FPR + δ, então um ataque observado implica o limite inferior ε ≥ ln((TPR − δ)/FPR). O limite é
  calculado com intervalos de Clopper–Pearson de 95%, num limiar escolhido num shadow model (Jagielski et al.,
  2020; Nasr et al., 2021).

## Resultados

As figuras estão em inglês (são as mesmas do artigo).

### Privacidade × utilidade

| Purchase-100 | CIFAR-10 |
|---|---|
| ![](results/figures/privacy_utility_purchase100.png) | ![](results/figures/privacy_utility_cifar10.png) |

### Sucesso dos ataques × ε

![](results/figures/attacks_vs_eps_purchase100.png)
![](results/figures/attacks_vs_eps_cifar10.png)

### Curvas ROC do LiRA (log-log)

| Purchase-100 | CIFAR-10 |
|---|---|
| ![](results/figures/lira_roc_purchase100.png) | ![](results/figures/lira_roc_cifar10.png) |

### ε teórico × ε empírico

<img src="results/figures/eps_empirical_vs_theoretical.png" width="420">

### Tabelas-resumo (média ± desvio entre os 16 modelos-alvo)

Colunas: ε; acurácia de treino e de teste; lacuna treino−teste; AUC do LiRA online e offline; TPR com 0,1%
de FPR (melhor LiRA); ε empírico (e o ataque que o obteve).

**Purchase-100**

| ε | acurácia treino | acurácia teste | lacuna | AUC LiRA online | AUC LiRA offline | TPR LiRA @ 0,1% FPR | ε empírico (melhor ataque) |
|---|---|---|---|---|---|---|---|
| ∞ (sem DP) | 0,980 | 0,797 ± 0,016 | 0,183 | 0,709 ± 0,015 | 0,699 ± 0,015 | 1,73% | 3,71 (perda) |
| 50 | 0,763 | 0,680 ± 0,018 | 0,084 | 0,562 ± 0,004 | 0,598 ± 0,008 | 0,20% | 0,60 (LiRA offline) |
| 10 | 0,788 | 0,639 ± 0,004 | 0,149 | 0,624 ± 0,003 | 0,654 ± 0,003 | 0,34% | 1,25 (LiRA offline) |
| 8 | 0,656 | 0,603 ± 0,008 | 0,053 | 0,540 ± 0,005 | 0,580 ± 0,008 | 0,20% | 0,35 (LiRA offline) |
| 4 | 0,656 | 0,589 ± 0,005 | 0,067 | 0,547 ± 0,003 | 0,588 ± 0,003 | 0,22% | 0,51 (LiRA offline) |
| 2 | 0,550 | 0,509 ± 0,009 | 0,041 | 0,519 ± 0,003 | 0,553 ± 0,002 | 0,16% | 0,30 (LiRA offline) |
| 1 | 0,376 | 0,351 ± 0,012 | 0,025 | 0,507 ± 0,003 | 0,531 ± 0,002 | 0,14% | 0,12 (LiRA offline) |
| 0,5 | 0,163 | 0,158 ± 0,010 | 0,005 | 0,501 ± 0,003 | 0,518 ± 0,003 | 0,11% | 0,03 (LiRA offline) |

**CIFAR-10**

| ε | acurácia treino | acurácia teste | lacuna | AUC LiRA online | AUC LiRA offline | TPR LiRA @ 0,1% FPR | ε empírico (melhor ataque) |
|---|---|---|---|---|---|---|---|
| ∞ (sem DP) | 0,791 | 0,648 ± 0,003 | 0,143 | 0,703 ± 0,005 | 0,692 ± 0,005 | 2,22% | 3,78 (LiRA online) |
| 50 | 0,745 | 0,649 ± 0,002 | 0,096 | 0,673 ± 0,002 | 0,679 ± 0,003 | 0,90% | 1,91 (LiRA online) |
| 10 | 0,703 | 0,636 ± 0,003 | 0,067 | 0,605 ± 0,002 | 0,631 ± 0,003 | 0,44% | 1,04 (LiRA offline) |
| 8 | 0,698 | 0,633 ± 0,003 | 0,066 | 0,592 ± 0,002 | 0,621 ± 0,003 | 0,38% | 0,93 (LiRA offline) |
| 4 | 0,664 | 0,620 ± 0,003 | 0,045 | 0,555 ± 0,002 | 0,592 ± 0,003 | 0,25% | 0,74 (LiRA offline) |
| 2 | 0,627 | 0,597 ± 0,003 | 0,030 | 0,527 ± 0,003 | 0,563 ± 0,002 | 0,18% | 0,44 (LiRA offline) |
| 1 | 0,585 | 0,564 ± 0,003 | 0,021 | 0,511 ± 0,003 | 0,540 ± 0,002 | 0,14% | 0,21 (LiRA offline) |
| 0,5 | 0,531 | 0,512 ± 0,003 | 0,018 | 0,504 ± 0,003 | 0,522 ± 0,002 | 0,11% | 0,02 (LiRA offline) |

Resultados de cada ataque: [`results/tables/summary.csv`](results/tables/summary.csv) (agregado) e
[`results/tables/attacks_per_target.csv`](results/tables/attacks_per_target.csv) (uma linha por alvo).
Versões em LaTeX: `results/tables/summary_<dataset>.tex`. Figuras em PDF: `results/figures/*.pdf`.

### DP × defesas sem garantia formal

Uma regularização comum, sem DP, consegue a mesma proteção com a mesma acurácia? Aplicamos à linha de base
sem DP três defesas: early stopping (menos épocas), weight decay forte e dropout (só no Purchase-100). A
intensidade de cada uma foi escolhida *antes* de rodar qualquer ataque, olhando só a acurácia: as
configurações mais próximas da acurácia de teste da DP com ε = 8 e ε = 1 (nenhuma chegou ao alvo de ε = 1).
Cada defesa foi avaliada como os modelos com DP: 16 alvos e os mesmos seis ataques. Cada ponto mostra o
**melhor dos seis ataques**, que é o pior caso para quem defende.

| Purchase-100 | CIFAR-10 |
|---|---|
| ![](results/figures/defenses_frontier_purchase100.png) | ![](results/figures/defenses_frontier_cifar10.png) |

Cada defesa ao lado do modelo com DP de acurácia de teste mais próxima:

**Purchase-100**

| defesa (sem DP) | configuração | acur. teste | lacuna | melhor AUC | TPR @ 0,1% FPR | ε emp. | ε da DP com acur. próxima | acur. teste DP | lacuna DP | melhor AUC DP | TPR @ 0,1% FPR DP | ε emp. DP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Early stopping | épocas = 2 | 0,650 | 0,070 | 0,575 | 0,28% | 0,63 | 10 | 0,639 | 0,149 | 0,654 | 0,34% | 1,25 |
| Dropout | dropout = 0,7 | 0,616 | 0,069 | 0,587 | 0,33% | 0,94 | 8 | 0,603 | 0,053 | 0,580 | 0,20% | 0,35 |
| Weight decay | weight_decay = 0,01 | 0,595 | 0,061 | 0,576 | 0,30% | 0,81 | 4 | 0,589 | 0,067 | 0,588 | 0,22% | 0,51 |
| Early stopping | épocas = 1 | 0,551 | 0,043 | 0,546 | 0,20% | 0,23 | 4 | 0,589 | 0,067 | 0,588 | 0,22% | 0,51 |

**CIFAR-10**

| defesa (sem DP) | configuração | acur. teste | lacuna | melhor AUC | TPR @ 0,1% FPR | ε emp. | ε da DP com acur. próxima | acur. teste DP | lacuna DP | melhor AUC DP | TPR @ 0,1% FPR DP | ε emp. DP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Weight decay | weight_decay = 0,3 | 0,635 | 0,076 | 0,631 | 0,62% | 1,43 | 10 | 0,636 | 0,067 | 0,631 | 0,44% | 1,04 |
| Early stopping | épocas = 3 | 0,633 | 0,072 | 0,620 | 0,50% | 1,07 | 8 | 0,633 | 0,066 | 0,621 | 0,38% | 0,93 |
| Weight decay | weight_decay = 1 | 0,610 | 0,041 | 0,578 | 0,23% | 0,42 | 4 | 0,620 | 0,045 | 0,592 | 0,25% | 0,74 |
| Early stopping | épocas = 1 | 0,602 | 0,037 | 0,566 | 0,21% | 0,44 | 2 | 0,597 | 0,030 | 0,563 | 0,18% | 0,44 |

As defesas baratas ficam sobre a curva da DP ou perto dela. No Purchase-100, o early stopping vaza até
menos que o ponto da DP com ε = 10 (que sobreajusta, ver o resultado 4), enquanto o dropout e o weight
decay têm ε empírico um pouco maior que a DP de mesma acurácia. A diferença está no que pode ser
*garantido*: para as defesas baratas, o ε empírico é só um limite inferior, e um ataque mais forte poderia
achar mais.

## Como reproduzir

Requisitos: Linux ou WSL2, [uv](https://docs.astral.sh/uv/), ~8 GB livres em disco e ~8 GB de RAM. Não
precisa de GPU: o PyTorch é instalado a partir do índice somente CPU.

```bash
uv sync                                                    # instala o ambiente travado
uv run pytest                                              # testes (splits, métricas, ataques)
uv run scripts/run_all.py --config configs/quick.yaml      # teste rápido: ~10 min após preparar os dados
nice -n 19 uv run scripts/run_all.py --config configs/full.yaml   # experimento completo
```

- Os datasets são baixados automaticamente: o Purchase-100 da página dos autores de Shokri et al. (com
  checagem SHA-256) e o CIFAR-10 pelo torchvision. As features ScatterNet do CIFAR-10 são extraídas uma
  única vez (~13 min).
- A rodada completa treina 256 modelos (2 datasets × 8 ε × 16). Numa CPU de notebook de 6 núcleos, os
  tempos de treino somam cerca de 15 horas. Rodar dois processos em paralelo (dividindo com `--datasets` e
  `--eps`) reduz o tempo de relógio mais ou menos pela metade.
- O pipeline é **retomável**: cada modelo é salvo ao terminar, e rodar o comando de novo pula os que já
  existem. Se os hiperparâmetros do config mudarem, só os modelos afetados são retreinados.
  `bash scripts/stop_all.sh` encerra qualquer processo do experimento.
- Calibração de hiperparâmetros: `scripts/tune_dp.py` (grade num ε, ou `--nondp` para as linhas de base) e
  `scripts/tune_per_eps.sh` (learning rate em cada ε). As tabelas ficam em `results/tables/tuning_*.csv`.
- Defesas sem DP: `nice -n 19 uv run scripts/run_defenses.py --config configs/full.yaml` (mais 128
  modelos; as configurações ficam na seção `cheap_defenses` do config).
- As versões exatas das bibliotecas estão travadas no `uv.lock`; hardware e versões estão em
  [`docs/ambiente.md`](docs/ambiente.md).

## Estrutura do repositório

```
configs/      quick.yaml (teste rápido) e full.yaml (experimento), com todos os hiperparâmetros
src/
  data.py     downloads, pool de dados, divisão membros/não membros salva em disco
  models.py   MLP (Purchase-100) e classificador linear (CIFAR-10)
  train.py    treino com e sem DP-SGD (Opacus); salva logits e metadados de cada modelo
  attacks/    loss.py, entropy.py, shadow.py, lira.py, signals.py
  evaluate.py roda todos os ataques contra todos os modelos-alvo
  metrics.py  AUC, TPR @ FPR, ROC, ε empírico com intervalos de confiança
  plots.py    figuras e tabelas-resumo
scripts/      run_all.py, run_defenses.py, tune_dp.py, tune_per_eps.sh, stop_all.sh
results/      tables/ e figures/ (as saídas brutas são regeneradas e não ficam no git)
docs/         ambiente, modelo de ameaça e registro de decisões de projeto
tests/        testes unitários
```

Os comentários do código e a pasta `docs/` estão em português. Toda decisão de projeto não trivial,
inclusive os problemas encontrados no caminho e como foram diagnosticados, está registrada em
[`docs/decisoes.md`](docs/decisoes.md).

## Limitações

- **O ε empírico é uma estimativa, não uma prova.** Ele vem de um único treino de cada alvo (ver Steinke
  et al., 2023, para auditoria rigorosa com uma só execução) e serve como estimativa de limite inferior para
  comparar com o ε teórico.
- **K = 16 shadow models**, bem menos que os 256 de Carlini et al. Isso enfraquece sobretudo o LiRA online.
  Um pequeno viés causado pelo número desigual de shadow models IN e OUT foi encontrado e corrigido (ver
  `docs/decisoes.md`).
- **A calibração de hiperparâmetros não é descontada do orçamento de privacidade** (Papernot & Steinke,
  2022), como é prática comum. O learning rate foi escolhido com um único modelo por configuração, e em
  alguns ε o melhor valor ainda ficou na borda da grade.
- **O CIFAR-10 usa features fixas e um modelo linear**, não uma CNN treinada de ponta a ponta. O vazamento e
  o custo em acurácia são menores do que seriam numa rede profunda.
- O ataque com shadow models (Shokri et al.) usa regressão logística em vez de uma rede neural, e o cenário
  em que a API devolve só o rótulo (Choquette-Choo et al., 2021) não foi avaliado.
- **A comparação com as defesas baratas é limitada:** poucas intensidades por defesa, escolhidas com um só
  modelo, e só ataques de caixa-preta de caso médio. Não rodamos auditorias com registros "canário"
  criados de propósito, que é onde a garantia da DP mais faz diferença.

## Referências

As mesmas do [README em inglês](README.md#references); BibTeX em [`references.bib`](references.bib).
Datasets, bibliotecas e métodos adaptados estão creditados em [`CREDITS.md`](CREDITS.md).

## Licença

[MIT](LICENSE).
