# Registro de decisões de projeto

Cada entrada: **o que** foi decidido, **por quê** e **alternativas** consideradas.

## 2026-11-26 — PyTorch somente CPU

- **O quê:** instalar `torch`/`torchvision` do índice CPU do PyTorch.
- **Por quê:** a máquina não tem GPU; o wheel padrão traz as bibliotecas CUDA (vários GB) sem uso.
- **Alternativas:** wheel padrão do PyPI (funciona, mas é muito maior).

## 2026-11-26 — Layout do pacote `src`

- **O quê:** o diretório `src/` é o próprio pacote Python (`from src.data import ...`), instalado em modo
  editável pelo uv.
- **Por quê:** permite rodar `uv run scripts/run_all.py` da raiz sem mexer em `sys.path`.

## 2026-11-26 — *Ghost clipping* no DP-SGD do Purchase-100

- **O quê:** usar `grad_sample_mode="ghost"` do Opacus (Li et al., 2022; Bu et al., 2022) na MLP.
- **Por quê:** o modo padrão (`hooks`) materializa o gradiente de cada amostra para cada camada; nas
  camadas lineares grandes (600×1024) isso custa muita memória e tempo. O *ghost clipping* calcula a
  **norma** do gradiente por amostra sem materializá-lo e produz o mesmo resultado matemático
  (mesmo clipping, mesmo ruído, mesma garantia de privacidade). Medido: ~140 → ~3 400 amostras/s.
- **Alternativas:** `hooks` (padrão, ~25× mais lento) e `functorch` (ainda mais lento aqui).
- **Observação:** na CNN do CIFAR-10 o *ghost* não ajudou (~115 amostras/s vs. ~155 do `hooks`).

## 2026-11-26 — CIFAR-10 com features ScatterNet fixas (decidido pelo autor)

- **O quê:** no CIFAR-10, em vez de treinar uma CNN do zero com DP-SGD, extrair **uma vez** as features
  de uma ScatterNet (transformada de espalhamento wavelet, **sem parâmetros aprendidos**) e treinar com
  DP-SGD apenas um classificador pequeno sobre elas (Tramèr & Boneh, 2021, *Differentially Private
  Learning Needs Better Features (or Much More Data)*).
- **Por quê:** sem GPU, a CNN com DP leva ~80 min por modelo; o plano completo (8 ε × K=16 × 3 seeds)
  exigiria ~500 h. Com features fixas o treino com DP fica barato e o desenho experimental (8 valores de ε,
  K=16, 3 seeds) é mantido. Como a ScatterNet não aprende nada, ela não "vê" os dados privados: toda a
  privacidade fica no classificador treinado com DP-SGD, e o modelo de ameaça não muda.
- **Consequências a observar:** o classificador sem DP sobre features fixas tende a sobreajustar menos
  que uma CNN treinada do zero, então o vazamento da linha de base pode ser menor. A linha de base precisa
  mostrar vazamento mensurável (ver "Integridade dos resultados").
- **Alternativas consideradas:** GPU gratuita na nuvem (Kaggle/Colab); cortar K, ε e seeds no CIFAR;
  usar só o Purchase-100.

## 2026-11-26 — Importar a ScatterNet direto do frontend 2D do kymatio

- **O quê:** usar `from kymatio.scattering2d.frontend.torch_frontend import ScatteringTorch2D` em vez de
  `from kymatio.torch import Scattering2D`.
- **Por quê:** o kymatio 0.3.0 importa `scipy.special.sph_harm` no módulo 3D, função removida do scipy
  recente, e `kymatio.torch` carrega esse módulo. O frontend 2D (o único que usamos) não depende dela.
- **Alternativas:** fixar um scipy antigo (afetaria o resto do projeto) ou instalar o kymatio do GitHub.

## 2026-11-26 — Medições da ScatterNet na CPU

- Features ScatterNet (J=2) de uma imagem 32×32×3: tensor 3×81×8×8 = 15 552 valores.
- Extração: ~76 imagens/s, ou seja, ~13 min para as 60 mil imagens do CIFAR-10 (feita **uma vez** e salva).
- Classificador linear com DP-SGD (*ghost clipping*): ~1 900 amostras/s. CNN pequena sobre as features:
  ~300 amostras/s, ou seja, bem mais cara. Ponto de partida: classificador **linear**, como no artigo de Tramèr & Boneh.
- Memória: as features de 60 mil imagens ocupam ~3,7 GB em float32; guardar em **float16** (~1,9 GB)
  por causa dos 9,4 GB de RAM.

## 2026-11-26 — Repetições = modelos-alvo dentro dos K modelos (decidido pelo autor)

- **O quê:** para cada (dataset, ε) treinamos **K = 16 modelos uma única vez**, cada um com sua própria
  seed e sua própria metade aleatória do pool. Na avaliação, **cada modelo faz o papel de alvo** e os
  outros 15 fazem o papel de shadow models. As métricas são reportadas como **média ± desvio padrão entre
  os modelos-alvo** (no mínimo 3; por padrão, todos os 16).
- **Por quê:** é o protocolo de Carlini et al. (2022). Como os K modelos já diferem na seed de
  inicialização, no ruído do DP-SGD e no subconjunto de treino, eles já são repetições independentes do
  experimento. Treinar 3 conjuntos de 16 modelos triplicaria o custo (~17 h → ~5–6 h de CPU) sem trazer
  um tipo novo de variação.
- **Alternativas:** 3 seeds × K=16 (plano original, ~17 h); K=8 (~3 h, LiRA online mais fraco); GPU na
  nuvem.

## 2026-11-26 — Normalização das features ScatterNet antes do treino

- **O quê:** normalizar as features de cada imagem por grupos de canais (como uma GroupNorm **sem
  parâmetros**) uma única vez, na extração, e treinar com DP só uma camada linear.
- **Por quê:** essa normalização usa só a própria imagem (não depende de outros dados), então não gasta
  privacidade. Tirar os parâmetros da GroupNorm do treino deixa o DP-SGD ~2,5× mais rápido
  (~2 000 → ~5 000 amostras/s com 6 threads).
- **Alternativas:** GroupNorm com parâmetros aprendidos (como em Tramèr & Boneh, 2021), mais lenta.

## 2026-11-28 — Hiperparâmetros de DP-SGD do Purchase-100

- **O quê:** SGD sem momentum, **lr = 1,0**, **C = 1,0**, lote esperado de 512 (amostragem de Poisson),
  30 épocas. Escolhidos por `scripts/tune_dp.py` em ε = 4 (tabela em `results/tables/tuning_purchase100.csv`),
  usando como validação a acurácia nos não membros do modelo 0 (nem o teste nem os ataques foram olhados).
- **Resultado da grade:** o que importa é o produto lr × C (o tamanho efetivo do passo). Com lr × C ≈ 1 o
  modelo aprende (53% de acurácia de validação); com lr × C ≥ 3 o treino diverge (≤ 13%); com lr × C ≤ 0,3
  aprende devagar demais em 30 épocas.
- **Limitação:** a calibração usa dados do pool, que são privados; em rigor ela também gastaria
  privacidade (Papernot & Steinke, 2022). Como é feita uma única vez, num único ε, e escolhe só 2 números,
  tratamos esse custo como desprezível, que é a prática comum na literatura.

## 2026-11-28 — Shadow models sobrepostos aos dados da vítima (protocolo do LiRA)

- **O quê:** os shadow models são os outros K-1 modelos, treinados em metades aleatórias **do mesmo pool**
  da vítima. Logo, os dados do atacante **não são disjuntos** dos dados de treino da vítima, e o LiRA
  online usa shadow models que treinaram com o próprio exemplo consultado.
- **Por quê:** é o protocolo de Carlini et al. (2022) pedido para o LiRA, e o LiRA online exige modelos
  IN para cada exemplo. Isso descreve um atacante **mais forte** que o do cenário "dados disjuntos":
  ele pode treinar modelos com os registros candidatos (que ele tem em mãos, já que quer testá-los).
  Para avaliar uma **defesa**, é a escolha conservadora: se a DP resiste a esse atacante, resiste a um
  mais fraco.
- **Consequência para o artigo:** o modelo de ameaça (`docs/threat_model.md`) descreve as duas premissas.
  Os ataques mais simples (loss, confiança, entropia, Shokri) e o LiRA offline precisam apenas de modelos
  que **não** viram o exemplo, mais perto do cenário original.

## 2026-11-28 — Simplificações no ataque de Shokri et al.

- **O quê:** classificador de ataque por classe = regressão logística sobre o vetor de log-probabilidades
  (em vez de uma rede neural), alimentado por 4 shadow models.
- **Por quê:** custo. São 100 classes × 16 alvos × 8 ε no Purchase; uma rede por classe seria cara na CPU.
  O ataque de Shokri serve aqui de referência histórica; os ataques principais são o LiRA e o de Song & Mittal.

## 2026-11-28 — Como os limiares são escolhidos e como o ε empírico é calculado

- **Limiares:** para cada alvo k, o ataque é aplicado a um shadow model (o primeiro dos outros), como se
  ele fosse o alvo, usando os demais como shadows. Nele escolhemos (a) o limiar de maior acurácia
  balanceada e (b) o limiar de maior ε empírico. Os dois são aplicados ao alvo. Os membros do alvo nunca
  são usados para escolher nada.
- **ε empírico:** ε_emp = max(ln((TPR_inf − δ)/FPR_sup), ln((TNR_inf − δ)/FNR_sup)), com TPR_inf, FPR_sup, etc.
  dados por intervalos de Clopper–Pearson de 95%. Escolher o limiar em outro modelo evita inflar o ε
  ao testar milhares de limiares nos mesmos dados.
- **Ressalva estatística:** os ~N exemplos avaliados vêm de **um único treino** do alvo, não de N treinos
  independentes como numa auditoria clássica (Jagielski et al., 2020). Steinke, Nasr & Jagielski (2023,
  *Privacy Auditing with One (1) Training Run*) mostram que, com inclusão aleatória e independente dos
  exemplos (é o nosso caso: para um modelo fixo, cada exemplo entra com probabilidade 1/2,
  independentemente), auditar com uma execução é válido, mas o limite deles é mais conservador que o
  Clopper–Pearson simples. Por isso tratamos nosso ε_emp como uma **estimativa** do limite inferior, e não
  como uma prova formal. De qualquer forma, ε_emp > ε teórico indicaria um bug.

## 2026-11-28 — Hiperparâmetros de DP-SGD do CIFAR-10 (ScatterNet + linear)

- **O quê:** SGD com momentum 0,9, **lr = 2,0**, **C = 0,1**, lote esperado de 4 096, 30 épocas. Escolhidos
  por `scripts/tune_dp.py` em ε = 4 (tabela em `results/tables/tuning_cifar10.csv`), com a mesma regra
  do Purchase-100 (acurácia nos não membros do modelo 0).
- **Resultado da grade:** C = 0,1 venceu em todos os lr (C = 1 perde 5 a 10 pontos). Com C = 0,1 o lr
  quase não importa entre 1 e 4 (60,4% a 61,3%). Acurácia de validação de 61,3% em ε = 4, coerente com
  Tramèr & Boneh (2021), que relatam ~67% em ε = 3 com o dobro de dados de treino (50 mil contra 25 mil).
- **Observação:** C = 0,1 é o menor valor testado (borda da grade). Não testamos valores menores por
  economia de tempo; Tramèr & Boneh também usam C = 0,1.

## 2026-11-28 — Calibração da linha de base sem DP

- **Problema encontrado:** com Adam (lr = 1e-3, 30 épocas, sem regularização), o modelo sem DP do
  CIFAR-10 teve **58,8%** de acurácia de teste, abaixo dos 61,3% do modelo **com** DP em ε = 4. Ele decorava
  o treino (88,8%) e generalizava mal. Uma linha de base assim exageraria o vazamento sem DP e não é o que
  um praticante entregaria.
- **O quê:** calibrar também a linha de base (`scripts/tune_dp.py --nondp`) com a mesma regra da DP
  (acurácia nos não membros do modelo 0, sem olhar teste nem ataques), nos dois datasets.
- **Resultado:**
  - CIFAR-10: Adam **lr = 1e-4**, weight decay 1e-3, **10 épocas**: validação de **64,4%** (treino 78,8%).
    O weight decay quase não importa; o lr menor e menos épocas, sim.
  - Purchase-100: Adam lr = 1e-3, **weight decay 1e-4**, 30 épocas: validação de **81,1%** (treino 99,6%),
    contra 80,4% sem weight decay. Coerente com a literatura de MIA no Purchase-100 (~80%).
- **Consequência:** a lacuna treino−teste das linhas de base é a de um modelo bem ajustado, não a de um
  modelo artificialmente sobreajustado. Os modelos 0 treinados antes com a configuração antiga foram apagados.
- Tabelas: `results/tables/tuning_nondp_cifar10.csv` e `results/tables/tuning_nondp_purchase100.csv`.

## 2026-11-28 — Viés do LiRA online com poucos shadow models (corrigido)

- **Sintoma:** na primeira rodada completa, o LiRA online ficou **abaixo de 0,5** de AUC nos menores ε
  (0,493 no Purchase-100 com ε = 1; 0,495 no CIFAR-10 com ε = 0,5) e abaixo do LiRA offline em todos os ε
  com DP. Um ataque não deveria ficar sistematicamente pior que o acaso.
- **Diagnóstico:** o keep matrix põe cada exemplo em exatamente K/2 = 8 modelos. Tirando o alvo, os 15
  shadows têm **7 IN e 8 OUT** quando o exemplo é membro do alvo e **8 IN e 7 OUT** quando não é. A
  pontuação online é (μ_in − μ_out)(2φ − μ_in − μ_out)/(2σ²); sem vazamento, sua média é
  −σ²(1/n_in − 1/n_out)/2, **negativa para membros e positiva para não membros**. Ou seja, a própria
  assimetria entre os grupos empurra a AUC para baixo de 0,5. A versão offline usa só μ_out e não tem esse
  problema. Simulação sem vazamento algum (16 modelos, 20 mil exemplos): online 0,490 ± 0,004, offline
  0,500 ± 0,004. Carlini et al. (2022) usam o mesmo keep matrix, mas com 256 modelos o efeito
  (1/127 − 1/128) é desprezível; com K = 16 (1/7 − 1/8), não.
- **Correção:** antes de ajustar as gaussianas, para cada exemplo, descartar ao acaso um shadow do grupo
  maior, deixando 7 IN e 7 OUT (`_balanced_masks` em `src/attacks/lira.py`). Nenhum hiperparâmetro mudou;
  os modelos treinados são os mesmos; só a avaliação dos ataques foi refeita.
- **Teste:** `test_lira_online_is_unbiased_without_signal` (falha com o código antigo: AUC média 0,493;
  passa com o novo).
- **Alternativa descartada:** usar K/2 − 1 shadows fixos de cada lado para todos os exemplos exigiria
  outro keep matrix e um novo treino; a correção por exemplo resolve o mesmo problema sem retreinar.

## 2026-11-28 — Por que o LiRA offline supera o online nos modelos com DP

- **Observação:** depois da correção acima, o LiRA online deixou de ficar abaixo de 0,5, mas continua com
  AUC menor que o offline em todos os ε finitos (ex.: CIFAR-10, ε = 8: online 0,591, offline 0,623). Sem DP
  (ε = ∞), o online vence (0,703 × 0,692).
- **Diagnóstico (não é bug):** o online precisa **estimar** μ_in − μ_out com 7 modelos de cada lado; o
  offline já assume a direção certa (membro → φ maior). Quando o vazamento é forte, essa estimativa é boa e
  o online aproveita a informação extra; quando é fraco (DP), o ruído da estimativa domina. Simulação com
  um deslocamento φ_membro − φ_não_membro igual para todo exemplo (ruído entre modelos = 1):

  | deslocamento | online (K=16) | offline (K=16) | online (K=64) | offline (K=64) |
  |---|---|---|---|---|
  | 0,1 | 0,505 | 0,525 | 0,505 | 0,528 |
  | 0,3 | 0,538 | 0,581 | 0,565 | 0,583 |
  | 1,0 | 0,735 | 0,747 | 0,755 | 0,757 |
  | 2,0 | 0,909 | 0,907 | 0,919 | 0,918 |

  O padrão é o mesmo dos dados reais e persiste com K = 64, então não é só falta de shadow models.
- **Consequência para o artigo:** reportar os dois; o "melhor ataque" em cada ε (usado no ε empírico) é
  escolhido entre todos. Com DP, o atacante deveria preferir o offline.

## 2026-11-29 — Teste de sensibilidade: Purchase-100 em ε = 1 com outros hiperparâmetros

- **Motivo:** na rodada completa, o Purchase-100 com os hiperparâmetros escolhidos em ε = 4 (lote 512,
  30 épocas, lr 1) ficou no nível do acaso em ε = 1 (3,0%) e ε = 0,5 (1,2%). Pergunta: é a DP ou são os
  hiperparâmetros?
- **Como:** `scripts/tune_dp.py --eps 1 --grid small_eps_grids` (modelo 0, critério = acurácia nos não
  membros; ataques não usados). Grade: lote {1024, 4096} × épocas {30, 100} × lr {1, 4}.
  Tabela: `results/tables/tuning_purchase100_eps1_small_eps_grids.csv`.
- **Resultado:** melhor = lote 4096, 100 épocas, lr 1: **24,7%** de validação (contra 3,0%). Lotes maiores
  ajudam muito (lote 1024 já dá 16,8% com 30 épocas); lr 4 e algumas combinações de 100 épocas divergem
  (~1%). O melhor ponto está na borda da grade (lr = 1 é o menor valor testado).
- **Conclusão:** o colapso em ε pequeno vinha sobretudo dos hiperparâmetros, não só da DP. A grade original
  em ε = 4 variava só lr e C; o tamanho do lote e o número de épocas, que são os hiperparâmetros mais
  importantes do DP-SGD, ficaram fixos.

## 2026-11-29 — Nova calibração do Purchase-100 e lr calibrado por ε (decidido pelo autor)

- **Por quê:** o teste de sensibilidade acima mostrou que a 1ª calibração (só lr × C, lote 512, 30 épocas)
  deixou de fora os hiperparâmetros mais importantes do DP-SGD (lote e épocas).
- **2ª calibração em ε = 4** (`results/tables/tuning_purchase100.csv`; a 1ª ficou em
  `tuning_purchase100_v1.csv`): lote {512, 1024, 4096} × épocas {30, 100} × lr {0,3; 1; 2}. Melhor: **lote
  4096, 100 épocas, lr 2: 59,3%** de validação (a configuração antiga dava 52,9%).
- **Problema:** essa combinação **diverge em ε pequeno** (checagem só de acurácia,
  `tuning_purchase100_eps*_stability_grids.csv`): 4,8% em ε = 1 e 1,1% em ε = 0,5. Com mais ruído, lr 2 é
  agressivo demais; com lr 1, a mesma configuração dava 24,7% em ε = 1.
- **Decisão (autor):** manter lote, épocas e C de uma única calibração, mas **calibrar o lr em cada ε**,
  com o mesmo critério (acurácia nos não membros do modelo 0; ataques nunca usados). É o que faria quem
  publica um modelo com um ε específico. Aplicado **aos dois datasets**, para a comparação ser justa:
  Purchase-100 lr ∈ {0,5; 1; 2; 4}; CIFAR-10 lr ∈ {1; 2; 4} (8 já perdia em ε = 4).
  Script: `scripts/tune_per_eps.sh`; tabelas `tuning_<dataset>_eps<ε>_per_eps_grids.csv`; valores
  escolhidos em `dp_per_eps` no config.
- **Desvio do plano original:** o plano inicial previa calibrar lr e C num único ε. A mudança vale para todos
  os ε e é declarada no artigo. Custo: calibrar o lr em cada ε não conta no orçamento de privacidade
  (a prática comum também ignora isso; ver Papernot & Steinke, 2022, *Hyperparameter Tuning with Renyi
  Differential Privacy*), o que é uma limitação a mencionar.
- **Reaproveitamento:** o treino agora compara os hiperparâmetros salvos de cada modelo com os do config e
  só retreina se mudaram; a avaliação dos ataques é refeita só nos ε em que algum modelo mudou.

## 2026-11-30 — lr escolhido em cada ε

- **Grade:** Purchase-100 lr ∈ {0,5; 1; 2; 4} e CIFAR-10 lr ∈ {1; 2; 4} na primeira passada. Como o melhor
  caiu na borda em vários ε, a grade foi **estendida uma vez** nas duas pontas: Purchase-100
  {0,25; …; 8}, CIFAR-10 {0,5; …; 8}, para todos os ε. Critério: acurácia nos não membros do modelo 0.

  | ε | Purchase-100: lr (validação) | CIFAR-10: lr (validação) |
  |---|---|---|
  | 0,5 | 0,25 (15,6%) | 0,5 (51,0%) |
  | 1 | 0,5 (34,1%) | 0,5 (56,1%) |
  | 2 | 1 (51,7%) | 1 (59,2%) |
  | 4 | 2 (59,3%) | 2 (61,3%) |
  | 8 | 2 (61,4%) | 4 (62,8%) |
  | 10 | 8 (64,5%) | 4 (63,1%) |
  | 50 | 8 (65,6%) | 8 (64,5%) |

- **Padrão:** quanto menor o ε (mais ruído), menor o lr ideal, como esperado.
- **Limitações:** (1) a escolha usa **um único modelo** por combinação, e diferenças de 1 a 2 pontos estão
  dentro do ruído (ex.: Purchase-100 em ε = 8, lr 2 e 4 empatam em 61,4%, e lr 8 dá 57,8%, enquanto em
  ε = 10 lr 8 dá 64,5%); por isso a curva de lr não é monótona. (2) Mesmo depois da extensão, alguns ε
  ainda ficaram na borda (Purchase-100 ε = 0,5, 10 e 50; CIFAR-10 ε = 0,5, 1 e 50). Paramos aqui: as
  diferenças para o vizinho são pequenas, exceto no Purchase-100 em ε = 0,5 (15,6% × 10,7%), onde um lr
  ainda menor talvez ajude. (3) A calibração por ε não é descontada do orçamento de privacidade.
- **Reaproveitamento:** CIFAR-10 em ε = 4 manteve lr 2, então os modelos e ataques existentes valem.

## 2026-11-30 — Resultados finais e o pico de vazamento do Purchase-100 em ε = 10

- **Rodada final:** os 7 ε com DP do Purchase-100 foram retreinados (lote 4096, 100 épocas, lr por ε) e
  6 dos 7 do CIFAR-10 (ε = 4 manteve o lr e foi reaproveitado). Checagens: 16 modelos e 16 alvos
  avaliados por configuração; todos com os hiperparâmetros do config; ε gasto entre 98% e 100% do alvo;
  nenhum alvo com ε empírico acima do teórico (máximo: 30% do teórico); avaliação dos ataques mais nova
  que os modelos em todas as pastas.
- **Observação:** no Purchase-100, o vazamento em ε = 10 (LiRA offline AUC 0,654, ε empírico 1,25) é
  **maior** que em ε = 50 (0,598; 0,60) e ε = 8 (0,580; 0,35). Um ataque que melhora com ε menor pede
  investigação.
- **Diagnóstico:** o vazamento acompanha a **lacuna treino − teste**, que depende do lr escolhido em cada ε:

  | ε | lr | treino | teste | lacuna | AUC LiRA offline |
  |---|---|---|---|---|---|
  | 50 | 8 | 0,763 | 0,680 | 0,084 | 0,598 |
  | 10 | 8 | 0,788 | 0,639 | 0,149 | 0,654 |
  | 8 | 2 | 0,656 | 0,603 | 0,053 | 0,580 |

  Com lr 8, o modelo de ε = 10 decora mais o treino. Em ε = 50, o mesmo lr dá resultados mais variáveis
  entre modelos (desvio de 0,018 na acurácia de teste, contra 0,004 em ε = 10). Não é bug: o ε continua
  sendo respeitado (ε empírico 1,25 ≪ 10). É um achado para a discussão: **dentro do limite garantido pela
  DP, o vazamento real depende muito dos hiperparâmetros** (aqui, do lr), não só de ε. Uma calibração que
  olhasse só a acurácia (como a nossa e a de um praticante) pode, sem querer, escolher a configuração que
  mais vaza.
- **No CIFAR-10** o vazamento cai de forma monotônica com ε (LiRA offline 0,679 → 0,522 de ε = 50 a 0,5).

## 2026-11-30 — Experimento extra: defesas sem garantia formal (desenho fixado antes dos resultados)

- **Pergunta:** com a mesma acurácia, o DP-SGD protege mais do que regularizar um modelo comum?
- **Defesas (todas sem DP), partindo da linha de base calibrada:** early stopping (menos épocas), weight
  decay forte e dropout. O dropout entra só no Purchase-100: no CIFAR-10 o modelo é uma camada linear, e
  dropout na entrada faria papel parecido com o do weight decay.
- **Escolha da intensidade (regra fixada aqui, antes de qualquer ataque):** triagem com o modelo 0
  (`scripts/tune_dp.py --nondp --grid screen_*`), olhando só a acurácia nos não membros. Para cada defesa,
  ficam as intensidades com acurácia mais próxima da acurácia de teste média da DP em **ε = 8** e em
  **ε = 1** (Purchase-100: 60,3% e 35,1%; CIFAR-10: 63,3% e 56,4%). Se as duas escolhas coincidirem, fica
  uma só. Se nenhuma intensidade chegar perto de um alvo, registramos isso em vez de forçar.
- **Avaliação:** 16 modelos por defesa (mesmas metades do pool), os mesmos 6 ataques e as mesmas métricas.
  Na comparação usamos o **melhor dos 6 ataques** em cada configuração (pior caso para o defensor).
- **Figura:** `defenses_frontier_<dataset>`: sucesso do melhor ataque × acurácia de teste, com a curva da
  DP (um ponto por ε) e os pontos das defesas. **Tabela:** `defenses_<dataset>.{csv,md}`, cada defesa ao
  lado do ponto de DP de acurácia mais próxima.
- **Código:** `scripts/run_defenses.py`; dropout opcional em `src/models.py` (desligado por padrão, então os
  modelos já treinados não mudam); agregação compartilhada `collect_results` em `src/evaluate.py`.

## 2026-11-30 — Experimento extra: resultado da triagem e resultados

**Triagem (só acurácia nos não membros do modelo 0; tabelas `results/tables/tuning_nondp_*_screen_*.csv`).**

| dataset | defesa | intensidades testadas → acurácia | escolhidas |
|---|---|---|---|
| Purchase-100 | early stopping (épocas) | 1 → 0,540; 2 → 0,622; 3 → 0,688; 5 → 0,745 | 2 (alvo ε = 8) e 1 (mais perto do alvo ε = 1) |
| Purchase-100 | weight decay | 0,001 → 0,792; 0,003 → 0,765; 0,01 → 0,610; 0,03 → 0,059 | 0,01 |
| Purchase-100 | dropout | 0,3 → 0,802; 0,5 → 0,765; 0,7 → 0,595; 0,9 → 0,028 | 0,7 |
| CIFAR-10 | early stopping (épocas) | 1 → 0,602; 2 → 0,610; 3 → 0,633; 5 → 0,641 | 3 (alvo ε = 8) e 1 |
| CIFAR-10 | weight decay | 0,01 → 0,644; 0,03 → 0,644; 0,1 → 0,641; 0,3 → 0,629; 1,0 → 0,604 | 0,3 e 1,0 |

- **Nenhuma defesa barata chega ao alvo de ε = 1** (Purchase-100: 35,1%; CIFAR-10: 56,4%). No Purchase-100
  o weight decay e o dropout "despencam" entre duas intensidades vizinhas (de ~60% para ~5% ou ~3%), e o
  early stopping com 1 época ainda dá 54%. No CIFAR-10 o menor valor alcançado foi ~60%. Para o alvo de
  ε = 1 ficou, quando havia, a intensidade mais forte que ainda produz um modelo útil; a tabela final
  pareia cada defesa com o ponto de DP de acurácia mais próxima, então a comparação continua justa.

**Resultados (16 alvos por defesa; melhor dos 6 ataques; tabelas `defenses_<dataset>.md`, figura
`defenses_frontier_<dataset>`).**

- **Purchase-100.** Na mesma faixa de acurácia (55–65%), as defesas baratas ficam em cima ou um pouco
  abaixo da curva da DP na AUC (0,546–0,587 contra 0,580–0,654 da DP) e perto dela no TPR a 0,1% de FPR
  (0,20–0,33% contra 0,20–0,34%). No ε empírico o quadro é misto: early stopping fica abaixo da DP
  (0,63 contra 1,25 do ε = 10, que é o ponto do pico já explicado acima), enquanto dropout (0,94 contra
  0,35 do ε = 8) e weight decay (0,81 contra 0,51 do ε = 4) ficam acima.
- **CIFAR-10.** As quatro defesas caem praticamente sobre a curva da DP nas três métricas. O weight decay
  0,3 tem ε empírico um pouco maior que a DP de mesma acurácia (1,43 contra 1,04 do ε = 10), e o weight
  decay 1,0 um pouco menor (0,42 contra 0,74 do ε = 4); as barras de desvio padrão se sobrepõem.
- **Leitura.** Contra os ataques que usamos, e com a mesma acurácia, **a DP não mede como claramente mais
  privada do que uma regularização comum bem escolhida**: boa parte da redução de vazamento vem de
  diminuir o sobreajuste, e isso as defesas baratas também fazem. As vantagens da DP que este experimento
  mostra são outras:
  1. **garantia formal:** o ε teórico limita *qualquer* ataque, inclusive ataques mais fortes que os
     nossos e exemplos atípicos; para as defesas baratas o ε empírico é só um limite inferior, sem teto
     conhecido;
  2. **controle contínuo:** a DP cobre toda a faixa de acurácia (de 16% a 68% no Purchase-100), enquanto
     as defesas baratas só alcançam a faixa de alta acurácia e mudam de forma abrupta com a intensidade.
- **Limitações desta comparação:** poucas intensidades por defesa; intensidades escolhidas com o modelo 0
  (sem DP, sem custo de privacidade contabilizado); uma só arquitetura por dataset; ataques de caixa-preta
  médios (não auditorias com exemplos "canário", que é onde a garantia da DP faz mais diferença).
