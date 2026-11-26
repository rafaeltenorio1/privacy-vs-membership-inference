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
