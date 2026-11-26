# Ambiente de execução

Registro do hardware e do software usados nos experimentos (levantado em 26/11/2026).

## Hardware

| Item | Valor |
|------|-------|
| CPU | AMD Ryzen 5 5500U (6 núcleos / 12 threads) |
| GPU | **nenhuma** (todo o treino roda na CPU) |
| RAM | 9,4 GB (disponível ao WSL) + 3 GB de swap |
| Disco | ~950 GB livres |
| Sistema | Windows + WSL2, Ubuntu 26.04.1 LTS (kernel 6.6.87.2-microsoft-standard-WSL2) |

## Software

Gerenciado com **uv**; as versões exatas (inclusive dependências transitivas) estão travadas em `uv.lock`.

| Pacote | Versão |
|--------|--------|
| Python | 3.12.15 |
| torch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| opacus | 1.6.0 |
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| pyyaml | 6.0.4 |
| tqdm | 4.70.1 |
| pytest (dev) | 9.2.0 |

O PyTorch é instalado a partir do índice **somente CPU** (`download.pytorch.org/whl/cpu`, ver
`pyproject.toml`), já que não há GPU.

## Medição de velocidade (benchmark inicial)

Dados aleatórios com o formato real, lotes de 256 amostras, SGD; DP-SGD com Opacus
(`noise_multiplier=1.0`, `max_grad_norm=1.0`). Valores em amostras processadas por segundo durante o treino.

| Modelo | Sem DP | DP (`hooks`, padrão) | DP (`functorch`) | DP (`ghost`) |
|--------|-------:|---------------------:|-----------------:|-------------:|
| MLP Purchase-100 (~1,3 M parâmetros) | ~6 400 | ~140 | ~125 | **~3 100–3 650** |
| CNN pequena CIFAR-10 (5 convs, GroupNorm) | ~265 | ~155 | ~140 | ~115 |

- No Purchase-100, o *ghost clipping* deixa o DP-SGD ~25× mais rápido (ver `docs/decisoes.md`).
- Com 6 threads o desempenho é quase igual ao de 12, então dá para rodar **2 treinos em paralelo**.
- No CIFAR-10, a CPU é o gargalo: um modelo com DP em 25 mil imagens por 30 épocas levaria ~80 min.
