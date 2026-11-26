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
