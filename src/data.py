"""Carregamento dos datasets e divisão em pool / teste / membros.

Visão geral
-----------
Para cada dataset montamos:

* um **pool** de exemplos: é daqui que saem os membros e os não membros de cada modelo;
* um **conjunto de teste**, fora do pool, usado só para medir a acurácia (utilidade).

Cada um dos K modelos é treinado em ~50% do pool (os seus **membros**); o restante do pool são os seus
**não membros**. Quem é membro de qual modelo fica numa matriz booleana ``keep`` de formato (K, N_pool):
``keep[k, i] == True`` significa "o exemplo i do pool foi usado no treino do modelo k".

Datasets
--------
* **Purchase-100** (tabular): 600 atributos binários, 100 classes (Shokri et al., 2017).
* **CIFAR-10** (imagens): em vez dos pixels, usamos features fixas de uma ScatterNet
  (Tramèr & Boneh, 2021). Ver ``docs/decisoes.md``.

Tudo que é baixado ou calculado fica em ``data/`` (fora do Git) e é reaproveitado nas próximas execuções.
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

DATA_DIR = Path("data")

PURCHASE_URL = "https://www.comp.nus.edu.sg/~reza/files/dataset_purchase.tgz"
PURCHASE_SHA256 = "5d11041c383e5885c14098a5043fd63c30f495408289815d3f257da58c4f3046"

# Médias e desvios por canal do CIFAR-10 (constantes públicas, usadas em toda a literatura).
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


# ---------------------------------------------------------------------------------------------------
# Purchase-100
# ---------------------------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_purchase100(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Devolve (X, y) do Purchase-100: X uint8 de formato (197324, 600) e y int64 em [0, 99]."""
    cache = data_dir / "purchase100.npz"
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["y"]

    raw_dir = data_dir / "purchase_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tgz = raw_dir / "dataset_purchase.tgz"
    if not tgz.exists():
        print(f"Baixando Purchase-100 de {PURCHASE_URL} ...")
        urllib.request.urlretrieve(PURCHASE_URL, tgz)
    if _sha256(tgz) != PURCHASE_SHA256:
        raise RuntimeError(f"Checksum inesperado em {tgz}; apague o arquivo e baixe de novo.")

    csv = raw_dir / "dataset_purchase"
    if not csv.exists():
        with tarfile.open(tgz) as tar:
            tar.extract("dataset_purchase", raw_dir, filter="data")

    # Cada linha: rótulo (1..100) seguido de 600 atributos binários.
    df = pd.read_csv(csv, header=None, dtype=np.uint8)
    y = df.iloc[:, 0].to_numpy().astype(np.int64) - 1  # rótulos passam a ser 0..99
    X = df.iloc[:, 1:].to_numpy()
    np.savez(cache, X=X, y=y)
    return X, y


# ---------------------------------------------------------------------------------------------------
# CIFAR-10 + ScatterNet
# ---------------------------------------------------------------------------------------------------
def scatter_features(images: torch.Tensor, batch_size: int = 500) -> np.ndarray:
    """Calcula as features ScatterNet (J=2) normalizadas de um lote de imagens (B, 3, 32, 32).

    A transformada de espalhamento (scattering) aplica filtros wavelet fixos, isto é, não aprende nada
    com os dados. Para uma imagem 32x32 com J=2 ela produz 3 canais de cor x 81 coeficientes, cada um
    num mapa 8x8, ou seja 15 552 números.

    Em seguida normalizamos **cada imagem separadamente** em 27 grupos de 9 canais (média 0, variância 1
    dentro de cada grupo), como uma GroupNorm sem parâmetros. Por usar só a própria imagem, essa etapa
    não gasta privacidade.
    """
    # Importa direto o frontend 2D: `kymatio.torch` carrega o módulo 3D, que é incompatível com o scipy
    # recente (ver docs/decisoes.md).
    from kymatio.scattering2d.frontend.torch_frontend import ScatteringTorch2D

    scattering = ScatteringTorch2D(J=2, shape=(32, 32))
    out = []
    for start in tqdm(range(0, len(images), batch_size), desc="ScatterNet", unit="lote"):
        x = images[start : start + batch_size]
        with torch.no_grad():
            s = scattering(x)  # (B, 3, 81, 8, 8)
        s = s.reshape(len(x), 27, -1)  # 27 grupos de 9 canais x 64 posições
        s = (s - s.mean(dim=2, keepdim=True)) / (s.std(dim=2, keepdim=True) + 1e-5)
        out.append(s.reshape(len(x), -1).numpy().astype(np.float16))
    return np.concatenate(out)


def load_cifar10_scatter(data_dir: Path = DATA_DIR) -> dict[str, np.ndarray]:
    """Devolve as features ScatterNet do CIFAR-10: X_train (50000, 15552), y_train, X_test, y_test.

    A extração (~13 min na CPU) só acontece na primeira vez; depois o resultado vem do cache em disco.
    As features ficam em float16 para caber na memória (~1,9 GB no total).
    """
    cache = data_dir / "cifar10_scatter.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}

    import torchvision
    from torchvision import transforms

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
    result = {}
    for split, train in [("train", True), ("test", False)]:
        ds = torchvision.datasets.CIFAR10(data_dir / "cifar10", train=train, download=True, transform=tf)
        images = torch.stack([ds[i][0] for i in range(len(ds))])
        result[f"X_{split}"] = scatter_features(images)
        result[f"y_{split}"] = np.array(ds.targets, dtype=np.int64)
    np.savez(cache, **result)
    return result


# ---------------------------------------------------------------------------------------------------
# Divisão em pool / teste e matriz de membros
# ---------------------------------------------------------------------------------------------------
def make_keep_matrix(n_models: int, n_pool: int, seed: int) -> np.ndarray:
    """Sorteia quais exemplos do pool entram no treino de cada modelo.

    Usa o mesmo truque do código do LiRA (Carlini et al., 2022): para cada exemplo, sorteia uma ordem
    aleatória dos K modelos e o coloca no treino dos K/2 primeiros. Assim **cada exemplo é membro de
    exatamente K/2 modelos** (bom para o LiRA online, que precisa de modelos IN e OUT para cada exemplo)
    e cada modelo recebe ~50% do pool.
    """
    if n_models % 2 != 0:
        raise ValueError("n_models (K) precisa ser par.")
    rng = np.random.default_rng(seed)
    order = rng.random((n_models, n_pool)).argsort(axis=0)  # posição de cada modelo no sorteio do exemplo
    return order < n_models // 2


def prepare_dataset(name: str, ds_cfg: dict, n_models: int, seed: int, out_dir: Path) -> dict:
    """Monta pool, teste e matriz ``keep`` de um dataset e salva os índices em ``out_dir/splits.npz``.

    Se ``splits.npz`` já existir, ele é reaproveitado (os índices não mudam entre execuções), e
    conferimos que ele corresponde à configuração atual.
    """
    pool_size, test_size = ds_cfg["pool_size"], ds_cfg["test_size"]
    rng = np.random.default_rng(seed)

    if name == "purchase100":
        X, y = load_purchase100()
        perm = rng.permutation(len(y))
        test_idx, pool_idx = perm[:test_size], perm[test_size : test_size + pool_size]
        X_pool, y_pool, X_test, y_test = X[pool_idx], y[pool_idx], X[test_idx], y[test_idx]
    elif name == "cifar10":
        d = load_cifar10_scatter()
        # O pool sai do conjunto de treino oficial e o teste, do conjunto de teste oficial.
        pool_idx = rng.permutation(len(d["y_train"]))[:pool_size]
        test_idx = rng.permutation(len(d["y_test"]))[:test_size]
        X_pool, y_pool = d["X_train"][pool_idx], d["y_train"][pool_idx]
        X_test, y_test = d["X_test"][test_idx], d["y_test"][test_idx]
    else:
        raise ValueError(f"Dataset desconhecido: {name}")

    keep = make_keep_matrix(n_models, pool_size, seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    split_file = out_dir / "splits.npz"
    if split_file.exists():
        old = np.load(split_file)
        same = (
            np.array_equal(old["pool_idx"], pool_idx)
            and np.array_equal(old["test_idx"], test_idx)
            and np.array_equal(old["keep"], keep)
        )
        if not same:
            raise RuntimeError(
                f"{split_file} não corresponde à configuração atual. Use outro diretório de saída "
                "ou apague os resultados antigos."
            )
    else:
        np.savez(split_file, pool_idx=pool_idx, test_idx=test_idx, keep=keep, y_pool=y_pool, y_test=y_test)

    return {
        "X_pool": X_pool,
        "y_pool": y_pool,
        "X_test": X_test,
        "y_test": y_test,
        "keep": keep,
        "n_classes": int(max(y_pool.max(), y_test.max()) + 1),
        "n_features": int(X_pool.shape[1]),
    }
