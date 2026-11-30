# Credits

Third-party datasets, libraries and code used in this experiment.

## Datasets

### Purchase-100

- **Source:** <https://www.comp.nus.edu.sg/~reza/files/dataset_purchase.tgz>, the preprocessed version
  released by the authors of Shokri et al., 2017 (also used by ML Privacy Meter).
- **Origin:** Kaggle "Acquire Valued Shoppers Challenge"; 197,324 records, 600 binary features,
  100 classes (clusters of purchase profiles).
- **Checksum (SHA-256 of the `.tgz`):** `5d11041c383e5885c14098a5043fd63c30f495408289815d3f257da58c4f3046`
- **Paper:** R. Shokri, M. Stronati, C. Song, V. Shmatikov. *Membership Inference Attacks Against Machine
  Learning Models.* IEEE S&P 2017.

### CIFAR-10

- **Source:** downloaded through `torchvision.datasets.CIFAR10`.
- **Paper:** A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* Tech. report, 2009.

## Libraries

| Library | Used for | Reference |
|---------|----------|-----------|
| [Opacus](https://github.com/pytorch/opacus) | DP-SGD training, privacy accounting, ghost clipping | Yousefpour et al., 2021, *Opacus: User-Friendly Differential Privacy Library in PyTorch* |
| [Kymatio](https://github.com/kymatio/kymatio) | Fixed ScatterNet feature extractor for CIFAR-10 | Andreux et al., 2020, *Kymatio: Scattering Transforms in Python* (JMLR) |
| PyTorch / torchvision | Models, training, CIFAR-10 loader | Paszke et al., 2019 |
| scikit-learn, SciPy, NumPy, pandas, Matplotlib | Metrics, statistics, tables, figures | — |

## Methods adapted

- **ScatterNet features + DP linear classifier** for CIFAR-10: setup from F. Tramèr, D. Boneh.
  *Differentially Private Learning Needs Better Features (or Much More Data).* ICLR 2021.
  Reimplemented here with Kymatio + Opacus (no code copied).

## Methods implemented from papers

Implemented from the papers' descriptions (no code copied). Each file's docstring cites its source.

| File | Method | Paper |
|------|--------|-------|
| `src/attacks/loss.py` | Loss-threshold attack | Yeom et al., *Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting*, CSF 2018 |
| `src/attacks/entropy.py` | Confidence and modified-entropy attacks with class-wise thresholds | Song & Mittal, *Systematic Evaluation of Privacy Risks of Machine Learning Models*, USENIX Security 2021 |
| `src/attacks/shadow.py` | Shadow-model attack (simplified: per-class logistic regression) | Shokri et al., *Membership Inference Attacks Against Machine Learning Models*, IEEE S&P 2017 |
| `src/attacks/lira.py`, `src/data.py` | LiRA (online/offline), scaled logit, keep matrix with each example in half of the models | Carlini et al., *Membership Inference Attacks From First Principles*, IEEE S&P 2022 |
| `src/metrics.py` | Empirical ε lower bound with Clopper–Pearson intervals | Jagielski et al., NeurIPS 2020; Nasr et al., IEEE S&P 2021 |

Full BibTeX in [`references.bib`](references.bib).
