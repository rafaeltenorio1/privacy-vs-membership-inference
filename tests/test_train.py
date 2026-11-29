"""Testes da escolha de hiperparâmetros por ε."""

from src.train import hyperparams

DS_CFG = {
    "nondp": {"optimizer": "adam", "lr": 0.001},
    "dp": {"optimizer": "sgd", "lr": 2.0, "batch_size": 4096},
    # No YAML, a chave pode virar número (0.5) ou texto ("1"); as duas formas devem funcionar.
    "dp_per_eps": {0.5: {"lr": 0.5}, "1": {"lr": 1.0}},
}


def test_per_eps_override_replaces_only_given_keys():
    assert hyperparams(DS_CFG, 0.5) == {"optimizer": "sgd", "lr": 0.5, "batch_size": 4096}
    assert hyperparams(DS_CFG, 1.0)["lr"] == 1.0


def test_eps_without_override_uses_dp_and_inf_uses_nondp():
    assert hyperparams(DS_CFG, 8.0) == DS_CFG["dp"]
    assert hyperparams(DS_CFG, float("inf")) == DS_CFG["nondp"]
    assert hyperparams({"dp": {"lr": 1.0}}, 4.0) == {"lr": 1.0}  # sem dp_per_eps
