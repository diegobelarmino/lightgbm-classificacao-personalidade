"""Persistência do LGBMClassifier treinado e do model card."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from lightgbm import LGBMClassifier

from .dados import ALVO, CLASSES, NOMES_CLASSES, PREDITORAS
from .modelo import Resultado

PASTA_PADRAO = "models"


def salvar_modelo(
    modelo: LGBMClassifier,
    resultado: Resultado,
    pasta: str | Path = PASTA_PADRAO,
) -> tuple[Path, Path]:
    """Grava o pipeline em joblib comprimido e os metadados em JSON."""
    destino = Path(pasta)
    destino.mkdir(parents=True, exist_ok=True)

    caminho_modelo = destino / "modelo.joblib"
    caminho_card = destino / "model_card.json"
    joblib.dump(modelo, caminho_modelo, compress=3)

    card = {
        "algoritmo": "LGBMClassifier",
        "objective": "multiclass",
        "num_class": len(CLASSES),
        "parametros": {
            "num_leaves": resultado.num_leaves,
            "learning_rate": resultado.learning_rate,
            "min_child_samples": resultado.min_child_samples,
            "n_estimators": resultado.n_estimators,
            "subsample": resultado.subsample,
            "subsample_freq": 1,
            "colsample_bytree": resultado.colsample_bytree,
            "reg_lambda": resultado.reg_lambda,
        },
        "preditores": PREDITORAS,
        "alvo": ALVO,
        "classes": CLASSES,
        "nomes_classes": NOMES_CLASSES,
        "metricas_teste": {
            "acuracia": resultado.acuracia,
            "acuracia_balanceada": resultado.acuracia_balanceada,
            "f1_macro": resultado.f1_macro,
            "f1_weighted": resultado.f1_weighted,
            "precisao_macro": resultado.precisao_macro,
            "revocacao_macro": resultado.revocacao_macro,
            "log_loss": resultado.log_loss,
            "roc_auc_macro": resultado.roc_auc_macro,
            "pr_auc_macro": resultado.pr_auc_macro,
            "erros": resultado.erros,
            "total": resultado.total,
        },
        "aviso": (
            "Modelo treinado no dataset sintético de 20.000 perfis de personalidade "
            "(29 features numéricas em escala 0–10). O alvo foi gerado com médias "
            "específicas por classe e ruído normal; os rótulos não representam pessoas "
            "reais nem um instrumento psicométrico válido. Não usar para decisões sobre "
            "indivíduos (contratação, crédito, seguro, saúde etc.). Decisão por argmax "
            "das probabilidades."
        ),
    }
    caminho_card.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho_modelo, caminho_card


def carregar_modelo(pasta: str | Path = PASTA_PADRAO) -> tuple[LGBMClassifier, dict]:
    """Carrega modelo e model card, falhando cedo se algo estiver ausente."""
    origem = Path(pasta)
    caminho_modelo = origem / "modelo.joblib"
    caminho_card = origem / "model_card.json"
    if not caminho_modelo.exists() or not caminho_card.exists():
        raise FileNotFoundError(
            f"Modelo ou model card ausente em {origem}; rode 'personalidade treinar'."
        )
    modelo = joblib.load(caminho_modelo)
    if not isinstance(modelo, LGBMClassifier):
        raise TypeError("O arquivo não contém um LGBMClassifier.")
    card = json.loads(caminho_card.read_text(encoding="utf-8"))
    return modelo, card
