"""Métricas de classificação multiclasse (Ambivert, Extrovert, Introvert).

As classes são equilibradas (~33% cada), então acurácia e F1 macro são métricas
centrais e não há o problema de classe majoritária de outros datasets. Ainda
assim, reportamos precisão/revocação/F1 por classe, log loss, ROC-AUC e PR-AUC
one-vs-rest para mostrar onde o modelo erra e qual a qualidade das probabilidades.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .dados import CLASSES, NOMES_CLASSES


def _validar_probabilidade(probabilidade: Sequence[Sequence[float]]) -> np.ndarray:
    prob = np.asarray(probabilidade, dtype=float)
    if prob.ndim != 2 or prob.shape[1] != len(CLASSES):
        raise ValueError(
            f"As probabilidades precisam ser uma matriz n × {len(CLASSES)} na ordem de CLASSES."
        )
    if prob.shape[0] == 0:
        raise ValueError("A avaliação precisa de pelo menos um exemplo.")
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("As probabilidades precisam estar entre 0 e 1.")
    return prob


def _validar_classe(y_real: Sequence[object], n: int) -> np.ndarray:
    real = np.asarray(y_real, dtype=object).astype(str)
    if real.ndim != 1 or len(real) != n:
        raise ValueError("y_real e probabilidade precisam ter o mesmo número de linhas.")
    invalidas = set(real) - set(CLASSES)
    if invalidas:
        raise ValueError(f"Classes reais desconhecidas: {', '.join(sorted(invalidas))}.")
    return real


def prever_classes(
    probabilidade: Sequence[Sequence[float]],
    classes: Sequence[str] = CLASSES,
) -> np.ndarray:
    """Converte probabilidades em rótulos por argmax."""
    prob = np.asarray(probabilidade, dtype=float)
    if prob.ndim != 2 or prob.shape[1] != len(classes):
        raise ValueError("A matriz de probabilidades não bate com a lista de classes.")
    nomes = np.asarray(list(classes), dtype=object)
    return nomes[np.argmax(prob, axis=1)]


def matriz_confusao(
    y_real: Sequence[object],
    probabilidade: Sequence[Sequence[float]],
    classes: Sequence[str] = CLASSES,
) -> np.ndarray:
    """Matriz de confusão (linhas = real, colunas = previsto) na ordem de classes."""
    prob = _validar_probabilidade(probabilidade)
    real = _validar_classe(y_real, len(prob))
    previsto = prever_classes(prob, classes)
    return confusion_matrix(real, previsto, labels=list(classes))


def _auc_ovr(y_real: np.ndarray, prob: np.ndarray, classes: Sequence[str]) -> tuple[float, float]:
    rocs: list[float] = []
    prs: list[float] = []
    for indice, classe in enumerate(classes):
        y_bin = (y_real == classe).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            continue
        rocs.append(float(roc_auc_score(y_bin, prob[:, indice])))
        prs.append(float(average_precision_score(y_bin, prob[:, indice])))
    return float(np.mean(rocs)), float(np.mean(prs))


def metricas(
    y_real: Sequence[object],
    probabilidade: Sequence[Sequence[float]],
    classes: Sequence[str] = CLASSES,
) -> dict[str, float]:
    """Acurácia, acurácia balanceada, F1 macro/ponderado, log loss e AUCs."""
    prob = _validar_probabilidade(probabilidade)
    real = _validar_classe(y_real, len(prob))
    previsto = prever_classes(prob, classes)
    roc_macro, pr_macro = _auc_ovr(real, prob, classes)
    lista_classes = list(classes)
    return {
        "acuracia": float(accuracy_score(real, previsto)),
        "acuracia_balanceada": float(balanced_accuracy_score(real, previsto)),
        "f1_macro": float(f1_score(real, previsto, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(real, previsto, average="weighted", zero_division=0)),
        "precisao_macro": float(precision_score(real, previsto, average="macro", zero_division=0)),
        "revocacao_macro": float(recall_score(real, previsto, average="macro", zero_division=0)),
        "log_loss": float(log_loss(real, prob, labels=lista_classes)),
        "roc_auc_macro": roc_macro,
        "pr_auc_macro": pr_macro,
        "erros": int((previsto != real).sum()),
        "total": int(len(real)),
    }


def metricas_por_classe(
    y_real: Sequence[object],
    probabilidade: Sequence[Sequence[float]],
    classes: Sequence[str] = CLASSES,
) -> pd.DataFrame:
    """Suporte, TP/FP/FN/TN, precisão, revocação, F1, especificidade, AUC e PR-AUC."""
    prob = _validar_probabilidade(probabilidade)
    real = _validar_classe(y_real, len(prob))
    previsto = prever_classes(prob, classes)
    linhas = []
    for indice, classe in enumerate(classes):
        positivo_real = real == classe
        positivo_previsto = previsto == classe
        tp = int((positivo_real & positivo_previsto).sum())
        fp = int((~positivo_real & positivo_previsto).sum())
        fn = int((positivo_real & ~positivo_previsto).sum())
        tn = int((~positivo_real & ~positivo_previsto).sum())
        precisao = tp / (tp + fp) if tp + fp else 0.0
        revocacao = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precisao * revocacao / (precisao + revocacao) if precisao + revocacao else 0.0
        especificidade = tn / (tn + fp) if tn + fp else 0.0
        y_bin = positivo_real.astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            roc_auc = float("nan")
            pr_auc = float("nan")
        else:
            roc_auc = float(roc_auc_score(y_bin, prob[:, indice]))
            pr_auc = float(average_precision_score(y_bin, prob[:, indice]))
        linhas.append(
            {
                "classe": classe,
                "nome": NOMES_CLASSES.get(classe, classe),
                "suporte": int(positivo_real.sum()),
                "previstos": int(positivo_previsto.sum()),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "precisao": float(precisao),
                "revocacao": float(revocacao),
                "f1": float(f1),
                "especificidade": float(especificidade),
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )
    return pd.DataFrame(linhas)


def baseline_prioritaria(
    y_treino: Sequence[object],
    y_teste: Sequence[object],
    classes: Sequence[str] = CLASSES,
) -> dict[str, object]:
    """Baseline que prevê as proporções das classes vistas no treino."""
    treino = pd.Series(list(y_treino), dtype=object).astype(str)
    teste = np.asarray(list(y_teste), dtype=object).astype(str)
    prioridades = {classe: float((treino == classe).mean()) for classe in classes}
    prob = np.tile(
        np.asarray([prioridades[classe] for classe in classes], dtype=float),
        (len(teste), 1),
    )
    return {
        "prioridades": prioridades,
        "probabilidades": prob,
        "metricas": metricas(teste, prob, classes),
    }
