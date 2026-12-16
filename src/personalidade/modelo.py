"""LightGBM multiclasse: divisão, validação cruzada, treino, baselines e interpretação."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from .avaliacao import metricas
from .dados import ALVO, CLASSES, PREDITORAS
from .features import matriz

SEMENTE = 42
FRACAO_TESTE = 0.2
FOLDS = 5
N_ESTIMATORS = 300
NUM_LEAVES = (15, 31, 63)
TAXAS_APRENDIZADO = (0.05, 0.1)
MIN_CHILD_SAMPLES = (20, 50)
SUBAMOSTRA = 0.8
COLSAMPLE = 0.8
REG_LAMBDA = 1.0

PARAMETROS_PADRAO: dict[str, object] = {
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 20,
    "n_estimators": N_ESTIMATORS,
}


@dataclass(frozen=True)
class Resultado:
    """Modelo escolhido e suas métricas no conjunto de teste."""

    num_leaves: int
    learning_rate: float
    min_child_samples: int
    n_estimators: int
    subsample: float
    colsample_bytree: float
    reg_lambda: float
    acuracia: float
    acuracia_balanceada: float
    f1_macro: float
    f1_weighted: float
    precisao_macro: float
    revocacao_macro: float
    log_loss: float
    roc_auc_macro: float
    pr_auc_macro: float
    erros: int
    total: int


@dataclass(frozen=True)
class Busca:
    """Melhor combinação encontrada pela validação cruzada estratificada."""

    melhor_num_leaves: int
    melhor_learning_rate: float
    melhor_min_child_samples: int
    melhor_n_estimators: int
    f1_macro_cv: float
    desvio_f1_macro_cv: float
    tabela: pd.DataFrame

    @property
    def parametros(self) -> dict[str, object]:
        return {
            "num_leaves": self.melhor_num_leaves,
            "learning_rate": self.melhor_learning_rate,
            "min_child_samples": self.melhor_min_child_samples,
            "n_estimators": self.melhor_n_estimators,
        }


def grade_padrao() -> dict[str, list[object]]:
    """Grade da busca: 3 folhas × 2 taxas × 2 mínimos = 12 combinações."""
    return {
        "num_leaves": list(NUM_LEAVES),
        "learning_rate": list(TAXAS_APRENDIZADO),
        "min_child_samples": list(MIN_CHILD_SAMPLES),
    }


def criar_modelo(
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    min_child_samples: int = 20,
    n_estimators: int = N_ESTIMATORS,
    subsample: float = SUBAMOSTRA,
    colsample_bytree: float = COLSAMPLE,
    reg_lambda: float = REG_LAMBDA,
    semente: int = SEMENTE,
    n_jobs: int = 4,
) -> LGBMClassifier:
    """Cria o LGBMClassifier multiclasse (3 classes) com verbosidade desligada."""
    if num_leaves < 2:
        raise ValueError("num_leaves precisa ser pelo menos 2.")
    if not 0 < learning_rate <= 1:
        raise ValueError("learning_rate precisa estar entre 0 e 1.")
    if min_child_samples <= 0:
        raise ValueError("min_child_samples precisa ser positivo.")
    if n_estimators <= 0:
        raise ValueError("n_estimators precisa ser positivo.")
    if not 0 < subsample <= 1:
        raise ValueError("subsample precisa estar entre 0 e 1.")
    if not 0 < colsample_bytree <= 1:
        raise ValueError("colsample_bytree precisa estar entre 0 e 1.")
    if reg_lambda < 0:
        raise ValueError("reg_lambda não pode ser negativo.")
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError("n_jobs inválido.")
    return LGBMClassifier(
        objective="multiclass",
        num_class=len(CLASSES),
        n_estimators=int(n_estimators),
        learning_rate=float(learning_rate),
        num_leaves=int(num_leaves),
        min_child_samples=int(min_child_samples),
        subsample=float(subsample),
        subsample_freq=1,
        colsample_bytree=float(colsample_bytree),
        reg_lambda=float(reg_lambda),
        random_state=int(semente),
        n_jobs=int(n_jobs),
        verbosity=-1,
    )


def probabilidades(modelo: LGBMClassifier, X: pd.DataFrame) -> np.ndarray:
    """Probabilidades alinhadas à ordem canônica CLASSES."""
    prob = np.asarray(modelo.predict_proba(X), dtype=float)
    if prob.ndim != 2 or prob.shape[1] != len(CLASSES):
        raise ValueError(
            f"O modelo devolveu {prob.shape[1] if prob.ndim == 2 else '?'} colunas; "
            f"esperado {len(CLASSES)}."
        )
    classes_modelo = list(getattr(modelo, "classes_", CLASSES))
    if set(classes_modelo) != set(CLASSES):
        raise ValueError("As classes do modelo não batem com CLASSES.")
    ordem = [classes_modelo.index(classe) for classe in CLASSES]
    return prob[:, ordem]


def dividir(
    base: pd.DataFrame,
    fracao_teste: float = FRACAO_TESTE,
    semente: int = SEMENTE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split estratificado por personality_type (mantém as proporções das classes)."""
    if not 0 < fracao_teste < 1:
        raise ValueError("A fração de teste precisa estar entre 0 e 1.")
    treino, teste = train_test_split(
        base,
        test_size=fracao_teste,
        random_state=semente,
        stratify=base[ALVO],
    )
    return treino.sort_index(), teste.sort_index()


def validar_cruzado(
    base: pd.DataFrame,
    grade: dict[str, list[object]] | None = None,
    folds: int = FOLDS,
    iteracoes: int = N_ESTIMATORS,
    semente: int = SEMENTE,
    n_jobs: int = 4,
) -> Busca:
    """Validação cruzada estratificada otimizando F1 macro (3 classes)."""
    if folds < 2:
        raise ValueError("A validação cruzada precisa de pelo menos 2 folds.")
    grade_final = grade or grade_padrao()
    chaves = list(grade_final)
    combinacoes = list(product(*(grade_final[chave] for chave in chaves)))
    if not combinacoes:
        raise ValueError("A grade precisa de pelo menos uma combinação.")

    X, y = matriz(base)
    y_arr = y.to_numpy(dtype=object).astype(str)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=semente)
    linhas = []
    for valores in combinacoes:
        config = dict(zip(chaves, valores, strict=True))
        f1_macro: list[float] = []
        acuracias: list[float] = []
        log_losses: list[float] = []
        inicio = perf_counter()
        for treino_idx, validacao_idx in cv.split(X, y_arr):
            modelo = criar_modelo(
                num_leaves=int(config.get("num_leaves", PARAMETROS_PADRAO["num_leaves"])),
                learning_rate=float(
                    config.get("learning_rate", PARAMETROS_PADRAO["learning_rate"])
                ),
                min_child_samples=int(
                    config.get("min_child_samples", PARAMETROS_PADRAO["min_child_samples"])
                ),
                n_estimators=int(iteracoes),
                semente=semente,
                n_jobs=n_jobs,
            )
            modelo.fit(X.iloc[treino_idx], y.iloc[treino_idx])
            prob = probabilidades(modelo, X.iloc[validacao_idx])
            avaliacao = metricas(y_arr[validacao_idx], prob, CLASSES)
            f1_macro.append(avaliacao["f1_macro"])
            acuracias.append(avaliacao["acuracia"])
            log_losses.append(avaliacao["log_loss"])
        tempo_medio = (perf_counter() - inicio) / folds
        linhas.append(
            {
                "num_leaves": int(config.get("num_leaves", PARAMETROS_PADRAO["num_leaves"])),
                "learning_rate": float(
                    config.get("learning_rate", PARAMETROS_PADRAO["learning_rate"])
                ),
                "min_child_samples": int(
                    config.get("min_child_samples", PARAMETROS_PADRAO["min_child_samples"])
                ),
                "n_estimators": int(iteracoes),
                "f1_macro_cv": float(np.mean(f1_macro)),
                "desvio_macro": float(np.std(f1_macro)),
                "acuracia_cv": float(np.mean(acuracias)),
                "log_loss_cv": float(np.mean(log_losses)),
                "tempo_medio_s": float(tempo_medio),
            }
        )

    tabela = (
        pd.DataFrame(linhas)
        .sort_values(["f1_macro_cv", "log_loss_cv"], ascending=[False, True])
        .reset_index(drop=True)
    )
    tabela.insert(0, "posicao", np.arange(1, len(tabela) + 1))
    melhor = tabela.iloc[0]
    return Busca(
        melhor_num_leaves=int(melhor["num_leaves"]),
        melhor_learning_rate=float(melhor["learning_rate"]),
        melhor_min_child_samples=int(melhor["min_child_samples"]),
        melhor_n_estimators=int(iteracoes),
        f1_macro_cv=float(melhor["f1_macro_cv"]),
        desvio_f1_macro_cv=float(melhor["desvio_macro"]),
        tabela=tabela,
    )


def treinar_final(
    base: pd.DataFrame,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    min_child_samples: int = 20,
    n_estimators: int = N_ESTIMATORS,
    fracao_teste: float = FRACAO_TESTE,
    semente: int = SEMENTE,
    n_jobs: int = 4,
) -> tuple[LGBMClassifier, Resultado]:
    """Treina no conjunto de treino e avalia uma única vez no holdout."""
    treino, teste = dividir(base, fracao_teste=fracao_teste, semente=semente)
    X_treino, y_treino = matriz(treino)
    X_teste, y_teste = matriz(teste)
    modelo = criar_modelo(
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        min_child_samples=min_child_samples,
        n_estimators=n_estimators,
        semente=semente,
        n_jobs=n_jobs,
    )
    modelo.fit(X_treino, y_treino)
    prob = probabilidades(modelo, X_teste)
    avaliacao = metricas(y_teste.to_numpy(dtype=object).astype(str), prob, CLASSES)
    return modelo, Resultado(
        num_leaves=int(num_leaves),
        learning_rate=float(learning_rate),
        min_child_samples=int(min_child_samples),
        n_estimators=int(n_estimators),
        subsample=SUBAMOSTRA,
        colsample_bytree=COLSAMPLE,
        reg_lambda=REG_LAMBDA,
        acuracia=avaliacao["acuracia"],
        acuracia_balanceada=avaliacao["acuracia_balanceada"],
        f1_macro=avaliacao["f1_macro"],
        f1_weighted=avaliacao["f1_weighted"],
        precisao_macro=avaliacao["precisao_macro"],
        revocacao_macro=avaliacao["revocacao_macro"],
        log_loss=avaliacao["log_loss"],
        roc_auc_macro=avaliacao["roc_auc_macro"],
        pr_auc_macro=avaliacao["pr_auc_macro"],
        erros=int(avaliacao["erros"]),
        total=int(avaliacao["total"]),
    )


def baseline_logistica(
    treino: pd.DataFrame,
    teste: pd.DataFrame,
    semente: int = SEMENTE,
) -> dict[str, object]:
    """Baseline linear: regressão logística multinomial nas 29 features."""
    X_treino, y_treino = matriz(treino)
    X_teste, y_teste = matriz(teste)
    modelo = LogisticRegression(max_iter=3000, random_state=semente)
    modelo.fit(X_treino, y_treino)
    prob = np.asarray(modelo.predict_proba(X_teste), dtype=float)
    classes_modelo = list(modelo.classes_)
    ordem = [classes_modelo.index(classe) for classe in CLASSES]
    prob = prob[:, ordem]
    avaliacao = metricas(y_teste.to_numpy(dtype=object).astype(str), prob, CLASSES)
    return {"modelo": modelo, "probabilidades": prob, "metricas": avaliacao}


def importancia_lightgbm(modelo: LGBMClassifier) -> pd.Series:
    """Importância por ganho (gain) normalizada para somar 1."""
    booster = modelo.booster_
    valores = np.asarray(booster.feature_importance(importance_type="gain"), dtype=float)
    nomes = list(booster.feature_name())
    if len(nomes) != len(valores):
        nomes = list(PREDITORAS)
    total = valores.sum()
    if total > 0:
        valores = valores / total
    return pd.Series(valores, index=nomes, name="importancia").sort_values(ascending=False)


def importancia_permutacao(
    modelo: LGBMClassifier,
    X_teste: pd.DataFrame,
    y_teste: pd.Series | np.ndarray,
    n_repeats: int = 5,
    semente: int = SEMENTE,
) -> pd.DataFrame:
    """Queda de F1 macro ao permutar cada feature no teste."""
    if n_repeats <= 0:
        raise ValueError("n_repeats precisa ser positivo.")
    y = np.asarray(y_teste, dtype=object).astype(str)
    base_prob = probabilidades(modelo, X_teste)
    base_f1 = metricas(y, base_prob, CLASSES)["f1_macro"]
    rng = np.random.default_rng(semente)
    linhas = []
    for coluna in X_teste.columns:
        quedas = []
        for _ in range(n_repeats):
            X_perm = X_teste.copy()
            X_perm[coluna] = rng.permutation(X_teste[coluna].to_numpy())
            prob = probabilidades(modelo, X_perm)
            quedas.append(base_f1 - metricas(y, prob, CLASSES)["f1_macro"])
        linhas.append(
            {
                "variavel": coluna,
                "macro_f1": float(np.mean(quedas)),
                "desvio": float(np.std(quedas)),
            }
        )
    return pd.DataFrame(linhas).set_index("variavel").sort_values("macro_f1", ascending=False)
