"""Análise exploratória: classes, médias por classe, eta², dispersão e correlações."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dados import ALVO, CLASSES, NOMES_CLASSES, PREDITORAS


def balanceamento(base: pd.DataFrame) -> pd.DataFrame:
    """Contagem e proporção de cada classe na ordem de CLASSES."""
    total = len(base)
    linhas = [
        {
            "classe": classe,
            "nome": NOMES_CLASSES[classe],
            "registros": int((base[ALVO] == classe).sum()),
            "proporcao": float((base[ALVO] == classe).mean()),
        }
        for classe in CLASSES
    ]
    return pd.DataFrame(linhas).assign(proporcao=lambda t: t["registros"] / total)


def descritivas_gerais(base: pd.DataFrame) -> pd.DataFrame:
    """Mínimo, máximo, média e desvio de cada feature na base inteira."""
    tabela = base[PREDITORAS].agg(["min", "max", "mean", "std"]).T
    return tabela.rename(
        columns={"min": "minimo", "max": "maximo", "mean": "media", "std": "desvio_padrao"}
    )


def medias_por_classe(base: pd.DataFrame) -> pd.DataFrame:
    """Média de cada feature por classe, com amplitude e ordenação por sinal."""
    grupo = base.groupby(ALVO)[PREDITORAS].mean().reindex(CLASSES)
    tabela = grupo.T
    tabela.columns = CLASSES
    tabela["amplitude"] = tabela.max(axis=1) - tabela.min(axis=1)
    return tabela.sort_values("amplitude", ascending=False)


def eta_quadrado(base: pd.DataFrame) -> pd.Series:
    """Proporção da variância de cada feature explicada pela classe (eta²)."""
    valores = base[PREDITORAS].astype(float)
    grand = valores.mean()
    ss_total = ((valores - grand) ** 2).sum()
    contagens = base[ALVO].value_counts().reindex(CLASSES).fillna(0)
    medias = base.groupby(ALVO)[PREDITORAS].mean().reindex(CLASSES)
    ss_entre = ((medias - grand) ** 2).mul(contagens, axis=0).sum(axis=0)
    proporcao = np.divide(
        ss_entre.to_numpy(dtype=float),
        ss_total.to_numpy(dtype=float),
        out=np.zeros(len(ss_entre), dtype=float),
        where=ss_total.to_numpy(dtype=float) > 0,
    )
    resultado = pd.Series(proporcao, index=ss_total.index, dtype=float)
    return resultado.sort_values(ascending=False).rename("eta_quadrado")


def correlacoes_features(base: pd.DataFrame) -> pd.DataFrame:
    """Matriz de correlação de Pearson entre as 29 features."""
    return base[PREDITORAS].corr()


def pares_correlacionados(base: pd.DataFrame) -> pd.DataFrame:
    """Pares de features com maior correlação absoluta (triângulo superior)."""
    corr = correlacoes_features(base)
    mascara = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pares = corr.where(mascara).stack().dropna()
    tabela = (
        pares.rename("correlacao")
        .reset_index()
        .rename(columns={"level_0": "variavel_1", "level_1": "variavel_2"})
    )
    tabela["absoluta"] = tabela["correlacao"].abs()
    return (
        tabela.sort_values("absoluta", ascending=False)
        .drop(columns="absoluta")
        .reset_index(drop=True)
    )


def resumo_correlacoes(base: pd.DataFrame) -> dict[str, int | float]:
    """Contagens de pares fortemente correlacionados e o maior par."""
    pares = pares_correlacionados(base)
    absolutas = pares["correlacao"].abs()
    maior = pares.iloc[0]
    return {
        "pares": int(len(pares)),
        "pares_acima_0_5": int((absolutas > 0.5).sum()),
        "pares_acima_0_7": int((absolutas > 0.7).sum()),
        "maior_correlacao": float(abs(maior["correlacao"])),
        "maior_par": f"{maior['variavel_1']} × {maior['variavel_2']}",
    }
