"""Matriz de entrada e linha de predição para o LightGBM.

Todas as 29 features são numéricas em escala 0–10; LightGBM não exige
padronização nem codificação. O alvo categórico fica em y e nunca entra em X.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from .dados import ALVO, PREDITORAS, validar


def matriz(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """X com as 29 preditoras na ordem do CSV e y com personality_type."""
    return base[PREDITORAS].copy(), base[ALVO].copy()


def montar_linha(dados: Mapping[str, object]) -> pd.DataFrame:
    """Monta e valida uma linha de features para predição interativa."""
    faltando = [coluna for coluna in PREDITORAS if coluna not in dados]
    if faltando:
        raise ValueError(f"Variáveis ausentes: {', '.join(faltando)}")
    linha = pd.DataFrame([{coluna: dados[coluna] for coluna in PREDITORAS}])
    for coluna in PREDITORAS:
        linha[coluna] = pd.to_numeric(linha[coluna], errors="coerce").astype("float64")
    validar(linha, exigir_alvo=False)
    return linha[PREDITORAS]
