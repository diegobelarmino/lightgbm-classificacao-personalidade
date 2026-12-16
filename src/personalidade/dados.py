"""Leitura e validação do dataset sintético de perfis de personalidade.

O CSV do Kaggle (`miadul/introvert-extrovert-and-ambivert-classification`) tem
20.000 registros, 29 features numéricas em escala 0–10 e a variável-alvo
`personality_type` com três classes: Ambivert, Extrovert e Introvert.
O arquivo original não é alterado: a leitura padroniza tipos e valida domínios.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ARQUIVO_PADRAO = "data/raw/personality.csv"
ALVO = "personality_type"

# Ordem alfabética: coincide com `classes_` do scikit-learn/LightGBM e evita
# qualquer desalinhamento entre colunas de probabilidade e rótulos.
CLASSES = ["Ambivert", "Extrovert", "Introvert"]
NOMES_CLASSES = {
    "Ambivert": "Ambivertido",
    "Extrovert": "Extrovertido",
    "Introvert": "Introvertido",
}

PREDITORAS = [
    "social_energy",
    "alone_time_preference",
    "talkativeness",
    "deep_reflection",
    "group_comfort",
    "party_liking",
    "listening_skill",
    "empathy",
    "creativity",
    "organization",
    "leadership",
    "risk_taking",
    "public_speaking_comfort",
    "curiosity",
    "routine_preference",
    "excitement_seeking",
    "friendliness",
    "emotional_stability",
    "planning",
    "spontaneity",
    "adventurousness",
    "reading_habit",
    "sports_interest",
    "online_social_usage",
    "travel_desire",
    "gadget_usage",
    "work_style_collaborative",
    "decision_speed",
    "stress_handling",
]

COLUNAS = PREDITORAS + [ALVO]


class ErroDeDados(ValueError):
    """A base não tem o formato esperado."""


def _verificar_colunas(base: pd.DataFrame, colunas: list[str]) -> None:
    faltando = [coluna for coluna in colunas if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")


def validar(base: pd.DataFrame, *, exigir_alvo: bool = True) -> None:
    """Falha cedo em nulo, tipo inválido, faixa fora de 0–10 ou classe desconhecida."""
    colunas = PREDITORAS + ([ALVO] if exigir_alvo else [])
    _verificar_colunas(base, colunas)
    if base.empty:
        raise ErroDeDados("A base está vazia.")
    if base[colunas].isna().any().any():
        nulos = base[colunas].isna().sum()
        detalhes = ", ".join(f"{coluna}={int(qtd)}" for coluna, qtd in nulos.items() if qtd)
        raise ErroDeDados(f"A base tem valores nulos ({detalhes}).")
    for coluna in PREDITORAS:
        if not pd.api.types.is_numeric_dtype(base[coluna]):
            raise ErroDeDados(f"'{coluna}' precisa ser numérica.")
        if not np.isfinite(base[coluna].to_numpy(dtype=float)).all():
            raise ErroDeDados(f"'{coluna}' contém valor não finito.")
        if not base[coluna].between(0, 10).all():
            raise ErroDeDados(f"'{coluna}' precisa estar entre 0 e 10.")
    if exigir_alvo:
        invalidas = set(base[ALVO].astype(str)) - set(CLASSES)
        if invalidas:
            exemplos = ", ".join(sorted(invalidas))
            raise ErroDeDados(f"'{ALVO}' tem classes desconhecidas: {exemplos}.")
        if base[ALVO].nunique() < 2:
            raise ErroDeDados("A base precisa de pelo menos duas classes.")
        if len(base) < 100:
            raise ErroDeDados("Base pequena demais para treinar e avaliar.")


def carregar(caminho: str | Path = ARQUIVO_PADRAO) -> pd.DataFrame:
    """Lê, padroniza e valida o CSV de personalidade."""
    origem = Path(caminho)
    if not origem.exists():
        raise ErroDeDados(f"Arquivo não encontrado: {origem}")

    base = pd.read_csv(origem)
    _verificar_colunas(base, COLUNAS)
    base = base[COLUNAS].copy()

    for coluna in PREDITORAS:
        base[coluna] = pd.to_numeric(base[coluna], errors="coerce").astype("float64")
    base[ALVO] = base[ALVO].astype("string").str.strip()
    base[ALVO] = base[ALVO].astype(object)

    validar(base)
    return base.reset_index(drop=True)


def resumo(base: pd.DataFrame) -> dict[str, object]:
    """Números básicos da base para terminal, relatório e JSON."""
    contagens = {classe: int((base[ALVO] == classe).sum()) for classe in CLASSES}
    total = len(base)
    return {
        "registros": int(total),
        "colunas": int(len(COLUNAS)),
        "preditores": int(len(PREDITORAS)),
        "classes": int(len(CLASSES)),
        "nulos": int(base[COLUNAS].isna().sum().sum()),
        "duplicados": int(base[COLUNAS].duplicated().sum()),
        "contagens": contagens,
        "taxas": {classe: float(quantidade / total) for classe, quantidade in contagens.items()},
    }


def faixas_gerais(base: pd.DataFrame) -> dict[str, float]:
    """Mínimo e máximo observados entre todas as features (escala 0–10)."""
    valores = base[PREDITORAS]
    return {
        "minimo": float(valores.min().min()),
        "maximo": float(valores.max().max()),
        "media": float(valores.to_numpy(dtype=float).mean()),
        "desvio_padrao": float(valores.to_numpy(dtype=float).std()),
    }
