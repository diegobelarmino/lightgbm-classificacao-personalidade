"""Figuras do relatório (backend Agg, sem depender de display)."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .avaliacao import matriz_confusao, metricas_por_classe
from .dados import ALVO, CLASSES, NOMES_CLASSES
from .perfil import balanceamento, eta_quadrado
from .perfil import medias_por_classe as tabela_medias_por_classe

AZUL = "#1f4e79"
VERMELHO = "#b3392e"
VERDE = "#2e7d4f"
CINZA = "#4d4d4d"
FUNDO = "#fbfbfb"

CORES_CLASSE = {
    "Ambivert": VERDE,
    "Extrovert": AZUL,
    "Introvert": VERMELHO,
}

NOMES_FEATURES = {
    "social_energy": "Energia social",
    "alone_time_preference": "Preferência por solidão",
    "talkativeness": "Tagarelice",
    "deep_reflection": "Reflexão profunda",
    "group_comfort": "Conforto em grupo",
    "party_liking": "Gosto por festas",
    "listening_skill": "Escuta ativa",
    "empathy": "Empatia",
    "creativity": "Criatividade",
    "organization": "Organização",
    "leadership": "Liderança",
    "risk_taking": "Apetite a risco",
    "public_speaking_comfort": "Falar em público",
    "curiosity": "Curiosidade",
    "routine_preference": "Preferência por rotina",
    "excitement_seeking": "Busca por emoção",
    "friendliness": "Simpatia",
    "emotional_stability": "Estabilidade emocional",
    "planning": "Planejamento",
    "spontaneity": "Espontaneidade",
    "adventurousness": "Espírito aventureiro",
    "reading_habit": "Hábito de leitura",
    "sports_interest": "Interesse por esportes",
    "online_social_usage": "Uso de redes sociais",
    "travel_desire": "Desejo de viajar",
    "gadget_usage": "Uso de gadgets",
    "work_style_collaborative": "Trabalho colaborativo",
    "decision_speed": "Velocidade de decisão",
    "stress_handling": "Lidar com estresse",
}


def _milhar(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _pct(valor: float) -> str:
    return f"{valor * 100:.1f}%".replace(".", ",")


def _fixo(valor: float, casas: int = 4) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _estilo() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": FUNDO,
            "axes.facecolor": FUNDO,
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": CINZA,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "xtick.color": CINZA,
            "ytick.color": CINZA,
            "text.color": CINZA,
            "grid.color": "#e6e6e6",
            "font.family": "DejaVu Sans",
            "figure.autolayout": True,
        }
    )


def _salvar(fig: plt.Figure, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destino


def balanceamento_classes(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    tabela = balanceamento(base)
    fig, eixo = plt.subplots(figsize=(7.2, 4.2))
    barras = eixo.bar(
        [NOMES_CLASSES[classe] for classe in tabela["classe"]],
        tabela["registros"],
        color=[CORES_CLASSE[classe] for classe in tabela["classe"]],
        width=0.55,
    )
    eixo.bar_label(
        barras,
        labels=[
            f"{_milhar(qtd)}\n({_pct(prop)})"
            for qtd, prop in zip(tabela["registros"], tabela["proporcao"], strict=True)
        ],
        padding=4,
        fontsize=9,
    )
    eixo.set_title("Distribuição das classes de personality_type")
    eixo.set_ylabel("Registros")
    eixo.set_ylim(0, tabela["registros"].max() * 1.25)
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def medias_por_classe(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    todas = tabela_medias_por_classe(base)
    topo = todas.head(15)
    valores = topo[CLASSES].to_numpy(dtype=float)
    fig, eixo = plt.subplots(figsize=(7.8, 6.4))
    imagem = eixo.imshow(valores, cmap="YlGnBu", vmin=0, vmax=10, aspect="auto")
    eixo.set_xticks(range(len(CLASSES)))
    eixo.set_xticklabels([NOMES_CLASSES[classe] for classe in CLASSES])
    eixo.set_yticks(range(len(topo.index)))
    eixo.set_yticklabels([NOMES_FEATURES.get(nome, nome) for nome in topo.index])
    for i in range(valores.shape[0]):
        for j in range(valores.shape[1]):
            cor = "white" if valores[i, j] > 6.2 else "#1b1b1b"
            eixo.text(
                j, i, _fixo(valores[i, j], 2), ha="center", va="center", color=cor, fontsize=9
            )
    eixo.set_title("Médias das 15 features com maior amplitude por classe (0–10)")
    barra = fig.colorbar(imagem, ax=eixo, fraction=0.046, pad=0.04)
    barra.set_label("Média na classe")
    return _salvar(fig, destino)


def distribuicoes_chave(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    especificacoes = [
        ("party_liking", "Gosto por festas"),
        ("alone_time_preference", "Preferência por solidão"),
        ("talkativeness", "Tagarelice"),
        ("social_energy", "Energia social"),
    ]
    fig, eixos = plt.subplots(2, 2, figsize=(12.6, 7.6))
    for eixo, (feature, titulo) in zip(eixos.ravel(), especificacoes, strict=True):
        for classe in CLASSES:
            valores = base.loc[base[ALVO] == classe, feature]
            eixo.hist(
                valores,
                bins=30,
                alpha=0.5,
                density=True,
                color=CORES_CLASSE[classe],
                label=NOMES_CLASSES[classe],
            )
        eixo.set_title(titulo)
        eixo.set_xlabel("Escore (0–10)")
        eixo.set_ylabel("Densidade")
        eixo.legend(frameon=False, fontsize=8)
        eixo.grid(axis="y", linestyle=":", alpha=0.5)
    fig.suptitle("Distribuições das features mais discriminativas por classe", fontweight="bold")
    return _salvar(fig, destino)


def importancia_eta_quadrado(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    serie = eta_quadrado(base).sort_values()
    fig, eixo = plt.subplots(figsize=(8.8, 8.4))
    cores = [AZUL if valor >= 0.2 else CINZA for valor in serie]
    barras = eixo.barh(
        [NOMES_FEATURES.get(nome, nome) for nome in serie.index],
        serie.to_numpy(),
        color=cores,
    )
    eixo.bar_label(barras, labels=[_fixo(valor, 3) for valor in serie], padding=2, fontsize=7)
    eixo.set_title("Eta² por feature: variância explicada pela classe")
    eixo.set_xlabel("Eta² (0 = sem sinal; 1 = separação perfeita)")
    eixo.set_xlim(0, 1.05)
    eixo.tick_params(axis="y", labelsize=8)
    eixo.grid(axis="x", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def matriz_de_confusao(y_real: np.ndarray, probabilidade: np.ndarray, destino: Path) -> Path:
    _estilo()
    valores = matriz_confusao(y_real, probabilidade, CLASSES)
    fig, eixo = plt.subplots(figsize=(6.6, 5.6))
    eixo.imshow(valores, cmap="Blues")
    nomes = [NOMES_CLASSES[classe] for classe in CLASSES]
    eixo.set_xticks(range(len(CLASSES)))
    eixo.set_yticks(range(len(CLASSES)))
    eixo.set_xticklabels(nomes)
    eixo.set_yticklabels(nomes)
    eixo.set_xlabel("Previsto")
    eixo.set_ylabel("Real")
    for i in range(len(CLASSES)):
        total = int(valores[i].sum())
        for j in range(len(CLASSES)):
            valor = int(valores[i, j])
            percentual = valor / total if total else 0.0
            eixo.text(
                j,
                i,
                f"{_milhar(valor)}\n({_pct(percentual)})",
                ha="center",
                va="center",
                fontsize=10,
                color="#1b1b1b" if valores[i, j] < valores.max() * 0.6 else "white",
            )
    eixo.set_title(f"Matriz de confusão (teste, n = {_milhar(len(y_real))})")
    return _salvar(fig, destino)


def curvas_roc_pr(
    y_real: np.ndarray,
    probabilidade: np.ndarray,
    destino: Path,
) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for indice, classe in enumerate(CLASSES):
        y_bin = (np.asarray(y_real, dtype=object).astype(str) == classe).astype(int)
        p = probabilidade[:, indice]
        cor = CORES_CLASSE[classe]
        fpr, tpr, _ = roc_curve(y_bin, p)
        auc = float(roc_auc_score(y_bin, p))
        eixos[0].plot(
            fpr, tpr, color=cor, linewidth=2, label=f"{NOMES_CLASSES[classe]} (AUC {auc:.4f})"
        )
        precisao, revocacao, _ = precision_recall_curve(y_bin, p)
        pr_auc = float(average_precision_score(y_bin, p))
        eixos[1].plot(
            revocacao,
            precisao,
            color=cor,
            linewidth=2,
            label=f"{NOMES_CLASSES[classe]} (PR-AUC {pr_auc:.4f})",
        )
    eixos[0].plot([0, 1], [0, 1], ":", color=CINZA, linewidth=1)
    eixos[0].set_title("Curvas ROC one-vs-rest")
    eixos[0].set_xlabel("Falsos positivos")
    eixos[0].set_ylabel("Verdadeiros positivos")
    eixos[1].set_title("Curvas precisão-revocação one-vs-rest")
    eixos[1].set_xlabel("Revocação")
    eixos[1].set_ylabel("Precisão")
    for eixo in eixos:
        eixo.grid(linestyle=":", alpha=0.6)
        eixo.legend(frameon=False, fontsize=8, loc="lower right")
    return _salvar(fig, destino)


def metricas_por_classe_grafico(
    y_real: np.ndarray,
    probabilidade: np.ndarray,
    destino: Path,
) -> Path:
    _estilo()
    tabela = metricas_por_classe(y_real, probabilidade, CLASSES)
    metricas = ["precisao", "revocacao", "f1"]
    rotulos = ["Precisão", "Revocação", "F1"]
    cores = [AZUL, VERDE, VERMELHO]
    x = np.arange(len(CLASSES))
    largura = 0.25
    fig, eixo = plt.subplots(figsize=(9.4, 4.6))
    minimo = float(tabela[metricas].min().min())
    base_eixo = max(0.0, math.floor((minimo - 0.015) * 100) / 100)
    for deslocamento, (coluna, rotulo, cor) in enumerate(
        zip(metricas, rotulos, cores, strict=True)
    ):
        valores = tabela[coluna].to_numpy(dtype=float)
        barras = eixo.bar(
            x + (deslocamento - 1) * largura,
            valores,
            width=largura,
            color=cor,
            label=rotulo,
        )
        eixo.bar_label(
            barras,
            labels=[_fixo(valor, 4) for valor in valores],
            padding=2,
            fontsize=7,
        )
    eixo.set_xticks(x)
    eixo.set_xticklabels([NOMES_CLASSES[classe] for classe in CLASSES])
    eixo.set_ylim(base_eixo, 1.002)
    eixo.set_ylabel("Valor")
    eixo.set_title("Precisão, revocação e F1 por classe no teste")
    eixo.legend(frameon=False, fontsize=8, ncols=3, loc="lower center")
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def importancias(
    nativa: pd.Series,
    permutacao: pd.DataFrame,
    destino: Path,
) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(15.2, 5.8))
    topo_nativa = nativa.head(15).sort_values()
    eixos[0].barh(
        [NOMES_FEATURES.get(nome, nome) for nome in topo_nativa.index],
        topo_nativa.to_numpy(),
        color=AZUL,
    )
    eixos[0].set_title("Importância nativa do LightGBM (gain, top 15)")
    eixos[0].set_xlabel("Importância normalizada (soma = 1)")
    eixos[0].tick_params(axis="y", labelsize=8)
    eixos[0].grid(axis="x", linestyle=":", alpha=0.6)

    topo_perm = permutacao.head(15).sort_values("macro_f1")
    cores = [VERMELHO if valor >= 0 else CINZA for valor in topo_perm["macro_f1"]]
    eixos[1].barh(
        [NOMES_FEATURES.get(nome, nome) for nome in topo_perm.index],
        topo_perm["macro_f1"],
        xerr=topo_perm["desvio"],
        color=cores,
        error_kw={"ecolor": CINZA, "capsize": 2, "lw": 0.8},
    )
    eixos[1].axvline(0, color=CINZA, linewidth=0.8)
    eixos[1].set_title("Importância por permutação (queda de F1 macro, top 15)")
    eixos[1].set_xlabel("Queda média no F1 macro ao permutar")
    eixos[1].tick_params(axis="y", labelsize=8)
    eixos[1].grid(axis="x", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def gerar_todas(
    base: pd.DataFrame,
    y_teste: np.ndarray,
    probabilidade: np.ndarray,
    importancia_nativa: pd.Series,
    permutacao: pd.DataFrame,
    pasta: Path,
) -> dict[str, Path]:
    """Gera as oito figuras do relatório."""
    pasta = Path(pasta)
    return {
        "balanceamento": balanceamento_classes(base, pasta / "01_balanceamento.png"),
        "medias": medias_por_classe(base, pasta / "02_medias_por_classe.png"),
        "distribuicoes": distribuicoes_chave(base, pasta / "03_distribuicoes_chave.png"),
        "eta": importancia_eta_quadrado(base, pasta / "04_eta_quadrado.png"),
        "matriz": matriz_de_confusao(y_teste, probabilidade, pasta / "05_matriz_confusao.png"),
        "curvas": curvas_roc_pr(y_teste, probabilidade, pasta / "06_curvas_roc_pr.png"),
        "metricas": metricas_por_classe_grafico(
            y_teste, probabilidade, pasta / "07_metricas_por_classe.png"
        ),
        "importancias": importancias(importancia_nativa, permutacao, pasta / "08_importancias.png"),
    }
