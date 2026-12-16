"""Relatório completo do desafio de classificação de personalidade com LightGBM."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .avaliacao import (
    baseline_prioritaria,
    matriz_confusao,
    metricas,
    metricas_por_classe,
    prever_classes,
)
from .dados import (
    ALVO,
    ARQUIVO_PADRAO,
    CLASSES,
    NOMES_CLASSES,
    carregar,
    faixas_gerais,
    resumo,
)
from .features import matriz
from .graficos import NOMES_FEATURES, gerar_todas
from .modelo import (
    SEMENTE,
    Busca,
    Resultado,
    baseline_logistica,
    dividir,
    importancia_lightgbm,
    importancia_permutacao,
    probabilidades,
    treinar_final,
    validar_cruzado,
)
from .perfil import (
    balanceamento,
    eta_quadrado,
    medias_por_classe,
    pares_correlacionados,
    resumo_correlacoes,
)

CAMINHO_PADRAO = ARQUIVO_PADRAO


def _milhar(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _fixo(valor: float, casas: int = 4) -> str:
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "n/d"
    return f"{valor:.{casas}f}".replace(".", ",")


def _pct(valor: float, casas: int = 2) -> str:
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "n/d"
    return f"{valor * 100:.{casas}f}%".replace(".", ",")


def _pontos_percentuais(valor: float) -> str:
    return f"{valor * 100:.2f} pontos percentuais".replace(".", ",")


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def _caminho_relativo(caminho: Path, base: Path) -> str:
    return os.path.relpath(caminho.resolve(), base.resolve()).replace("\\", "/")


def _json_limpo(valor: object) -> object:
    if isinstance(valor, dict):
        return {str(chave): _json_limpo(item) for chave, item in valor.items()}
    if isinstance(valor, (list, tuple, np.ndarray)):
        return [_json_limpo(item) for item in valor]
    if isinstance(valor, (np.integer,)):
        return int(valor)
    if isinstance(valor, (np.floating, float)):
        return None if math.isnan(float(valor)) or math.isinf(float(valor)) else float(valor)
    if isinstance(valor, (np.bool_,)):
        return bool(valor)
    return valor


def _salvar_extras(
    pasta: Path,
    base: pd.DataFrame,
    busca: Busca,
    resultado: Resultado,
    metricas_teste: dict[str, float],
    por_classe: pd.DataFrame,
    piso: dict[str, object],
    logistica: dict[str, object],
    medias: pd.DataFrame,
    etas: pd.Series,
    correlacoes_resumo: dict[str, object],
    importancia_nativa: pd.Series,
    permutacao: pd.DataFrame,
    matriz_teste: np.ndarray,
    y_teste: pd.Series,
    probabilidade: np.ndarray,
) -> dict[str, Path]:
    pasta.mkdir(parents=True, exist_ok=True)
    caminho_busca = pasta / "busca_hiperparametros.csv"
    caminho_classe = pasta / "metricas_por_classe.csv"
    caminho_medias = pasta / "medias_por_classe.csv"
    caminho_etas = pasta / "etas_quadrado.csv"
    caminho_nativa = pasta / "importancias_lightgbm.csv"
    caminho_perm = pasta / "importancias_permutacao.csv"
    caminho_pred = pasta / "predicoes_teste.csv"
    caminho_json = pasta / "metricas.json"

    busca.tabela.to_csv(caminho_busca, index=False)
    por_classe.to_csv(caminho_classe, index=False)
    medias.to_csv(caminho_medias)
    etas.to_csv(caminho_etas, header=True)
    importancia_nativa.rename("importancia").to_csv(caminho_nativa, header=True)
    permutacao.to_csv(caminho_perm)

    previsto = prever_classes(probabilidade, CLASSES)
    predicoes = {
        "classe_real": y_teste.to_numpy(dtype=object).astype(str),
        "classe_prevista": previsto,
    }
    for indice, classe in enumerate(CLASSES):
        predicoes[f"prob_{classe}"] = probabilidade[:, indice]
    pd.DataFrame(predicoes).to_csv(caminho_pred, index=False)

    conteudo = {
        "dados": {
            "arquivo": ARQUIVO_PADRAO,
            "resumo": resumo(base),
            "faixas": faixas_gerais(base),
            "correlacoes": correlacoes_resumo,
            "medias_por_classe": medias.round(4)
            .reset_index(names="variavel")
            .to_dict(orient="records"),
            "etas_quadrado": etas.round(6).to_dict(),
        },
        "modelo": {
            "algoritmo": "LGBMClassifier",
            "objective": "multiclass",
            "resultado": asdict(resultado),
            "busca_cv": {
                "parametros_vencedores": busca.parametros,
                "f1_macro_cv": busca.f1_macro_cv,
                "desvio_f1_macro_cv": busca.desvio_f1_macro_cv,
                "candidatos_avaliados": len(busca.tabela),
                "folds": 5,
                "semente": SEMENTE,
            },
        },
        "avaliacao_teste": {
            "metricas": metricas_teste,
            "metricas_por_classe": por_classe.to_dict(orient="records"),
            "matriz_confusao": matriz_teste.tolist(),
            "baseline_prioritaria": {
                "prioridades": piso["prioridades"],
                "metricas": piso["metricas"],
            },
            "baseline_logistica": {
                "metricas": logistica["metricas"],
            },
        },
        "importancias": {
            "lightgbm_gain": importancia_nativa.to_dict(),
            "permutacao": permutacao.reset_index().to_dict(orient="records"),
        },
        "nota": (
            "Dataset sintético de 20.000 perfis (médias específicas por classe + ruído "
            "normal). Acertos altos refletem a separação artificial das classes e não "
            "validam inferência de personalidade em pessoas reais. O limiar de decisão é "
            "argmax das probabilidades."
        ),
    }
    caminho_json.write_text(
        json.dumps(_json_limpo(conteudo), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return {
        "busca": caminho_busca,
        "por_classe": caminho_classe,
        "medias": caminho_medias,
        "etas": caminho_etas,
        "nativa": caminho_nativa,
        "permutacao": caminho_perm,
        "predicoes": caminho_pred,
        "metricas": caminho_json,
    }


def gerar_relatorio(
    destino: str | Path = "reports/relatorio.md",
    pasta_figuras: str | Path | None = "reports/figuras",
    dados: str | Path = CAMINHO_PADRAO,
    grade: dict[str, list[object]] | None = None,
    folds: int = 5,
    iteracoes: int = 300,
    n_repeats: int = 5,
    figuras: bool = True,
    salvar_extras: bool = True,
    n_jobs: int = 4,
) -> Path:
    """Treina, avalia e grava o relatório Markdown e os artefatos."""
    destino = Path(destino)
    base = carregar(dados)
    info = resumo(base)
    faixas = faixas_gerais(base)
    bal = balanceamento(base)
    medias = medias_por_classe(base)
    etas = eta_quadrado(base)
    corr_resumo = resumo_correlacoes(base)
    top_pares = pares_correlacionados(base).head(5)

    busca = validar_cruzado(
        base,
        grade=grade,
        folds=folds,
        iteracoes=iteracoes,
        semente=SEMENTE,
        n_jobs=n_jobs,
    )
    modelo, resultado = treinar_final(
        base,
        num_leaves=busca.melhor_num_leaves,
        learning_rate=busca.melhor_learning_rate,
        min_child_samples=busca.melhor_min_child_samples,
        n_estimators=busca.melhor_n_estimators,
        semente=SEMENTE,
        n_jobs=n_jobs,
    )

    treino, teste = dividir(base)
    X_teste, y_teste = matriz(teste)
    probabilidade = probabilidades(modelo, X_teste)
    y_array = y_teste.to_numpy(dtype=object).astype(str)
    metricas_teste = metricas(y_array, probabilidade, CLASSES)
    por_classe = metricas_por_classe(y_array, probabilidade, CLASSES)
    matriz_teste = matriz_confusao(y_array, probabilidade, CLASSES)
    piso = baseline_prioritaria(treino[ALVO], teste[ALVO], CLASSES)
    logistica = baseline_logistica(treino, teste, SEMENTE)
    importancia_nativa = importancia_lightgbm(modelo)
    permutacao = importancia_permutacao(
        modelo, X_teste, y_teste, n_repeats=n_repeats, semente=SEMENTE
    )

    figuras_salvas: dict[str, Path] = {}
    if figuras and pasta_figuras is not None:
        figuras_salvas = gerar_todas(
            base=base,
            y_teste=y_array,
            probabilidade=probabilidade,
            importancia_nativa=importancia_nativa,
            permutacao=permutacao,
            pasta=Path(pasta_figuras),
        )

    extras: dict[str, Path] = {}
    if salvar_extras:
        extras = _salvar_extras(
            destino.parent,
            base=base,
            busca=busca,
            resultado=resultado,
            metricas_teste=metricas_teste,
            por_classe=por_classe,
            piso=piso,
            logistica=logistica,
            medias=medias,
            etas=etas,
            correlacoes_resumo=corr_resumo,
            importancia_nativa=importancia_nativa,
            permutacao=permutacao,
            matriz_teste=matriz_teste,
            y_teste=y_teste,
            probabilidade=probabilidade,
        )

    metricas_logistica = logistica["metricas"]
    metricas_piso = piso["metricas"]
    diff_f1 = resultado.f1_macro - float(metricas_logistica["f1_macro"])
    diff_acuracia = resultado.acuracia - float(metricas_logistica["acuracia"])
    if abs(diff_f1) < 0.001:
        comparativo_f1 = (
            "empata tecnicamente com a regressão logística "
            f"(diferença de {_fixo(abs(diff_f1), 4)} em F1 macro)"
        )
    elif diff_f1 > 0:
        comparativo_f1 = f"supera a regressão logística em {_fixo(diff_f1, 4)} de F1 macro"
    else:
        comparativo_f1 = f"fica {_fixo(abs(diff_f1), 4)} abaixo da regressão logística em F1 macro"
    if abs(diff_acuracia) < 0.001:
        comparativo_acuracia = (
            f"empata em acurácia (diferença de {_pontos_percentuais(diff_acuracia)})"
        )
    elif diff_acuracia > 0:
        comparativo_acuracia = (
            f"supera a regressão logística em {_pontos_percentuais(diff_acuracia)} de acurácia"
        )
    else:
        diferenca = _pontos_percentuais(abs(diff_acuracia))
        comparativo_acuracia = f"fica {diferenca} abaixo da regressão logística em acurácia"

    top_eta = ", ".join(
        f"`{nome}` ({_fixo(float(valor), 3)})" for nome, valor in etas.head(3).items()
    )
    noise = etas.tail(3)
    ruido_txt = ", ".join(f"`{nome}` ({_fixo(float(valor), 4)})" for nome, valor in noise.items())
    top_imp = ", ".join(f"`{nome}`" for nome in importancia_nativa.head(4).index)

    partes: list[str] = []
    adicionar = partes.append

    adicionar("# Classificação de perfis de personalidade com LightGBM\n")
    adicionar(
        "Modelo de classificação **multiclasse** com `LGBMClassifier` para prever "
        "`personality_type` em três classes — **Ambivert**, **Extrovert** e **Introvert** — "
        "a partir do dataset sintético "
        "[Introvert, Extrovert & Ambivert Classification]"
        "(https://www.kaggle.com/datasets/miadul/introvert-extrovert-and-ambivert-classification) "
        "(Kaggle, `miadul`, licença Apache 2.0): 20.000 registros e 29 features numéricas em "
        "escala 0–10. Desafio de ensemble da jornada de IA da [Rocketseat]"
        "(https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-ensemble-light-gbm"
        "?module_slug=desafio-light-gbm). Todas as features foram mantidas.\n"
    )

    # ------------------------------------------------------------- Resumo
    adicionar("## Resumo executivo\n")
    adicionar(
        _tabela(
            ["Item", "Resultado"],
            [
                [
                    "Base",
                    f"{_milhar(info['registros'])} registros "
                    f"({_milhar(len(treino))} treino / {_milhar(len(teste))} teste), "
                    f"{info['preditores']} preditoras e {info['classes']} classes",
                ],
                [
                    "Classes",
                    "; ".join(
                        f"{linha['nome']} ({linha['classe']}): "
                        f"{_milhar(linha['registros'])} ({_pct(linha['proporcao'])})"
                        for _, linha in bal.iterrows()
                    ),
                ],
                [
                    "Features",
                    f"29 numéricas entre {_fixo(faixas['minimo'], 2)} e "
                    f"{_fixo(faixas['maximo'], 2)}; sem nulos e sem duplicatas; "
                    "todas mantidas",
                ],
                [
                    "LightGBM escolhido",
                    f"objective multiclass, {len(CLASSES)} classes; {resultado.n_estimators} "
                    f"árvores; num_leaves {resultado.num_leaves}; learning_rate "
                    f"{_fixo(resultado.learning_rate, 2)}; min_child_samples "
                    f"{resultado.min_child_samples}; subsample {_fixo(resultado.subsample, 2)}; "
                    f"colsample_bytree {_fixo(resultado.colsample_bytree, 2)}; reg_lambda "
                    f"{_fixo(resultado.reg_lambda, 2)}",
                ],
                [
                    "F1 macro (validação cruzada 5-fold)",
                    f"{_fixo(busca.f1_macro_cv)} ± {_fixo(busca.desvio_f1_macro_cv)}",
                ],
                ["F1 macro (teste)", f"**{_fixo(resultado.f1_macro)}**"],
                ["F1 ponderado (teste)", _fixo(resultado.f1_weighted)],
                [
                    "Acurácia / acurácia balanceada (teste)",
                    f"**{_pct(resultado.acuracia)}** / {_pct(resultado.acuracia_balanceada)}",
                ],
                [
                    "Precisão / revocação macro (teste)",
                    f"{_pct(resultado.precisao_macro)} / {_pct(resultado.revocacao_macro)}",
                ],
                ["Log loss (teste)", _fixo(resultado.log_loss)],
                [
                    "ROC-AUC macro / PR-AUC macro (teste)",
                    f"**{_fixo(resultado.roc_auc_macro, 5)}** / {_fixo(resultado.pr_auc_macro, 5)}",
                ],
                [
                    "Erros no teste",
                    f"{resultado.erros} de {_milhar(resultado.total)} "
                    f"({_pct(resultado.erros / resultado.total)})",
                ],
                [
                    "Baseline: prior das classes",
                    f"acurácia {_pct(metricas_piso['acuracia'])}; F1 macro "
                    f"{_fixo(metricas_piso['f1_macro'])}",
                ],
                [
                    "Baseline: regressão logística",
                    f"acurácia {_pct(metricas_logistica['acuracia'])}; F1 macro "
                    f"{_fixo(metricas_logistica['f1_macro'])}; log loss "
                    f"{_fixo(metricas_logistica['log_loss'])}",
                ],
            ],
        )
    )
    adicionar("")
    adicionar(
        "> **Achado que muda a leitura:** o dataset é sintético (20.000 linhas geradas em "
        "NumPy com médias específicas por classe e ruído normal) e as três classes são "
        "quase linearmente separáveis. Uma **regressão logística** simples já atinge "
        f"{_pct(metricas_logistica['acuracia'])} de acurácia e F1 macro "
        f"{_fixo(metricas_logistica['f1_macro'])}; o LightGBM atinge "
        f"{_pct(resultado.acuracia)} e {_fixo(resultado.f1_macro)} — {comparativo_acuracia} "
        f"e {comparativo_f1}. A diferença é marginal: {resultado.erros} erros contra "
        f"{int(metricas_logistica['erros'])} da regressão logística em "
        f"{_milhar(resultado.total)} registros, típica de um teto de Bayes sintético. "
        "O sinal está "
        f"concentrado em poucas features (eta²: {top_eta}); as features mais fracas — "
        f"{ruido_txt} — são ruído puro. Além disso, {corr_resumo['pares_acima_0_5']} dos "
        f"{corr_resumo['pares']} pares de features têm correlação |r| > 0,5, então boa parte "
        "das 29 colunas é redundante. O resultado excelente demonstra o pipeline, **não** "
        "que personalidade humana possa ser inferida dessas variáveis.\n"
    )

    # -------------------------------------------------------- Dados e qualidade
    adicionar("## 1. Dados e qualidade\n")
    adicionar(
        _tabela(
            ["Item", "Valor"],
            [
                ["Arquivo", f"`{ARQUIVO_PADRAO}`"],
                [
                    "Fonte",
                    "Kaggle, `miadul/introvert-extrovert-and-ambivert-classification` (Apache 2.0)",
                ],
                ["Dimensões", f"{_milhar(info['registros'])} × {info['colunas']} colunas"],
                [
                    "Colunas",
                    f"{info['preditores']} features numéricas + 1 alvo (`personality_type`)",
                ],
                ["Valores ausentes", _milhar(info["nulos"])],
                ["Duplicatas", _milhar(info["duplicados"])],
                [
                    "Faixa observada",
                    f"mínimo {_fixo(faixas['minimo'], 2)}; máximo "
                    f"{_fixo(faixas['maximo'], 2)}; média {_fixo(faixas['media'], 2)}; "
                    f"desvio {_fixo(faixas['desvio_padrao'], 2)}",
                ],
                [
                    "Classe alvo",
                    "Ambivert, Extrovert, Introvert (3 classes; distribuição quase uniforme)",
                ],
                [
                    "Origem sintética",
                    "gerado em Python/NumPy com médias específicas por classe e ruído "
                    "normal; não representa pessoas reais",
                ],
            ],
        )
    )
    adicionar("")
    adicionar(
        "Não há valores ausentes, duplicatas nem escores fora de 0–10; todas as features "
        "já são numéricas e não exigem limpeza, imputação ou remoção de outliers. Nenhuma "
        "coluna foi descartada. Por serem sintéticas, as features não têm validade "
        "psicométrica e servem apenas para o exercício de classificação.\n"
    )

    # ------------------------------------------------------------- EDA
    adicionar("## 2. Análise exploratória\n")
    adicionar("### 2.1 Balanceamento\n")
    adicionar(
        _tabela(
            ["Classe", "Nome em português", "Registros", "Proporção"],
            [
                [
                    str(linha["classe"]),
                    str(linha["nome"]),
                    _milhar(linha["registros"]),
                    _pct(linha["proporcao"]),
                ]
                for _, linha in bal.iterrows()
            ],
        )
    )
    adicionar("")
    adicionar(
        "As três classes estão bem balanceadas (32,9%–34,3%). Isso torna acurácia uma "
        "métrica menos enganosa que em problemas desbalanceados, mas ainda reportamos F1 "
        "macro, log loss e métricas por classe. A figura "
        "`figuras/01_balanceamento.png` mostra a distribuição.\n"
    )

    adicionar("### 2.2 Médias por classe: onde está o sinal\n")
    linhas_medias = []
    for nome, linha in medias.head(15).iterrows():
        linhas_medias.append(
            [
                NOMES_FEATURES.get(str(nome), str(nome)),
                *[_fixo(float(linha[classe]), 2) for classe in CLASSES],
                _fixo(float(linha["amplitude"]), 2),
            ]
        )
    adicionar(
        _tabela(
            ["Feature", *[NOMES_CLASSES[classe] for classe in CLASSES], "Amplitude"],
            linhas_medias,
        )
    )
    adicionar("")
    adicionar(
        "A tabela mostra o desenho sintético: o Extrovertido pontua mais alto em "
        "`party_liking`, `talkativeness`, `public_speaking_comfort`, `social_energy` e "
        "`excitement_seeking`; o Introvertido pontua mais alto em "
        "`alone_time_preference`, `deep_reflection`, `reading_habit` e "
        "`routine_preference`; o Ambivertido fica no meio ou próximo de um dos polos em "
        "cada família de features. `party_liking` é a variável de maior amplitude "
        f"({_fixo(float(medias.loc['party_liking', 'amplitude']), 2)} pontos entre as "
        "médias). A figura `figuras/02_medias_por_classe.png` resume as 15 maiores "
        "amplitudes e `reports/medias_por_classe.csv` traz todas as 29. A figura "
        "`figuras/03_distribuicoes_chave.png` mostra as distribuições das features mais "
        "discriminativas.\n"
    )
    adicionar("### 2.3 Eta²: variância explicada pela classe\n")
    linhas_etas = [
        [NOMES_FEATURES.get(str(nome), str(nome)), _fixo(float(valor), 4)]
        for nome, valor in etas.head(12).items()
    ]
    adicionar(_tabela(["Feature", "Eta²"], linhas_etas))
    adicionar("")
    adicionar(
        "Eta² mede a fração da variância de cada feature explicada pelas classes. As "
        f"maiores são {top_eta}; no outro extremo, {ruido_txt} — praticamente zero. Em "
        "outras palavras, seis features (`creativity`, `emotional_stability`, "
        "`stress_handling`, `curiosity`, `empathy` e, em menor grau, `listening_skill`) "
        "carregam pouco ou nenhum sinal e foram mantidas apenas porque o enunciado pede "
        "todas as informações disponíveis. A figura `figuras/04_eta_quadrado.png` e "
        "`reports/etas_quadrado.csv` apresentam as 29.\n"
    )
    adicionar("### 2.4 Correlações e redundância\n")
    adicionar(
        f"Dos {corr_resumo['pares']} pares possíveis de features, "
        f"**{corr_resumo['pares_acima_0_5']}** têm |r| > 0,5 e "
        f"**{corr_resumo['pares_acima_0_7']}** têm |r| > 0,7; a maior correlação absoluta é "
        f"{_fixo(float(corr_resumo['maior_correlacao']), 3)} entre "
        f"`{str(corr_resumo['maior_par']).split(' × ')[0]}` e "
        f"`{str(corr_resumo['maior_par']).split(' × ')[1]}`. Os cinco pares mais "
        "correlacionados são:\n"
    )
    linhas_pares = [
        [
            NOMES_FEATURES.get(str(linha["variavel_1"]), str(linha["variavel_1"])),
            NOMES_FEATURES.get(str(linha["variavel_2"]), str(linha["variavel_2"])),
            _fixo(float(linha["correlacao"]), 3),
        ]
        for _, linha in top_pares.iterrows()
    ]
    adicionar(_tabela(["Feature 1", "Feature 2", "Correlação"], linhas_pares))
    adicionar("")
    adicionar(
        "As correlações altas formam blocos coerentes: um bloco de sociabilidade "
        "(`social_energy`, `talkativeness`, `party_liking`, `public_speaking_comfort`, "
        "`excitement_seeking`, `group_comfort`, `leadership`), um bloco de introspecção/"
        "rotina (`alone_time_preference`, `deep_reflection`, `reading_habit`, "
        "`routine_preference`) e um bloco de planejamento/organização. Como as features "
        "são médias de classe deslocadas com o mesmo ruído, várias delas são formas "
        "diferentes de medir o mesmo fator latente — o que explica a redundância e a "
        "facilidade do problema.\n"
    )

    # -------------------------------------------------------- Metodologia
    adicionar("## 3. Preparação e metodologia\n")
    adicionar(
        "\n".join(
            [
                "- **Features:** as 29 variáveis numéricas do enunciado, na escala 0–10. "
                "Nenhuma foi descartada ou transformada; LightGBM não exige padronização.",
                "- **Modelo:** `LGBMClassifier` com `objective='multiclass'` e "
                "`num_class=3`; probabilidades via softmax e decisão por **argmax** "
                "(não há limiar binário).",
                "- **Divisão:** holdout estratificado 80% treino / 20% teste "
                "(`random_state=42`), preservando as proporções de 33% por classe.",
                "- **Validação cruzada:** `StratifiedKFold(5)` dentro do treino; a busca "
                "otimiza **F1 macro** e desempata por log loss.",
                "- **Grade:** 12 combinações: `num_leaves` ∈ {15, 31, 63} × "
                "`learning_rate` ∈ {0,05, 0,10} × `min_child_samples` ∈ {20, 50}; "
                "300 árvores fixas, `subsample=0,8` (`subsample_freq=1`), "
                "`colsample_bytree=0,8`, `reg_lambda=1,0`, semente 42, 4 threads.",
                "- **Avaliação final:** uma única passada no teste; acurácia, acurácia "
                "balanceada, F1 macro/ponderado, precisão/revocação macro, log loss, "
                "ROC-AUC/PR-AUC one-vs-rest macro, matriz de confusão e métricas por classe.",
                "- **Baselines:** (a) prever a distribuição prévia das classes do treino; "
                "(b) `LogisticRegression` multinomial nas mesmas 29 features.",
                "- **Interpretabilidade:** importância de ganho nativa do LightGBM e "
                "importância por permutação no teste (queda de F1 macro ao embaralhar cada "
                "feature).",
                "- **Sem balanceamento artificial:** as classes já são equilibradas; não há "
                "SMOTE, pesos de classe nem reamostragem.",
            ]
        )
        + "\n"
    )

    # ---------------------------------------------- Seleção CV
    adicionar("## 4. Seleção do modelo (validação cruzada)\n")
    linhas_grade = []
    for _, linha in busca.tabela.iterrows():
        linhas_grade.append(
            [
                str(int(linha["posicao"])),
                str(int(linha["num_leaves"])),
                _fixo(float(linha["learning_rate"]), 2),
                str(int(linha["min_child_samples"])),
                str(int(linha["n_estimators"])),
                _fixo(float(linha["f1_macro_cv"])),
                _fixo(float(linha["desvio_macro"])),
                _pct(float(linha["acuracia_cv"])),
                _fixo(float(linha["log_loss_cv"])),
                _fixo(float(linha["tempo_medio_s"]), 2),
            ]
        )
    adicionar(
        _tabela(
            [
                "Posição",
                "Folhas",
                "Learning rate",
                "Mín. por folha",
                "Árvores",
                "F1 macro CV",
                "Desvio",
                "Acurácia CV",
                "Log loss CV",
                "Tempo médio (s)",
            ],
            linhas_grade,
        )
    )
    adicionar("")
    adicionar(
        f"Melhor combinação: `num_leaves={busca.melhor_num_leaves}`, "
        f"`learning_rate={_fixo(busca.melhor_learning_rate, 2)}`, "
        f"`min_child_samples={busca.melhor_min_child_samples}`, "
        f"{busca.melhor_n_estimators} árvores. F1 macro de validação cruzada: "
        f"**{_fixo(busca.f1_macro_cv)} ± {_fixo(busca.desvio_f1_macro_cv)}** "
        f"({len(busca.tabela)} candidatos em 5 folds; tabela completa em "
        "`reports/busca_hiperparametros.csv`).\n"
    )
    adicionar(
        "Todas as 12 combinações ficam próximas do teto (diferenças de poucos centésimos "
        "de ponto percentual), porque a fronteira entre as classes é simples e gerada com "
        "ruído normal pequeno. A busca escolhe uma configuração reprodutível; não há "
        "evidência de que uma sintonia fina adicional mude a conclusão. O tempo de treino "
        "por fold é de poucos segundos em CPU, então a grade de 12 combinações × 5 folds "
        "(60 ajustes) é viável e reprodutível.\n"
    )

    # ---------------------------------------------- Avaliação final
    adicionar("## 5. Avaliação final no conjunto de teste\n")
    linhas_metricas = [
        [
            "Acurácia",
            _pct(resultado.acuracia),
            _pct(metricas_piso["acuracia"]),
            _pct(metricas_logistica["acuracia"]),
        ],
        [
            "Acurácia balanceada",
            _pct(resultado.acuracia_balanceada),
            _pct(metricas_piso["acuracia_balanceada"]),
            _pct(metricas_logistica["acuracia_balanceada"]),
        ],
        [
            "F1 macro",
            _fixo(resultado.f1_macro),
            _fixo(metricas_piso["f1_macro"]),
            _fixo(metricas_logistica["f1_macro"]),
        ],
        [
            "F1 ponderado",
            _fixo(resultado.f1_weighted),
            _fixo(metricas_piso["f1_weighted"]),
            _fixo(metricas_logistica["f1_weighted"]),
        ],
        [
            "Precisão macro",
            _pct(resultado.precisao_macro),
            _pct(metricas_piso["precisao_macro"]),
            _pct(metricas_logistica["precisao_macro"]),
        ],
        [
            "Revocação macro",
            _pct(resultado.revocacao_macro),
            _pct(metricas_piso["revocacao_macro"]),
            _pct(metricas_logistica["revocacao_macro"]),
        ],
        [
            "Log loss",
            _fixo(resultado.log_loss),
            _fixo(metricas_piso["log_loss"]),
            _fixo(metricas_logistica["log_loss"]),
        ],
        [
            "ROC-AUC macro (one-vs-rest)",
            _fixo(resultado.roc_auc_macro, 5),
            _fixo(metricas_piso["roc_auc_macro"], 5),
            _fixo(metricas_logistica["roc_auc_macro"], 5),
        ],
        [
            "PR-AUC macro (one-vs-rest)",
            _fixo(resultado.pr_auc_macro, 5),
            _fixo(metricas_piso["pr_auc_macro"], 5),
            _fixo(metricas_logistica["pr_auc_macro"], 5),
        ],
        [
            "Erros",
            f"{resultado.erros} / {_milhar(resultado.total)}",
            f"{int(metricas_piso['erros'])} / {_milhar(metricas_piso['total'])}",
            f"{int(metricas_logistica['erros'])} / {_milhar(metricas_logistica['total'])}",
        ],
    ]
    adicionar(
        _tabela(
            ["Métrica", "LightGBM (teste)", "Baseline: prior", "Baseline: regressão logística"],
            linhas_metricas,
        )
    )
    adicionar("")
    linhas_classe = [
        [
            str(linha["nome"]),
            _milhar(linha["suporte"]),
            _milhar(linha["previstos"]),
            _milhar(linha["tp"]),
            _milhar(linha["fp"]),
            _milhar(linha["fn"]),
            _milhar(linha["tn"]),
            _pct(linha["precisao"]),
            _pct(linha["revocacao"]),
            _fixo(linha["f1"]),
            _pct(linha["especificidade"]),
            _fixo(linha["roc_auc"], 5),
            _fixo(linha["pr_auc"], 5),
        ]
        for _, linha in por_classe.iterrows()
    ]
    adicionar(
        _tabela(
            [
                "Classe",
                "Suporte",
                "Previstos",
                "TP",
                "FP",
                "FN",
                "TN",
                "Precisão",
                "Revocação",
                "F1",
                "Especificidade",
                "ROC-AUC",
                "PR-AUC",
            ],
            linhas_classe,
        )
    )
    adicionar("")
    adicionar(
        f"No teste de {_milhar(resultado.total)} registros, o LightGBM erra apenas "
        f"{resultado.erros} ({_pct(resultado.erros / resultado.total)}) e obtém acurácia "
        f"{_pct(resultado.acuracia)} e F1 macro {_fixo(resultado.f1_macro)}. O baseline "
        f"de prior acerta {_pct(metricas_piso['acuracia'])} (sempre a classe majoritária) e "
        f"tem F1 macro {_fixo(metricas_piso['f1_macro'])}; a regressão logística chega a "
        f"{_pct(metricas_logistica['acuracia'])} e F1 macro "
        f"{_fixo(metricas_logistica['f1_macro'])}. O LightGBM {comparativo_acuracia} e "
        f"{comparativo_f1}. A matriz de confusão está em "
        "`figuras/05_matriz_confusao.png`; curvas ROC/PR one-vs-rest em "
        "`figuras/06_curvas_roc_pr.png`; precisão/revocação/F1 por classe em "
        "`figuras/07_metricas_por_classe.png`.\n"
    )
    adicionar(
        "A acurácia balanceada é idêntica à acurácia dentro do arredondamento porque as "
        "classes são equilibradas e o modelo não favorece uma classe majoritária. O log "
        "loss muito baixo indica probabilidades quase saturadas em 0/1 — reflexo de uma "
        "fronteira sintética muito bem separada, não de calibração validada em dados "
        "reais. Os raros erros ficam na região de sobreposição das normais, como mostram "
        "as distribuições da figura 03.\n"
    )

    # ---------------------------------------------- Interpretação
    adicionar("## 6. Interpretação do modelo\n")
    adicionar("### 6.1 Importância das features\n")
    linhas_nativa = [
        [NOMES_FEATURES.get(str(nome), str(nome)), _fixo(float(valor), 4)]
        for nome, valor in importancia_nativa.head(15).items()
    ]
    adicionar(_tabela(["Feature", "Importância nativa (gain, normalizada)"], linhas_nativa))
    adicionar("")
    linhas_perm = [
        [
            NOMES_FEATURES.get(str(nome), str(nome)),
            _fixo(float(linha["macro_f1"]), 5),
            _fixo(float(linha["desvio"]), 5),
        ]
        for nome, linha in permutacao.head(15).iterrows()
    ]
    adicionar(_tabela(["Feature", "Queda média no F1 macro", "Desvio"], linhas_perm))
    adicionar("")
    adicionar(
        "A figura `figuras/08_importancias.png` compara a importância nativa de ganho com "
        f"a permutação no teste. As features que mais derrubam o F1 macro quando "
        f"embaralhadas são {top_imp}. A importância de ganho concentra-se em "
        "`party_liking`, `alone_time_preference`, `public_speaking_comfort`, "
        "`social_energy`, `excitement_seeking` e `talkativeness`; `reading_habit`, "
        "`deep_reflection`, `group_comfort`, `leadership` e `risk_taking` formam o "
        "segundo bloco. As features com eta² perto de zero (`emotional_stability`, "
        "`stress_handling`, `creativity`, `curiosity`, `empathy`) aparecem no fim das duas "
        "listas, com importância de permutação nula ou negativa (ruído). A redundância "
        "entre features correlacionadas faz a importância de ganho se dividir entre elas; "
        "a permutação é a leitura mais confiável para contribuição preditiva.\n"
    )
    adicionar("### 6.2 O que o modelo aprendeu — e o que não aprendeu\n")
    adicionar(
        "O LightGBM aprendeu uma fronteira suave entre três nuvens gaussianas centradas em "
        "perfis sociais opostos e num perfil intermediário. Como as médias das classes "
        "estão separadas por vários desvios-padrão em um grande número de features "
        "correlacionadas, uma combinação linear já resolve quase todo o problema: a "
        "regressão logística chega a "
        f"{_pct(metricas_logistica['acuracia'])} de acurácia, contra "
        f"{_pct(resultado.acuracia)} do LightGBM. O ganho do modelo de árvores é "
        "marginal e pode ser apenas o ajuste de interações leves entre features; em "
        "termos práticos, o ensemble não é indispensável para este dataset. Além disso, "
        "as árvores não descobriram 'tipos de personalidade': apenas reproduziram a "
        "receita sintética de médias por classe. `party_liking`, por exemplo, tem eta² "
        f"{_fixo(float(etas['party_liking']), 4)} e é a variável mais importante; "
        "`emotional_stability`, `stress_handling` e `creativity` foram geradas com médias "
        "praticamente idênticas nas três classes e não contribuem.\n"
    )

    # ---------------------------------------------- Limitações
    adicionar("## 7. Limitações e recomendações\n")
    adicionar(
        "\n".join(
            [
                "- **Dataset sintético:** as classes foram geradas por médias específicas "
                "e ruído normal. A alta acurácia mede a separação artificial das nuvens, "
                "não a capacidade de reconhecer personalidade humana.",
                "- **Sem validade psicológica:** `personality_type` não é um diagnóstico "
                "ou teste psicométrico validado; os nomes das features são rótulos "
                "descritivos, não construtos medidos em pessoas reais.",
                "- **Quase linearmente separável:** a regressão logística praticamente "
                "empata com o LightGBM; um modelo mais simples seria preferível em custo, "
                "interpretabilidade e manutenção.",
                "- **Features redundantes:** "
                f"{corr_resumo['pares_acima_0_5']} pares têm |r| > 0,5 e "
                f"{corr_resumo['pares_acima_0_7']} pares têm |r| > 0,7; 29 features "
                "representam poucos fatores latentes.",
                "- **Features sem sinal:** `emotional_stability`, `stress_handling`, "
                "`creativity`, `curiosity` e `empathy` têm eta² baixo e foram mantidas "
                "apenas por requisito do enunciado; em um modelo enxuto seriam candidatas "
                "a remoção.",
                "- **Avaliação única:** um holdout de 4.000 registros com uma semente; não "
                "há validação temporal, externa nem intervalos de confiança. Os "
                f"{resultado.erros} erros do LightGBM no teste não sustentam comparações "
                "finas entre modelos.",
                "- **Balanceamento idealizado:** as classes são quase uniformes e não há "
                "nulos ou outliers; dados reais teriam desbalanceamento, ruído de rótulo, "
                "valores ausentes e drift.",
                "- **Probabilidades não calibradas:** o log loss baixo reflete saturação "
                "artificial das probabilidades; antes de qualquer uso decisório seria "
                "necessário calibrar (Platt/isotônica) e validar em dados externos.",
                "- **Ética e uso responsável:** inferir personalidade de pessoas a partir "
                "de traços comportamentais é controverso e pode gerar discriminação em "
                "contratação, crédito, seguros ou educação. Este projeto é um exercício "
                "técnico com dados sintéticos; não deve ser usado para decidir sobre "
                "indivíduos.",
                "- **Próximos passos:** validar em coortes reais com consentimento e "
                "instrumentos psicométricos adequados, avaliar fairness e privacidade, "
                "calibrar probabilidades, comparar com modelos lineares e usar "
                "explicabilidade local (SHAP) apenas em contexto auditado.\n",
            ]
        )
    )

    # ---------------------------------------------- Reprodutibilidade
    adicionar("## 8. Reprodutibilidade\n")
    adicionar(
        "```bash\n"
        "python -m venv .venv\n"
        ".venv\\Scripts\\activate\n"
        'pip install -e ".[dev,notebook]"\n'
        "personalidade resumo\n"
        "personalidade treinar\n"
        "personalidade relatorio\n"
        "personalidade prever --arquivo exemplos/perfil_extrovertido.json\n"
        "pytest\n"
        "ruff check .\n"
        "```\n"
    )
    adicionar(
        "Artefatos gerados: `reports/relatorio.md`, `reports/metricas.json`, "
        "`reports/busca_hiperparametros.csv`, `reports/metricas_por_classe.csv`, "
        "`reports/medias_por_classe.csv`, `reports/etas_quadrado.csv`, "
        "`reports/importancias_lightgbm.csv`, `reports/importancias_permutacao.csv`, "
        "`reports/predicoes_teste.csv` e `reports/figuras/` (8 PNGs). O modelo treinado "
        "é salvo em `models/modelo.joblib` com `models/model_card.json` por "
        "`personalidade treinar`.\n"
    )

    # ---------------------------------------------- Conclusão
    adicionar("## 9. Conclusão\n")
    adicionar(
        f"O LightGBM multiclasse com as 29 features atinge acurácia "
        f"{_pct(resultado.acuracia)}, F1 macro {_fixo(resultado.f1_macro)}, log loss "
        f"{_fixo(resultado.log_loss)} e ROC-AUC macro "
        f"{_fixo(resultado.roc_auc_macro, 5)} no teste, errando {resultado.erros} de "
        f"{_milhar(resultado.total)} registros. O "
        "resultado é excelente como exercício de pipeline, mas precisa ser lido com "
        "honestidade: o dataset é sintético e quase linearmente separável; uma regressão "
        f"logística chega a {_pct(metricas_logistica['acuracia'])} de acurácia e "
        f"{_fixo(metricas_logistica['f1_macro'])} de F1 macro, então o LightGBM agrega "
        "muito pouco. O valor do projeto está em mostrar o ciclo completo — validação, "
        "EDA, baselines, busca de hiperparâmetros, avaliação por classe, interpretabilidade "
        "e comunicação crítica — e em deixar explícito que altas métricas em dados "
        "sintéticos não autorizam inferir personalidade de pessoas reais.\n"
    )

    if figuras_salvas:
        adicionar("## Figuras\n")
        for chave, caminho in figuras_salvas.items():
            relativo = _caminho_relativo(caminho, destino.parent)
            adicionar(f"### {chave}\n")
            adicionar(f"![{chave}]({relativo})\n")
    elif not figuras:
        adicionar("## Figuras\n")
        adicionar("Figuras não geradas nesta execução (`figuras=False`).\n")

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes), encoding="utf-8")
    if extras:
        pass
    return destino
