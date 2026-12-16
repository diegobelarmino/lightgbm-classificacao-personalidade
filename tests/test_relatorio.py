import json

import pytest
from conftest import CSV

from personalidade.relatorio import gerar_relatorio

GRADE_MINIMA = {"num_leaves": [7], "learning_rate": [0.1], "min_child_samples": [10]}


@pytest.fixture(scope="session")
def relatorio(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("relatorio")
    destino = gerar_relatorio(
        pasta / "relatorio.md",
        pasta / "figuras",
        dados=CSV,
        grade=GRADE_MINIMA,
        folds=2,
        iteracoes=8,
        n_repeats=1,
        n_jobs=1,
    )
    return destino, destino.read_text(encoding="utf-8")


def test_relatorio_tem_as_secoes(relatorio):
    _, texto = relatorio
    for secao in (
        "Resumo executivo",
        "1. Dados e qualidade",
        "2. Análise exploratória",
        "3. Preparação e metodologia",
        "4. Seleção do modelo",
        "5. Avaliação final no conjunto de teste",
        "6. Interpretação do modelo",
        "7. Limitações e recomendações",
        "8. Reprodutibilidade",
        "9. Conclusão",
    ):
        assert secao.lower() in texto.lower()


def test_relatorio_usa_a_base_e_as_features(relatorio):
    _, texto = relatorio
    assert "20.000" in texto
    assert "29 preditoras" in texto
    assert "LightGBM" in texto
    assert "party_liking" in texto
    assert "regressão logística" in texto.lower()
    assert "sintético" in texto.lower()


def test_relatorio_destaca_baselines_e_metricas(relatorio):
    _, texto = relatorio
    assert "F1 macro" in texto
    assert "eta²" in texto.lower()
    assert "Baseline" in texto or "baseline" in texto
    assert "log loss" in texto.lower()
    assert "matriz de confusão" in texto.lower()


def test_relatorio_gera_oito_figuras(relatorio):
    destino, _ = relatorio
    pasta = destino.parent / "figuras"
    pngs = {p.name for p in pasta.glob("*.png")}
    assert pngs == {
        "01_balanceamento.png",
        "02_medias_por_classe.png",
        "03_distribuicoes_chave.png",
        "04_eta_quadrado.png",
        "05_matriz_confusao.png",
        "06_curvas_roc_pr.png",
        "07_metricas_por_classe.png",
        "08_importancias.png",
    }
    for nome in pngs:
        assert (pasta / nome).stat().st_size > 0


def test_relatorio_gera_extras(relatorio):
    destino, _ = relatorio
    pasta = destino.parent
    for nome in (
        "busca_hiperparametros.csv",
        "metricas_por_classe.csv",
        "medias_por_classe.csv",
        "etas_quadrado.csv",
        "importancias_lightgbm.csv",
        "importancias_permutacao.csv",
        "predicoes_teste.csv",
        "metricas.json",
    ):
        assert (pasta / nome).exists(), nome

    dados = json.loads((pasta / "metricas.json").read_text(encoding="utf-8"))
    assert dados["dados"]["resumo"]["registros"] == 20_000
    assert dados["modelo"]["busca_cv"]["candidatos_avaliados"] == 1
    assert "f1_macro" in dados["modelo"]["resultado"]
    assert len(dados["avaliacao_teste"]["metricas_por_classe"]) == 3
    assert len(dados["importancias"]["permutacao"]) == 29
    assert {"f1_macro", "acuracia", "log_loss"} <= set(
        dados["avaliacao_teste"]["baseline_logistica"]["metricas"]
    )

    import pandas as pd

    predicoes = pd.read_csv(pasta / "predicoes_teste.csv")
    assert len(predicoes) == 4_000
    assert {"classe_real", "classe_prevista", "prob_Ambivert"} <= set(predicoes.columns)


def test_relatorio_sem_figuras(tmp_path, base_pequena):
    dados = tmp_path / "dados.csv"
    base_pequena.to_csv(dados, index=False)
    destino = gerar_relatorio(
        tmp_path / "relatorio.md",
        None,
        dados=dados,
        grade=GRADE_MINIMA,
        folds=2,
        iteracoes=2,
        n_repeats=1,
        figuras=False,
        salvar_extras=False,
        n_jobs=1,
    )
    assert destino.exists()
    assert "Figuras não geradas" in destino.read_text(encoding="utf-8")
    assert not (tmp_path / "figuras").exists()
