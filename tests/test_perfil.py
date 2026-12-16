import pandas as pd
import pytest

from personalidade.dados import CLASSES, PREDITORAS
from personalidade.perfil import (
    balanceamento,
    correlacoes_features,
    descritivas_gerais,
    eta_quadrado,
    medias_por_classe,
    pares_correlacionados,
    resumo_correlacoes,
)


class TestBalanceamento:
    def test_classes_e_contagens(self, base):
        tabela = balanceamento(base)
        assert tabela["classe"].tolist() == CLASSES
        assert tabela["registros"].tolist() == [6_573, 6_857, 6_570]
        assert tabela["proporcao"].sum() == pytest.approx(1.0)
        assert tabela["nome"].tolist() == ["Ambivertido", "Extrovertido", "Introvertido"]


class TestDescritivas:
    def test_descritivas_gerais(self, base):
        tabela = descritivas_gerais(base)
        assert list(tabela.index) == PREDITORAS
        assert set(tabela.columns) == {"minimo", "maximo", "media", "desvio_padrao"}
        assert tabela["minimo"].min() >= 0
        assert tabela["maximo"].max() <= 10

    def test_medias_por_classe(self, base):
        tabela = medias_por_classe(base)
        assert len(tabela) == 29
        assert list(tabela.columns) == [*CLASSES, "amplitude"]
        assert tabela.index[0] == "party_liking"
        assert tabela["amplitude"].is_monotonic_decreasing
        assert tabela.loc["party_liking", "Introvert"] == pytest.approx(2.05, abs=0.02)
        assert tabela.loc["party_liking", "Extrovert"] == pytest.approx(7.96, abs=0.02)
        assert tabela.loc["emotional_stability", "amplitude"] < 0.15

    def test_eta_quadrado(self, base):
        etas = eta_quadrado(base)
        assert len(etas) == 29
        assert etas.index[0] == "party_liking"
        assert etas.iloc[0] == pytest.approx(0.7428, abs=0.005)
        assert etas.is_monotonic_decreasing
        assert etas.between(0, 1).all()
        assert etas["emotional_stability"] < 0.001
        assert etas["stress_handling"] < 0.001
        assert etas["creativity"] < 0.001

    def test_eta_quadrado_base_constante(self, base):
        copia = base.head(300).copy()
        copia["party_liking"] = 5.0
        etas = eta_quadrado(copia)
        assert etas["party_liking"] == pytest.approx(0.0)


class TestCorrelacoes:
    def test_matriz(self, base):
        corr = correlacoes_features(base)
        assert corr.shape == (29, 29)
        assert corr.loc["party_liking", "party_liking"] == pytest.approx(1.0)
        assert (corr.abs() <= 1).all().all()
        assert isinstance(corr, pd.DataFrame)

    def test_pares_correlacionados(self, base):
        pares = pares_correlacionados(base)
        assert len(pares) == 29 * 28 // 2
        assert list(pares.columns) == ["variavel_1", "variavel_2", "correlacao"]
        absolutas = pares["correlacao"].abs().tolist()
        assert absolutas == sorted(absolutas, reverse=True)
        assert not (pares["variavel_1"] == pares["variavel_2"]).any()

    def test_resumo_correlacoes(self, base):
        resumo = resumo_correlacoes(base)
        assert resumo["pares"] == 406
        assert resumo["pares_acima_0_5"] == 108
        assert resumo["pares_acima_0_7"] == 2
        assert resumo["maior_correlacao"] == pytest.approx(0.706, abs=0.01)
        assert "×" in resumo["maior_par"]
