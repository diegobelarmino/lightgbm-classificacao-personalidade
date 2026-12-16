import numpy as np
import pytest

from personalidade.avaliacao import (
    baseline_prioritaria,
    matriz_confusao,
    metricas,
    metricas_por_classe,
    prever_classes,
)
from personalidade.dados import ALVO, CLASSES, PREDITORAS


def _uma_quente(labels: list[str]) -> np.ndarray:
    mapa = {classe: indice for indice, classe in enumerate(CLASSES)}
    prob = np.zeros((len(labels), len(CLASSES)))
    for linha, rotulo in enumerate(labels):
        prob[linha, mapa[rotulo]] = 1.0
    return prob


class TestPreverClasses:
    def test_argmax(self):
        prob = np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1], [0.2, 0.7, 0.1]])
        assert prever_classes(prob).tolist() == ["Introvert", "Ambivert", "Extrovert"]

    def test_formato_invalido(self):
        with pytest.raises(ValueError, match="não bate"):
            prever_classes(np.array([[0.5, 0.5]]), CLASSES)


class TestMetricas:
    def test_perfeito(self):
        y = ["Ambivert", "Extrovert", "Introvert", "Introvert"]
        prob = _uma_quente(y)
        resultado = metricas(y, prob)
        assert resultado["acuracia"] == 1.0
        assert resultado["acuracia_balanceada"] == 1.0
        assert resultado["f1_macro"] == 1.0
        assert resultado["f1_weighted"] == 1.0
        assert resultado["precisao_macro"] == 1.0
        assert resultado["revocacao_macro"] == 1.0
        assert resultado["log_loss"] == pytest.approx(0.0, abs=1e-6)
        assert resultado["roc_auc_macro"] == 1.0
        assert resultado["pr_auc_macro"] == 1.0
        assert resultado["erros"] == 0
        assert resultado["total"] == 4

    def test_um_erro(self):
        y = ["Ambivert", "Extrovert", "Introvert", "Introvert"]
        prob = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.1, 0.8, 0.1],  # Introvert previsto como Extrovert
            ]
        )
        resultado = metricas(y, prob)
        assert resultado["erros"] == 1
        assert resultado["acuracia"] == pytest.approx(0.75)
        assert 0.0 < resultado["f1_macro"] < 1.0
        assert 0.0 < resultado["log_loss"] < 2.0
        assert 0.5 < resultado["roc_auc_macro"] <= 1.0
        assert 0.0 < resultado["pr_auc_macro"] <= 1.0

    def test_validacoes(self):
        y = ["Ambivert", "Extrovert", "Introvert"]
        prob = _uma_quente(y)
        with pytest.raises(ValueError, match="matriz"):
            metricas(y, prob[:, :2])
        with pytest.raises(ValueError, match="mesmo número"):
            metricas(["Ambivert"], prob)
        with pytest.raises(ValueError, match="desconhecidas"):
            metricas(["Ambivert", "Extrovert", "Outro"], prob)
        with pytest.raises(ValueError, match="entre 0 e 1"):
            metricas(y, prob * 2)
        with pytest.raises(ValueError, match="pelo menos"):
            metricas([], np.zeros((0, 3)))


class TestBaseline:
    def test_prioritaria(self):
        y_treino = ["Ambivert", "Ambivert", "Extrovert", "Introvert"]
        y_teste = ["Ambivert", "Extrovert", "Introvert", "Ambivert"]
        baseline = baseline_prioritaria(y_treino, y_teste)
        assert baseline["prioridades"] == {
            "Ambivert": 0.5,
            "Extrovert": 0.25,
            "Introvert": 0.25,
        }
        assert baseline["probabilidades"].shape == (4, 3)
        assert baseline["probabilidades"].sum(axis=1) == pytest.approx(1.0)
        assert baseline["metricas"]["total"] == 4
        assert baseline["metricas"]["acuracia"] == pytest.approx(0.5)
        assert baseline["metricas"]["log_loss"] == pytest.approx(
            -(np.log(0.5) * 0.5 + np.log(0.25) * 0.5), rel=1e-6
        )

    def test_prioritaria_com_treino_desbalanceado(self, base):
        treino, teste = base.head(1_000), base.iloc[1_000:1_200]
        baseline = baseline_prioritaria(treino[ALVO], teste[ALVO])
        assert sum(baseline["prioridades"].values()) == pytest.approx(1.0)
        assert baseline["metricas"]["total"] == 200


class TestPorClasseEMatriz:
    def test_metricas_por_classe(self):
        y = ["Ambivert", "Extrovert", "Introvert", "Introvert"]
        prob = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.1, 0.8, 0.1],
            ]
        )
        tabela = metricas_por_classe(y, prob)
        assert tabela["classe"].tolist() == CLASSES
        assert tabela["suporte"].tolist() == [1, 1, 2]
        assert tabela.loc[2, "tp"] == 1
        assert tabela.loc[2, "fn"] == 1
        assert tabela.loc[2, "f1"] == pytest.approx(2 / 3)
        assert tabela.loc[1, "fp"] == 1
        assert tabela["suporte"].sum() == 4
        assert tabela["previstos"].sum() == 4

    def test_matriz_confusao(self):
        y = ["Ambivert", "Extrovert", "Introvert", "Introvert"]
        prob = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.1, 0.8, 0.1],
            ]
        )
        matriz = matriz_confusao(y, prob)
        assert matriz.shape == (3, 3)
        assert matriz.sum() == 4
        assert matriz.tolist() == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]

    def test_matriz_perfect(self, base):
        y = base[ALVO].head(60)
        prob = _uma_quente(y.tolist())
        matriz = matriz_confusao(y, prob)
        assert np.trace(matriz) == 60
        assert np.array(matriz).sum() == 60

    def test_referencia_base(self, base):
        assert set(base[PREDITORAS].columns) == set(PREDITORAS)
