import numpy as np
import pytest
from lightgbm import LGBMClassifier

from personalidade.dados import ALVO, CLASSES, PREDITORAS
from personalidade.features import matriz
from personalidade.modelo import (
    Busca,
    Resultado,
    baseline_logistica,
    criar_modelo,
    dividir,
    grade_padrao,
    importancia_lightgbm,
    importancia_permutacao,
    probabilidades,
    treinar_final,
    validar_cruzado,
)

GRADE_MINIMA = {"num_leaves": [7], "learning_rate": [0.1], "min_child_samples": [10]}


@pytest.fixture(scope="module")
def ajustado(base_pequena):
    modelo, resultado = treinar_final(
        base_pequena,
        num_leaves=7,
        learning_rate=0.1,
        min_child_samples=10,
        n_estimators=10,
        fracao_teste=0.25,
        semente=42,
        n_jobs=1,
    )
    _, teste = dividir(base_pequena, fracao_teste=0.25, semente=42)
    return modelo, resultado, teste


class TestDivisao:
    def test_estratificada(self, base_pequena):
        treino, teste = dividir(base_pequena, fracao_teste=0.25)
        assert len(treino) + len(teste) == len(base_pequena)
        assert len(teste) == 150
        for classe in CLASSES:
            assert teste[ALVO].eq(classe).mean() == pytest.approx(1 / 3, abs=0.05)

    def test_reprodutivel(self, base_pequena):
        a, _ = dividir(base_pequena, semente=7)
        b, _ = dividir(base_pequena, semente=7)
        assert a.index.tolist() == b.index.tolist()

    @pytest.mark.parametrize("fracao", [0, 1, -0.2, 2])
    def test_fracao_invalida(self, base_pequena, fracao):
        with pytest.raises(ValueError, match="entre 0 e 1"):
            dividir(base_pequena, fracao_teste=fracao)


class TestModelo:
    def test_grade_padrao(self):
        grade = grade_padrao()
        assert set(grade) == {"num_leaves", "learning_rate", "min_child_samples"}
        total = 1
        for valores in grade.values():
            total *= len(valores)
        assert total == 12

    def test_criar_modelo(self):
        modelo = criar_modelo(
            num_leaves=15,
            learning_rate=0.1,
            min_child_samples=30,
            n_estimators=20,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            semente=7,
            n_jobs=1,
        )
        assert isinstance(modelo, LGBMClassifier)
        params = modelo.get_params()
        assert params["objective"] == "multiclass"
        assert params["num_class"] == 3
        assert params["num_leaves"] == 15
        assert params["learning_rate"] == pytest.approx(0.1)
        assert params["min_child_samples"] == 30
        assert params["n_estimators"] == 20
        assert params["subsample"] == pytest.approx(0.7)
        assert params["colsample_bytree"] == pytest.approx(0.7)
        assert params["reg_lambda"] == pytest.approx(2.0)
        assert params["random_state"] == 7

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"num_leaves": 1},
            {"learning_rate": 0},
            {"learning_rate": 1.2},
            {"min_child_samples": 0},
            {"n_estimators": 0},
            {"subsample": 0},
            {"colsample_bytree": 1.2},
            {"reg_lambda": -1},
            {"n_jobs": 0},
        ],
    )
    def test_parametros_invalidos(self, kwargs):
        with pytest.raises(ValueError):
            criar_modelo(**kwargs)

    def test_validar_cruzado_pequena(self, base_pequena):
        busca = validar_cruzado(
            base_pequena,
            grade=GRADE_MINIMA,
            folds=2,
            iteracoes=5,
            n_jobs=1,
        )
        assert isinstance(busca, Busca)
        assert len(busca.tabela) == 1
        assert busca.melhor_num_leaves == 7
        assert busca.melhor_learning_rate == pytest.approx(0.1)
        assert busca.melhor_min_child_samples == 10
        assert busca.melhor_n_estimators == 5
        assert 0.3 <= busca.f1_macro_cv <= 1.0
        assert busca.desvio_f1_macro_cv >= 0
        assert {
            "posicao",
            "num_leaves",
            "learning_rate",
            "min_child_samples",
            "n_estimators",
            "f1_macro_cv",
            "desvio_macro",
            "acuracia_cv",
            "log_loss_cv",
            "tempo_medio_s",
        } <= set(busca.tabela.columns)
        assert busca.parametros == {
            "num_leaves": 7,
            "learning_rate": pytest.approx(0.1),
            "min_child_samples": 10,
            "n_estimators": 5,
        }

    def test_validar_cruzado_reprodutivel(self, base_pequena):
        a = validar_cruzado(base_pequena, grade=GRADE_MINIMA, folds=2, iteracoes=5, n_jobs=1)
        b = validar_cruzado(base_pequena, grade=GRADE_MINIMA, folds=2, iteracoes=5, n_jobs=1)
        assert a.f1_macro_cv == pytest.approx(b.f1_macro_cv)
        assert a.parametros == b.parametros

    def test_validar_cruzado_folds_invalidos(self, base_pequena):
        with pytest.raises(ValueError, match="pelo menos 2"):
            validar_cruzado(base_pequena, grade=GRADE_MINIMA, folds=1)


class TestTreinoFinal:
    def test_resultado(self, ajustado):
        modelo, resultado, _ = ajustado
        assert isinstance(modelo, LGBMClassifier)
        assert isinstance(resultado, Resultado)
        assert resultado.num_leaves == 7
        assert resultado.n_estimators == 10
        assert resultado.total == 150
        assert 0 <= resultado.erros <= 150
        for campo in (
            "acuracia",
            "acuracia_balanceada",
            "f1_macro",
            "f1_weighted",
            "precisao_macro",
            "revocacao_macro",
            "roc_auc_macro",
            "pr_auc_macro",
        ):
            assert 0.0 <= getattr(resultado, campo) <= 1.0
        assert resultado.log_loss > 0
        assert resultado.acuracia > 0.3
        assert 0 <= resultado.erros <= 150

    def test_probabilidades(self, ajustado):
        modelo, _, teste = ajustado
        X_teste, _ = matriz(teste)
        prob = probabilidades(modelo, X_teste)
        assert prob.shape == (150, 3)
        assert ((prob >= 0) & (prob <= 1)).all()
        assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-6)

    def test_importancia_nativa(self, ajustado):
        modelo, _, _ = ajustado
        importancia = importancia_lightgbm(modelo)
        assert len(importancia) == 29
        assert set(importancia.index) == set(PREDITORAS)
        assert importancia.sum() == pytest.approx(1.0)
        assert importancia.is_monotonic_decreasing

    def test_importancia_permutacao(self, ajustado):
        modelo, _, teste = ajustado
        X_teste, y_teste = matriz(teste)
        tabela = importancia_permutacao(modelo, X_teste, y_teste, n_repeats=1, semente=42)
        assert list(tabela.columns) == ["macro_f1", "desvio"]
        assert len(tabela) == 29
        assert set(tabela.index) == set(PREDITORAS)
        assert tabela["desvio"].ge(0).all()
        assert tabela["macro_f1"].is_monotonic_decreasing
        assert np.isfinite(tabela.to_numpy(dtype=float)).all()

    def test_importancia_permutacao_repeats_invalido(self, ajustado):
        modelo, _, teste = ajustado
        X_teste, y_teste = matriz(teste)
        with pytest.raises(ValueError, match="n_repeats"):
            importancia_permutacao(modelo, X_teste, y_teste, n_repeats=0)


class TestBaselineLogistica:
    def test_logistica_aprende(self, base_pequena):
        treino, teste = dividir(base_pequena, fracao_teste=0.25)
        resultado = baseline_logistica(treino, teste, semente=42)
        prob = resultado["probabilidades"]
        metricas = resultado["metricas"]
        assert prob.shape == (len(teste), 3)
        assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-5)
        assert metricas["total"] == len(teste)
        assert 0.3 <= metricas["f1_macro"] <= 1.0
        assert 0.3 <= metricas["acuracia"] <= 1.0
        assert metricas["erros"] == int(
            metricas["total"] - round(metricas["acuracia"] * metricas["total"])
        )
