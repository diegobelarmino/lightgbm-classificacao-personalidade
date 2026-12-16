import pytest

from personalidade.dados import ALVO, PREDITORAS, ErroDeDados
from personalidade.features import matriz, montar_linha


@pytest.fixture
def linha_valida() -> dict[str, object]:
    return {coluna: 5.0 for coluna in PREDITORAS}


class TestMatriz:
    def test_x_e_y(self, base):
        X, y = matriz(base)
        assert list(X.columns) == PREDITORAS
        assert y.name == ALVO
        assert len(X) == len(y) == 20_000
        assert ALVO not in X.columns
        assert list(X.select_dtypes(include="number").columns) == PREDITORAS

    def test_copia_sem_mutar_original(self, base):
        X, y = matriz(base)
        X.iloc[0, 0] = -999
        y.iloc[0] = "Outro"
        assert base.iloc[0]["social_energy"] >= 0
        assert base.iloc[0][ALVO] in {"Ambivert", "Extrovert", "Introvert"}


class TestMontarLinha:
    def test_linha_valida(self, linha_valida):
        linha = montar_linha(linha_valida)
        assert linha.shape == (1, 29)
        assert list(linha.columns) == PREDITORAS
        assert linha.loc[0, "party_liking"] == 5.0

    def test_variavel_ausente(self, linha_valida):
        del linha_valida["party_liking"]
        with pytest.raises(ValueError, match="Variáveis ausentes"):
            montar_linha(linha_valida)

    def test_valor_fora_da_faixa(self, linha_valida):
        linha_valida["party_liking"] = 10.5
        with pytest.raises(ErroDeDados, match="entre 0 e 10"):
            montar_linha(linha_valida)

    def test_valor_nao_numerico(self, linha_valida):
        linha_valida["party_liking"] = "festa"
        with pytest.raises(ErroDeDados, match="nulos"):
            montar_linha(linha_valida)

    def test_converte_inteiro_para_float(self, linha_valida):
        linha_valida["party_liking"] = 8
        linha = montar_linha(linha_valida)
        assert linha.dtypes.iloc[0] == "float64"
