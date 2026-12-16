import pandas as pd
import pytest

from personalidade.dados import (
    ALVO,
    CLASSES,
    COLUNAS,
    PREDITORAS,
    ErroDeDados,
    carregar,
    faixas_gerais,
    resumo,
    validar,
)


class TestCarregar:
    def test_formato_do_desafio(self, base):
        assert list(base.columns) == COLUNAS
        assert len(PREDITORAS) == 29
        assert CLASSES == ["Ambivert", "Extrovert", "Introvert"]
        assert len(base) == 20_000
        assert len(base.columns) == 30

    def test_sem_nulos_nem_duplicatas(self, base):
        assert not base.isna().any().any()
        assert not base.duplicated().any()

    def test_tipos(self, base):
        assert base[ALVO].dtype == object
        for coluna in PREDITORAS:
            assert base[coluna].dtype == "float64"

    def test_valores_entre_zero_e_dez(self, base):
        assert base[PREDITORAS].min().min() >= 0
        assert base[PREDITORAS].max().max() <= 10

    def test_resumo(self, base):
        info = resumo(base)
        assert info["registros"] == 20_000
        assert info["colunas"] == 30
        assert info["preditores"] == 29
        assert info["classes"] == 3
        assert info["nulos"] == 0
        assert info["duplicados"] == 0
        assert info["contagens"] == {
            "Ambivert": 6_573,
            "Extrovert": 6_857,
            "Introvert": 6_570,
        }
        assert sum(info["taxas"].values()) == pytest.approx(1.0)
        assert info["taxas"]["Extrovert"] == pytest.approx(6_857 / 20_000)

    def test_faixas_gerais(self, base):
        faixas = faixas_gerais(base)
        assert faixas["minimo"] == pytest.approx(0.0)
        assert faixas["maximo"] == pytest.approx(10.0)
        assert 0 < faixas["media"] < 10
        assert faixas["desvio_padrao"] > 0

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(ErroDeDados, match="não encontrado"):
            carregar(tmp_path / "nada.csv")

    def test_coluna_ausente(self, tmp_path):
        caminho = tmp_path / "incompleto.csv"
        pd.DataFrame({ALVO: ["Ambivert"], "social_energy": [5.0]}).to_csv(caminho, index=False)
        with pytest.raises(ErroDeDados, match="Colunas ausentes"):
            carregar(caminho)

    def test_csv_com_nulo(self, tmp_path, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], "party_liking"] = None
        caminho = tmp_path / "nulo.csv"
        copia.to_csv(caminho, index=False)
        with pytest.raises(ErroDeDados, match="nulos"):
            carregar(caminho)

    def test_csv_com_texto_em_feature(self, tmp_path, base):
        copia = base.head(120).copy()
        copia["party_liking"] = copia["party_liking"].astype(object)
        copia.loc[copia.index[0], "party_liking"] = "muito"
        caminho = tmp_path / "texto.csv"
        copia.to_csv(caminho, index=False)
        with pytest.raises(ErroDeDados, match="nulos"):
            carregar(caminho)


class TestValidar:
    def test_base_valida(self, base_pequena):
        validar(base_pequena)

    def test_classe_invalida(self, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], ALVO] = "Melancolic"
        with pytest.raises(ErroDeDados, match="classes desconhecidas"):
            validar(copia)

    def test_uma_unica_classe(self, base):
        copia = base.head(120).copy()
        copia[ALVO] = "Ambivert"
        with pytest.raises(ErroDeDados, match="pelo menos duas classes"):
            validar(copia)

    @pytest.mark.parametrize(
        ("coluna", "valor", "mensagem"),
        [
            ("party_liking", -0.1, "entre 0 e 10"),
            ("party_liking", 10.1, "entre 0 e 10"),
            ("social_energy", float("nan"), "nulos"),
            ("social_energy", float("inf"), "não finito"),
            ("social_energy", "texto", "numérica"),
        ],
    )
    def test_valores_invalidos(self, base, coluna, valor, mensagem):
        copia = base.head(120).copy()
        if coluna == "social_energy" and isinstance(valor, str):
            copia[coluna] = copia[coluna].astype(object)
        copia.loc[copia.index[0], coluna] = valor
        with pytest.raises(ErroDeDados, match=mensagem):
            validar(copia)

    def test_base_pequena(self, base):
        with pytest.raises(ErroDeDados, match="pequena"):
            validar(base.head(50))

    def test_sem_alvo_para_predicao(self, base):
        linha = base[PREDITORAS].head(1).copy()
        validar(linha, exigir_alvo=False)

    def test_sem_alvo_ainda_valida_faixa(self, base):
        linha = base[PREDITORAS].head(1).copy()
        linha.loc[linha.index[0], "social_energy"] = 11
        with pytest.raises(ErroDeDados, match="entre 0 e 10"):
            validar(linha, exigir_alvo=False)
