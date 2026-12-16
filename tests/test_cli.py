import json

import pytest
from conftest import CSV, RAIZ

from personalidade.cli import main
from personalidade.dados import PREDITORAS
from personalidade.modelo import treinar_final
from personalidade.persistencia import salvar_modelo


@pytest.fixture(scope="module")
def modelo_salvo(tmp_path_factory, base_pequena):
    pasta = tmp_path_factory.mktemp("modelo")
    modelo, resultado = treinar_final(
        base_pequena,
        num_leaves=7,
        learning_rate=0.1,
        min_child_samples=10,
        n_estimators=8,
        fracao_teste=0.25,
        n_jobs=1,
    )
    salvar_modelo(modelo, resultado, pasta)
    return pasta


def test_resumo(capsys):
    codigo = main(["resumo", "--dados", str(CSV)])
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "20.000" in saida
    assert "29 preditoras" in saida
    assert "Ambivertido" in saida
    assert "top 5 eta²" in saida
    assert "correlações" in saida


def test_resumo_arquivo_inexistente(tmp_path, capsys):
    codigo = main(["resumo", "--dados", str(tmp_path / "nada.csv")])
    erro = capsys.readouterr().err
    assert codigo == 2
    assert "erro:" in erro


def test_comando_invalido(capsys):
    codigo = main(["voar"])
    assert codigo == 2


def test_help(capsys):
    codigo = main(["--help"])
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "perfis de personalidade" in saida


def test_prever_sem_modelo(tmp_path, capsys):
    codigo = main(
        [
            "prever",
            "--modelo",
            str(tmp_path / "ausente"),
            "--arquivo",
            str(RAIZ / "exemplos" / "perfil_extrovertido.json"),
        ]
    )
    erro = capsys.readouterr().err
    assert codigo == 2
    assert "ausente" in erro


def test_prever_com_arquivo(modelo_salvo, capsys):
    codigo = main(
        [
            "prever",
            "--modelo",
            str(modelo_salvo),
            "--arquivo",
            str(RAIZ / "exemplos" / "perfil_extrovertido.json"),
        ]
    )
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "classe prevista:" in saida
    assert "Ambivertido" in saida
    assert "Extrovertido" in saida
    assert "Introvertido" in saida
    assert "aviso:" in saida


def test_prever_com_json_inline(modelo_salvo, capsys):
    payload = {coluna: 5.0 for coluna in PREDITORAS}
    codigo = main(
        [
            "prever",
            "--modelo",
            str(modelo_salvo),
            "--json",
            json.dumps(payload),
        ]
    )
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "classe prevista:" in saida
    assert "probabilidade" not in saida


def test_prever_json_invalido(modelo_salvo, capsys):
    codigo = main(["prever", "--modelo", str(modelo_salvo), "--json", "{quebrado"])
    erro = capsys.readouterr().err
    assert codigo == 2
    assert "erro:" in erro


def test_prever_json_sem_feature(modelo_salvo, capsys):
    payload = {coluna: 5.0 for coluna in PREDITORAS if coluna != "party_liking"}
    codigo = main(["prever", "--modelo", str(modelo_salvo), "--json", json.dumps(payload)])
    erro = capsys.readouterr().err
    assert codigo == 2
    assert "Variáveis ausentes" in erro


def test_prever_arquivo_e_json_exclusivos(modelo_salvo):
    codigo = main(
        [
            "prever",
            "--modelo",
            str(modelo_salvo),
            "--arquivo",
            str(RAIZ / "exemplos" / "perfil_introvertido.json"),
            "--json",
            "{}",
        ]
    )
    assert codigo == 2


def test_relatorio_customizado_sem_figuras(tmp_path, base_pequena, capsys):
    dados = tmp_path / "dados.csv"
    base_pequena.to_csv(dados, index=False)
    codigo = main(
        [
            "relatorio",
            "--dados",
            str(dados),
            "--saida",
            str(tmp_path / "relatorio.md"),
            "--sem-figuras",
            "--folds",
            "2",
            "--iteracoes",
            "2",
            "--repeticoes",
            "1",
            "--threads",
            "1",
        ]
    )
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "relatorio:" in saida
    assert (tmp_path / "relatorio.md").exists()
    assert not (tmp_path / "figuras").exists()


@pytest.mark.parametrize("comando", ["resumo", "relatorio", "treinar", "prever"])
def test_comandos_registrados(comando, capsys):
    codigo = main([comando, "--help"])
    assert codigo == 0
    assert "usage:" in capsys.readouterr().out
