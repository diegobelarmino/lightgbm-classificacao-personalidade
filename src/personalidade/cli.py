"""Linha de comando do classificador de perfis de personalidade com LightGBM."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .avaliacao import prever_classes
from .dados import (
    ARQUIVO_PADRAO,
    CLASSES,
    NOMES_CLASSES,
    carregar,
    resumo,
)
from .features import montar_linha
from .modelo import probabilidades, treinar_final, validar_cruzado
from .perfil import balanceamento, eta_quadrado, resumo_correlacoes
from .persistencia import PASTA_PADRAO, carregar_modelo, salvar_modelo
from .relatorio import CAMINHO_PADRAO, gerar_relatorio


def _milhar(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _pct(valor: float) -> str:
    return f"{valor * 100:.2f}%".replace(".", ",")


def _comando_resumo(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    info = resumo(base)
    print(f"registros:        {_milhar(info['registros'])}")
    print(
        f"variaveis:        {info['preditores']} preditoras numéricas + {info['classes']} classes"
    )
    print(f"nulos / duplicatas: {info['nulos']} / {info['duplicados']}")
    for _, linha in balanceamento(base).iterrows():
        print(
            f"{linha['nome']:<14} ({linha['classe']:<9}) "
            f"{_milhar(linha['registros'])} ({_pct(linha['proporcao'])})"
        )
    etas = eta_quadrado(base)
    print("top 5 eta²:", ", ".join(f"{nome}={valor:.3f}" for nome, valor in etas.head(5).items()))
    corr = resumo_correlacoes(base)
    print(
        f"correlações: {corr['pares_acima_0_5']} pares |r|>0,5 e "
        f"{corr['pares_acima_0_7']} |r|>0,7 (maior {corr['maior_correlacao']:.3f})"
    )
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    pasta_figuras = None if args.sem_figuras else args.figuras
    destino = gerar_relatorio(
        args.saida,
        pasta_figuras,
        dados=args.dados,
        folds=args.folds,
        iteracoes=args.iteracoes,
        n_repeats=args.repeticoes,
        figuras=not args.sem_figuras,
        n_jobs=args.threads,
    )
    print(f"relatorio: {destino}")
    if pasta_figuras is not None:
        print(f"figuras:   {pasta_figuras}")
    return 0


def _comando_treinar(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    busca = validar_cruzado(
        base,
        folds=args.folds,
        iteracoes=args.iteracoes,
        n_jobs=args.threads,
    )
    modelo, resultado = treinar_final(
        base,
        num_leaves=busca.melhor_num_leaves,
        learning_rate=busca.melhor_learning_rate,
        min_child_samples=busca.melhor_min_child_samples,
        n_estimators=busca.melhor_n_estimators,
        n_jobs=args.threads,
    )
    caminho_modelo, caminho_card = salvar_modelo(modelo, resultado, args.saida)
    print(f"modelo salvo em: {caminho_modelo}")
    print(f"model card:      {caminho_card}")
    print(
        f"parametros:      num_leaves={resultado.num_leaves}, "
        f"learning_rate={resultado.learning_rate:.2f}, "
        f"min_child_samples={resultado.min_child_samples}, "
        f"n_estimators={resultado.n_estimators}"
    )
    print(f"F1 macro CV:     {busca.f1_macro_cv:.4f} +/- {busca.desvio_f1_macro_cv:.4f}")
    print(f"F1 macro teste:  {resultado.f1_macro:.4f}")
    print(f"acuracia teste:  {resultado.acuracia:.4f}")
    print(f"log loss teste:  {resultado.log_loss:.4f}")
    print(f"erros no teste:  {resultado.erros} / {resultado.total}")
    return 0


def _comando_prever(args: argparse.Namespace) -> int:
    modelo, card = carregar_modelo(args.modelo)
    conteudo = Path(args.arquivo).read_text(encoding="utf-8") if args.arquivo else str(args.json)
    dados = json.loads(conteudo)
    if not isinstance(dados, dict):
        raise ValueError("O JSON precisa ser um objeto com as 29 features.")
    linha = montar_linha(dados)
    probabilidade = probabilidades(modelo, linha)[0]
    previsto = prever_classes(probabilidade.reshape(1, -1), CLASSES)[0]
    print(f"classe prevista: {NOMES_CLASSES[previsto]} ({previsto})")
    for indice, classe in enumerate(CLASSES):
        print(f"  {NOMES_CLASSES[classe]:<14} ({classe:<9}): {probabilidade[indice]:.4f}")
    if card.get("aviso"):
        print("aviso: modelo sintético; não usar para decisões sobre pessoas reais.")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="personalidade",
        description="Classificação de perfis de personalidade com LightGBM.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo_cmd = sub.add_parser("resumo", help="Números principais da base no terminal.")
    resumo_cmd.add_argument("--dados", default=ARQUIVO_PADRAO)
    resumo_cmd.set_defaults(func=_comando_resumo)

    relatorio_cmd = sub.add_parser(
        "relatorio", help="Gera reports/relatorio.md, figuras e artefatos."
    )
    relatorio_cmd.add_argument("--dados", default=CAMINHO_PADRAO)
    relatorio_cmd.add_argument("--saida", default="reports/relatorio.md")
    relatorio_cmd.add_argument("--figuras", default="reports/figuras")
    relatorio_cmd.add_argument("--sem-figuras", action="store_true")
    relatorio_cmd.add_argument("--folds", type=int, default=5)
    relatorio_cmd.add_argument("--iteracoes", type=int, default=300)
    relatorio_cmd.add_argument("--repeticoes", type=int, default=5)
    relatorio_cmd.add_argument("--threads", type=int, default=4)
    relatorio_cmd.set_defaults(func=_comando_relatorio)

    treinar_cmd = sub.add_parser("treinar", help="Treina, avalia e salva o modelo.")
    treinar_cmd.add_argument("--dados", default=ARQUIVO_PADRAO)
    treinar_cmd.add_argument("--saida", default=PASTA_PADRAO)
    treinar_cmd.add_argument("--folds", type=int, default=5)
    treinar_cmd.add_argument("--iteracoes", type=int, default=300)
    treinar_cmd.add_argument("--threads", type=int, default=4)
    treinar_cmd.set_defaults(func=_comando_treinar)

    prever_cmd = sub.add_parser("prever", help="Classifica um perfil de personalidade.")
    prever_cmd.add_argument("--modelo", default=PASTA_PADRAO)
    origem = prever_cmd.add_mutually_exclusive_group(required=True)
    origem.add_argument("--arquivo", help="Arquivo JSON com as 29 features.")
    origem.add_argument(
        "--json", help="Objeto JSON inline com as 29 features: '{\"party_liking\": 8, ...}'."
    )
    prever_cmd.set_defaults(func=_comando_prever)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
