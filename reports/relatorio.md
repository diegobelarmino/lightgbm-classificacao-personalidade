# Classificação de perfis de personalidade com LightGBM

Modelo de classificação **multiclasse** com `LGBMClassifier` para prever `personality_type` em três classes — **Ambivert**, **Extrovert** e **Introvert** — a partir do dataset sintético [Introvert, Extrovert & Ambivert Classification](https://www.kaggle.com/datasets/miadul/introvert-extrovert-and-ambivert-classification) (Kaggle, `miadul`, licença Apache 2.0): 20.000 registros e 29 features numéricas em escala 0–10. Desafio de ensemble da jornada de IA da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-ensemble-light-gbm?module_slug=desafio-light-gbm). Todas as features foram mantidas.

## Resumo executivo

| Item | Resultado |
| --- | --- |
| Base | 20.000 registros (16.000 treino / 4.000 teste), 29 preditoras e 3 classes |
| Classes | Ambivertido (Ambivert): 6.573 (32,87%); Extrovertido (Extrovert): 6.857 (34,28%); Introvertido (Introvert): 6.570 (32,85%) |
| Features | 29 numéricas entre 0,00 e 10,00; sem nulos e sem duplicatas; todas mantidas |
| LightGBM escolhido | objective multiclass, 3 classes; 300 árvores; num_leaves 63; learning_rate 0,10; min_child_samples 50; subsample 0,80; colsample_bytree 0,80; reg_lambda 1,00 |
| F1 macro (validação cruzada 5-fold) | 0,9968 ± 0,0007 |
| F1 macro (teste) | **0,9970** |
| F1 ponderado (teste) | 0,9970 |
| Acurácia / acurácia balanceada (teste) | **99,70%** / 99,70% |
| Precisão / revocação macro (teste) | 99,70% / 99,70% |
| Log loss (teste) | 0,0084 |
| ROC-AUC macro / PR-AUC macro (teste) | **0,99998** / 0,99996 |
| Erros no teste | 12 de 4.000 (0,30%) |
| Baseline: prior das classes | acurácia 34,27%; F1 macro 0,1702 |
| Baseline: regressão logística | acurácia 99,62%; F1 macro 0,9962; log loss 0,0087 |

> **Achado que muda a leitura:** o dataset é sintético (20.000 linhas geradas em NumPy com médias específicas por classe e ruído normal) e as três classes são quase linearmente separáveis. Uma **regressão logística** simples já atinge 99,62% de acurácia e F1 macro 0,9962; o LightGBM atinge 99,70% e 0,9970 — empata em acurácia (diferença de 0,08 pontos percentuais) e empata tecnicamente com a regressão logística (diferença de 0,0008 em F1 macro). A diferença é marginal: 12 erros contra 15 da regressão logística em 4.000 registros, típica de um teto de Bayes sintético. O sinal está concentrado em poucas features (eta²: `party_liking` (0,743), `alone_time_preference` (0,662), `public_speaking_comfort` (0,662)); as features mais fracas — `emotional_stability` (0,0002), `stress_handling` (0,0001), `creativity` (0,0000) — são ruído puro. Além disso, 108 dos 406 pares de features têm correlação |r| > 0,5, então boa parte das 29 colunas é redundante. O resultado excelente demonstra o pipeline, **não** que personalidade humana possa ser inferida dessas variáveis.

## 1. Dados e qualidade

| Item | Valor |
| --- | --- |
| Arquivo | `data/raw/personality.csv` |
| Fonte | Kaggle, `miadul/introvert-extrovert-and-ambivert-classification` (Apache 2.0) |
| Dimensões | 20.000 × 30 colunas |
| Colunas | 29 features numéricas + 1 alvo (`personality_type`) |
| Valores ausentes | 0 |
| Duplicatas | 0 |
| Faixa observada | mínimo 0,00; máximo 10,00; média 5,86; desvio 2,09 |
| Classe alvo | Ambivert, Extrovert, Introvert (3 classes; distribuição quase uniforme) |
| Origem sintética | gerado em Python/NumPy com médias específicas por classe e ruído normal; não representa pessoas reais |

Não há valores ausentes, duplicatas nem escores fora de 0–10; todas as features já são numéricas e não exigem limpeza, imputação ou remoção de outliers. Nenhuma coluna foi descartada. Por serem sintéticas, as features não têm validade psicométrica e servem apenas para o exercício de classificação.

## 2. Análise exploratória

### 2.1 Balanceamento

| Classe | Nome em português | Registros | Proporção |
| --- | --- | --- | --- |
| Ambivert | Ambivertido | 6.573 | 32,87% |
| Extrovert | Extrovertido | 6.857 | 34,28% |
| Introvert | Introvertido | 6.570 | 32,85% |

As três classes estão bem balanceadas (32,9%–34,3%). Isso torna acurácia uma métrica menos enganosa que em problemas desbalanceados, mas ainda reportamos F1 macro, log loss e métricas por classe. A figura `figuras/01_balanceamento.png` mostra a distribuição.

### 2.2 Médias por classe: onde está o sinal

| Feature | Ambivertido | Extrovertido | Introvertido | Amplitude |
| --- | --- | --- | --- | --- |
| Gosto por festas | 4,98 | 7,96 | 2,05 | 5,91 |
| Preferência por solidão | 5,50 | 3,01 | 7,96 | 4,95 |
| Tagarelice | 5,51 | 7,95 | 3,02 | 4,94 |
| Busca por emoção | 5,52 | 7,94 | 3,02 | 4,93 |
| Falar em público | 5,50 | 7,92 | 3,01 | 4,91 |
| Energia social | 5,49 | 7,90 | 3,04 | 4,86 |
| Espírito aventureiro | 5,02 | 6,98 | 3,01 | 3,97 |
| Conforto em grupo | 6,00 | 7,96 | 4,00 | 3,96 |
| Hábito de leitura | 6,00 | 3,98 | 7,93 | 3,94 |
| Apetite a risco | 5,00 | 6,94 | 3,01 | 3,93 |
| Liderança | 6,02 | 7,94 | 4,01 | 3,93 |
| Reflexão profunda | 6,01 | 4,03 | 7,92 | 3,88 |
| Velocidade de decisão | 5,51 | 7,01 | 3,97 | 3,04 |
| Interesse por esportes | 5,47 | 6,99 | 3,96 | 3,02 |
| Preferência por rotina | 5,47 | 3,98 | 6,97 | 2,99 |

A tabela mostra o desenho sintético: o Extrovertido pontua mais alto em `party_liking`, `talkativeness`, `public_speaking_comfort`, `social_energy` e `excitement_seeking`; o Introvertido pontua mais alto em `alone_time_preference`, `deep_reflection`, `reading_habit` e `routine_preference`; o Ambivertido fica no meio ou próximo de um dos polos em cada família de features. `party_liking` é a variável de maior amplitude (5,91 pontos entre as médias). A figura `figuras/02_medias_por_classe.png` resume as 15 maiores amplitudes e `reports/medias_por_classe.csv` traz todas as 29. A figura `figuras/03_distribuicoes_chave.png` mostra as distribuições das features mais discriminativas.

### 2.3 Eta²: variância explicada pela classe

| Feature | Eta² |
| --- | --- |
| Gosto por festas | 0,7428 |
| Preferência por solidão | 0,6624 |
| Falar em público | 0,6619 |
| Tagarelice | 0,6604 |
| Busca por emoção | 0,6571 |
| Energia social | 0,6513 |
| Hábito de leitura | 0,5541 |
| Conforto em grupo | 0,5540 |
| Liderança | 0,5506 |
| Espírito aventureiro | 0,5438 |
| Reflexão profunda | 0,5414 |
| Apetite a risco | 0,5385 |

Eta² mede a fração da variância de cada feature explicada pelas classes. As maiores são `party_liking` (0,743), `alone_time_preference` (0,662), `public_speaking_comfort` (0,662); no outro extremo, `emotional_stability` (0,0002), `stress_handling` (0,0001), `creativity` (0,0000) — praticamente zero. Em outras palavras, seis features (`creativity`, `emotional_stability`, `stress_handling`, `curiosity`, `empathy` e, em menor grau, `listening_skill`) carregam pouco ou nenhum sinal e foram mantidas apenas porque o enunciado pede todas as informações disponíveis. A figura `figuras/04_eta_quadrado.png` e `reports/etas_quadrado.csv` apresentam as 29.

### 2.4 Correlações e redundância

Dos 406 pares possíveis de features, **108** têm |r| > 0,5 e **2** têm |r| > 0,7; a maior correlação absoluta é 0,706 entre `party_liking` e `public_speaking_comfort`. Os cinco pares mais correlacionados são:

| Feature 1 | Feature 2 | Correlação |
| --- | --- | --- |
| Gosto por festas | Falar em público | 0,706 |
| Preferência por solidão | Gosto por festas | -0,703 |
| Tagarelice | Gosto por festas | 0,699 |
| Gosto por festas | Busca por emoção | 0,699 |
| Energia social | Gosto por festas | 0,696 |

As correlações altas formam blocos coerentes: um bloco de sociabilidade (`social_energy`, `talkativeness`, `party_liking`, `public_speaking_comfort`, `excitement_seeking`, `group_comfort`, `leadership`), um bloco de introspecção/rotina (`alone_time_preference`, `deep_reflection`, `reading_habit`, `routine_preference`) e um bloco de planejamento/organização. Como as features são médias de classe deslocadas com o mesmo ruído, várias delas são formas diferentes de medir o mesmo fator latente — o que explica a redundância e a facilidade do problema.

## 3. Preparação e metodologia

- **Features:** as 29 variáveis numéricas do enunciado, na escala 0–10. Nenhuma foi descartada ou transformada; LightGBM não exige padronização.
- **Modelo:** `LGBMClassifier` com `objective='multiclass'` e `num_class=3`; probabilidades via softmax e decisão por **argmax** (não há limiar binário).
- **Divisão:** holdout estratificado 80% treino / 20% teste (`random_state=42`), preservando as proporções de 33% por classe.
- **Validação cruzada:** `StratifiedKFold(5)` dentro do treino; a busca otimiza **F1 macro** e desempata por log loss.
- **Grade:** 12 combinações: `num_leaves` ∈ {15, 31, 63} × `learning_rate` ∈ {0,05, 0,10} × `min_child_samples` ∈ {20, 50}; 300 árvores fixas, `subsample=0,8` (`subsample_freq=1`), `colsample_bytree=0,8`, `reg_lambda=1,0`, semente 42, 4 threads.
- **Avaliação final:** uma única passada no teste; acurácia, acurácia balanceada, F1 macro/ponderado, precisão/revocação macro, log loss, ROC-AUC/PR-AUC one-vs-rest macro, matriz de confusão e métricas por classe.
- **Baselines:** (a) prever a distribuição prévia das classes do treino; (b) `LogisticRegression` multinomial nas mesmas 29 features.
- **Interpretabilidade:** importância de ganho nativa do LightGBM e importância por permutação no teste (queda de F1 macro ao embaralhar cada feature).
- **Sem balanceamento artificial:** as classes já são equilibradas; não há SMOTE, pesos de classe nem reamostragem.

## 4. Seleção do modelo (validação cruzada)

| Posição | Folhas | Learning rate | Mín. por folha | Árvores | F1 macro CV | Desvio | Acurácia CV | Log loss CV | Tempo médio (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 63 | 0,10 | 50 | 300 | 0,9968 | 0,0007 | 99,68% | 0,0104 | 1,08 |
| 2 | 31 | 0,10 | 50 | 300 | 0,9967 | 0,0008 | 99,67% | 0,0098 | 0,89 |
| 3 | 15 | 0,10 | 20 | 300 | 0,9967 | 0,0008 | 99,67% | 0,0096 | 0,66 |
| 4 | 31 | 0,10 | 20 | 300 | 0,9967 | 0,0007 | 99,67% | 0,0101 | 0,93 |
| 5 | 63 | 0,10 | 20 | 300 | 0,9967 | 0,0008 | 99,67% | 0,0106 | 1,29 |
| 6 | 15 | 0,10 | 50 | 300 | 0,9966 | 0,0008 | 99,66% | 0,0093 | 0,64 |
| 7 | 31 | 0,05 | 20 | 300 | 0,9963 | 0,0006 | 99,63% | 0,0112 | 0,95 |
| 8 | 63 | 0,05 | 50 | 300 | 0,9963 | 0,0008 | 99,63% | 0,0111 | 1,14 |
| 9 | 15 | 0,05 | 20 | 300 | 0,9963 | 0,0009 | 99,63% | 0,0112 | 0,60 |
| 10 | 31 | 0,05 | 50 | 300 | 0,9962 | 0,0009 | 99,62% | 0,0113 | 0,92 |
| 11 | 63 | 0,05 | 20 | 300 | 0,9961 | 0,0008 | 99,62% | 0,0116 | 1,37 |
| 12 | 15 | 0,05 | 50 | 300 | 0,9961 | 0,0006 | 99,61% | 0,0114 | 0,69 |

Melhor combinação: `num_leaves=63`, `learning_rate=0,10`, `min_child_samples=50`, 300 árvores. F1 macro de validação cruzada: **0,9968 ± 0,0007** (12 candidatos em 5 folds; tabela completa em `reports/busca_hiperparametros.csv`).

Todas as 12 combinações ficam próximas do teto (diferenças de poucos centésimos de ponto percentual), porque a fronteira entre as classes é simples e gerada com ruído normal pequeno. A busca escolhe uma configuração reprodutível; não há evidência de que uma sintonia fina adicional mude a conclusão. O tempo de treino por fold é de poucos segundos em CPU, então a grade de 12 combinações × 5 folds (60 ajustes) é viável e reprodutível.

## 5. Avaliação final no conjunto de teste

| Métrica | LightGBM (teste) | Baseline: prior | Baseline: regressão logística |
| --- | --- | --- | --- |
| Acurácia | 99,70% | 34,27% | 99,62% |
| Acurácia balanceada | 99,70% | 33,33% | 99,62% |
| F1 macro | 0,9970 | 0,1702 | 0,9962 |
| F1 ponderado | 0,9970 | 0,1750 | 0,9963 |
| Precisão macro | 99,70% | 11,43% | 99,62% |
| Revocação macro | 99,70% | 33,33% | 99,62% |
| Log loss | 0,0084 | 1,0984 | 0,0087 |
| ROC-AUC macro (one-vs-rest) | 0,99998 | 0,50000 | 0,99998 |
| PR-AUC macro (one-vs-rest) | 0,99996 | 0,33333 | 0,99996 |
| Erros | 12 / 4.000 | 2629 / 4.000 | 15 / 4.000 |

| Classe | Suporte | Previstos | TP | FP | FN | TN | Precisão | Revocação | F1 | Especificidade | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ambivertido | 1.315 | 1.323 | 1.313 | 10 | 2 | 2.675 | 99,24% | 99,85% | 0,9955 | 99,63% | 0,99996 | 0,99991 |
| Extrovertido | 1.371 | 1.367 | 1.366 | 1 | 5 | 2.628 | 99,93% | 99,64% | 0,9978 | 99,96% | 0,99999 | 0,99999 |
| Introvertido | 1.314 | 1.310 | 1.309 | 1 | 5 | 2.685 | 99,92% | 99,62% | 0,9977 | 99,96% | 0,99998 | 0,99997 |

No teste de 4.000 registros, o LightGBM erra apenas 12 (0,30%) e obtém acurácia 99,70% e F1 macro 0,9970. O baseline de prior acerta 34,27% (sempre a classe majoritária) e tem F1 macro 0,1702; a regressão logística chega a 99,62% e F1 macro 0,9962. O LightGBM empata em acurácia (diferença de 0,08 pontos percentuais) e empata tecnicamente com a regressão logística (diferença de 0,0008 em F1 macro). A matriz de confusão está em `figuras/05_matriz_confusao.png`; curvas ROC/PR one-vs-rest em `figuras/06_curvas_roc_pr.png`; precisão/revocação/F1 por classe em `figuras/07_metricas_por_classe.png`.

A acurácia balanceada é idêntica à acurácia dentro do arredondamento porque as classes são equilibradas e o modelo não favorece uma classe majoritária. O log loss muito baixo indica probabilidades quase saturadas em 0/1 — reflexo de uma fronteira sintética muito bem separada, não de calibração validada em dados reais. Os raros erros ficam na região de sobreposição das normais, como mostram as distribuições da figura 03.

## 6. Interpretação do modelo

### 6.1 Importância das features

| Feature | Importância nativa (gain, normalizada) |
| --- | --- |
| Gosto por festas | 0,4378 |
| Preferência por solidão | 0,1126 |
| Busca por emoção | 0,0818 |
| Falar em público | 0,0798 |
| Energia social | 0,0798 |
| Tagarelice | 0,0761 |
| Hábito de leitura | 0,0229 |
| Liderança | 0,0196 |
| Reflexão profunda | 0,0177 |
| Conforto em grupo | 0,0177 |
| Apetite a risco | 0,0174 |
| Espírito aventureiro | 0,0140 |
| Interesse por esportes | 0,0037 |
| Preferência por rotina | 0,0033 |
| Velocidade de decisão | 0,0033 |

| Feature | Queda média no F1 macro | Desvio |
| --- | --- | --- |
| Gosto por festas | 0,03037 | 0,00124 |
| Tagarelice | 0,00815 | 0,00109 |
| Busca por emoção | 0,00781 | 0,00057 |
| Falar em público | 0,00631 | 0,00120 |
| Preferência por solidão | 0,00622 | 0,00064 |
| Energia social | 0,00441 | 0,00084 |
| Hábito de leitura | 0,00234 | 0,00105 |
| Espírito aventureiro | 0,00221 | 0,00074 |
| Conforto em grupo | 0,00211 | 0,00038 |
| Liderança | 0,00206 | 0,00048 |
| Reflexão profunda | 0,00181 | 0,00069 |
| Apetite a risco | 0,00169 | 0,00056 |
| Uso de redes sociais | 0,00100 | 0,00028 |
| Interesse por esportes | 0,00084 | 0,00030 |
| Velocidade de decisão | 0,00075 | 0,00027 |

A figura `figuras/08_importancias.png` compara a importância nativa de ganho com a permutação no teste. As features que mais derrubam o F1 macro quando embaralhadas são `party_liking`, `alone_time_preference`, `excitement_seeking`, `public_speaking_comfort`. A importância de ganho concentra-se em `party_liking`, `alone_time_preference`, `public_speaking_comfort`, `social_energy`, `excitement_seeking` e `talkativeness`; `reading_habit`, `deep_reflection`, `group_comfort`, `leadership` e `risk_taking` formam o segundo bloco. As features com eta² perto de zero (`emotional_stability`, `stress_handling`, `creativity`, `curiosity`, `empathy`) aparecem no fim das duas listas, com importância de permutação nula ou negativa (ruído). A redundância entre features correlacionadas faz a importância de ganho se dividir entre elas; a permutação é a leitura mais confiável para contribuição preditiva.

### 6.2 O que o modelo aprendeu — e o que não aprendeu

O LightGBM aprendeu uma fronteira suave entre três nuvens gaussianas centradas em perfis sociais opostos e num perfil intermediário. Como as médias das classes estão separadas por vários desvios-padrão em um grande número de features correlacionadas, uma combinação linear já resolve quase todo o problema: a regressão logística chega a 99,62% de acurácia, contra 99,70% do LightGBM. O ganho do modelo de árvores é marginal e pode ser apenas o ajuste de interações leves entre features; em termos práticos, o ensemble não é indispensável para este dataset. Além disso, as árvores não descobriram 'tipos de personalidade': apenas reproduziram a receita sintética de médias por classe. `party_liking`, por exemplo, tem eta² 0,7428 e é a variável mais importante; `emotional_stability`, `stress_handling` e `creativity` foram geradas com médias praticamente idênticas nas três classes e não contribuem.

## 7. Limitações e recomendações

- **Dataset sintético:** as classes foram geradas por médias específicas e ruído normal. A alta acurácia mede a separação artificial das nuvens, não a capacidade de reconhecer personalidade humana.
- **Sem validade psicológica:** `personality_type` não é um diagnóstico ou teste psicométrico validado; os nomes das features são rótulos descritivos, não construtos medidos em pessoas reais.
- **Quase linearmente separável:** a regressão logística praticamente empata com o LightGBM; um modelo mais simples seria preferível em custo, interpretabilidade e manutenção.
- **Features redundantes:** 108 pares têm |r| > 0,5 e 2 pares têm |r| > 0,7; 29 features representam poucos fatores latentes.
- **Features sem sinal:** `emotional_stability`, `stress_handling`, `creativity`, `curiosity` e `empathy` têm eta² baixo e foram mantidas apenas por requisito do enunciado; em um modelo enxuto seriam candidatas a remoção.
- **Avaliação única:** um holdout de 4.000 registros com uma semente; não há validação temporal, externa nem intervalos de confiança. Os 12 erros do LightGBM no teste não sustentam comparações finas entre modelos.
- **Balanceamento idealizado:** as classes são quase uniformes e não há nulos ou outliers; dados reais teriam desbalanceamento, ruído de rótulo, valores ausentes e drift.
- **Probabilidades não calibradas:** o log loss baixo reflete saturação artificial das probabilidades; antes de qualquer uso decisório seria necessário calibrar (Platt/isotônica) e validar em dados externos.
- **Ética e uso responsável:** inferir personalidade de pessoas a partir de traços comportamentais é controverso e pode gerar discriminação em contratação, crédito, seguros ou educação. Este projeto é um exercício técnico com dados sintéticos; não deve ser usado para decidir sobre indivíduos.
- **Próximos passos:** validar em coortes reais com consentimento e instrumentos psicométricos adequados, avaliar fairness e privacidade, calibrar probabilidades, comparar com modelos lineares e usar explicabilidade local (SHAP) apenas em contexto auditado.

## 8. Reprodutibilidade

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,notebook]"
personalidade resumo
personalidade treinar
personalidade relatorio
personalidade prever --arquivo exemplos/perfil_extrovertido.json
pytest
ruff check .
```

Artefatos gerados: `reports/relatorio.md`, `reports/metricas.json`, `reports/busca_hiperparametros.csv`, `reports/metricas_por_classe.csv`, `reports/medias_por_classe.csv`, `reports/etas_quadrado.csv`, `reports/importancias_lightgbm.csv`, `reports/importancias_permutacao.csv`, `reports/predicoes_teste.csv` e `reports/figuras/` (8 PNGs). O modelo treinado é salvo em `models/modelo.joblib` com `models/model_card.json` por `personalidade treinar`.

## 9. Conclusão

O LightGBM multiclasse com as 29 features atinge acurácia 99,70%, F1 macro 0,9970, log loss 0,0084 e ROC-AUC macro 0,99998 no teste, errando 12 de 4.000 registros. O resultado é excelente como exercício de pipeline, mas precisa ser lido com honestidade: o dataset é sintético e quase linearmente separável; uma regressão logística chega a 99,62% de acurácia e 0,9962 de F1 macro, então o LightGBM agrega muito pouco. O valor do projeto está em mostrar o ciclo completo — validação, EDA, baselines, busca de hiperparâmetros, avaliação por classe, interpretabilidade e comunicação crítica — e em deixar explícito que altas métricas em dados sintéticos não autorizam inferir personalidade de pessoas reais.

## Figuras

### balanceamento

![balanceamento](figuras/01_balanceamento.png)

### medias

![medias](figuras/02_medias_por_classe.png)

### distribuicoes

![distribuicoes](figuras/03_distribuicoes_chave.png)

### eta

![eta](figuras/04_eta_quadrado.png)

### matriz

![matriz](figuras/05_matriz_confusao.png)

### curvas

![curvas](figuras/06_curvas_roc_pr.png)

### metricas

![metricas](figuras/07_metricas_por_classe.png)

### importancias

![importancias](figuras/08_importancias.png)
