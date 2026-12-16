# Post para o LinkedIn — rascunho

> Ajuste o tom e publique com uma imagem das figuras
> `reports/figuras/04_eta_quadrado.png` ou
> `reports/figuras/08_importancias.png`. Link do repositório:
> https://github.com/diegobelarmino/lightgbm-classificacao-personalidade

---

Acabei o desafio de **ensemble com LightGBM** da Rocketseat usando o dataset
sintético **Introvert, Extrovert & Ambivert Classification** (Kaggle, 20.000
registros, 29 features em escala 0–10, 3 classes).

O objetivo: prever o tipo de personalidade (introversão, extroversão ou
ambiversão) a partir de traços comportamentais como energia social, gosto por
festas, preferência por solidão, tagarelice, leitura, liderança etc.

O que eu fiz:

✅ Validação de qualidade: sem nulos/duplicatas, faixas 0–10, 3 classes
✅ EDA: médias por classe, eta², distribuições, correlações e redundância
✅ `LGBMClassifier` multiclasse com as 29 features, sem padronização
✅ Split estratificado 80/20, `StratifiedKFold(5)` e busca em grade de 12
combinações (60 ajustes)
✅ Métricas: acurácia, F1 macro/ponderado, log loss, ROC-AUC/PR-AUC
one-vs-rest, matriz de confusão e métricas por classe
✅ Dois baselines: prior das classes e regressão logística
✅ Importância nativa e por permutação
✅ Relatório gerado por código, 8 figuras, CLI com predição via JSON, 96 testes,
notebook e CI

Resultados no teste (4.000 registros):

📌 Acurácia / F1 macro: 99,70% / 0,9970
📌 Log loss: 0,0084
📌 ROC-AUC macro: 0,99998
📌 Erros: 12 de 4.000 (0,30%)

Mas o aprendizado mais importante veio dos baselines: **uma regressão logística
simples já atingia 99,62% de acurácia e F1 macro 0,9962** (15 erros contra 12
do LightGBM). O ganho do ensemble foi de apenas 3 erros em 4.000.

Por quê? O dataset é sintético, gerado com médias específicas por classe e
ruído normal — as três classes são quase linearmente separáveis. Além disso, o
sinal está concentrado em poucas features: `party_liking` tem eta² 0,743 e
sozinha responde por grande parte das árvores; `emotional_stability`,
`stress_handling` e `creativity` são praticamente ruído. E 108 dos 406 pares de
features têm correlação acima de 0,5 — muita redundância.

Duas lições que levo:

1. **Sempre compare com um baseline simples.** Sem a regressão logística, 99,7%
   pareceria um resultado de ensemble impressionante; com ela, vemos que o
   LightGBM apenas confirma um problema quase linear.
2. **Métrica alta depende do problema.** Dataset sintético e bem separado não
   diz nada sobre personalidade humana real — e inferir personalidade de pessoas
   levanta questões sérias de ética, privacidade e discriminação. Este projeto é
   um exercício técnico, não um produto de psicometria.

Código, relatório, figuras e notebook:
🔗 https://github.com/diegobelarmino/lightgbm-classificacao-personalidade

#MachineLearning #LightGBM #Classificação #CiênciaDeDados #Python #Rocketseat
#Portfolio #Estatística
