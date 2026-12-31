# Detecção de fraude em cartão de crédito

Notebook em Python que treina e compara modelos para identificar transações fraudulentas e explica as decisões do modelo com SHAP.

## O problema

Cerca de 99,8% das transações da base são normais e apenas 0,17% são fraudes. Um modelo que responda sempre "não é fraude" teria 99,8% de acurácia sem detectar nenhuma fraude. Por isso, a avaliação se concentra na classe de fraude:

- **Recall:** quantas das fraudes reais o modelo encontrou.
- **Precisão:** quantas das transações marcadas como fraude eram mesmo fraude.
- **F1:** equilíbrio entre recall e precisão.
- **PR-AUC:** resume a curva de precisão e recall, mais informativa que a ROC em bases desbalanceadas.

## Base de dados

Lida diretamente pelo link, sem armazenar o arquivo no repositório:
https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

`Time` marca o momento, `Amount` o valor e `Class` a resposta (1 = fraude). As variáveis `V1` a `V28` foram transformadas por PCA para proteger a privacidade.

## Preparação dos dados

1. Criação de `Amount_log` com `np.log1p`, em substituição a `Amount`.
2. Separação de treino (70%) e teste (30%) com `stratify`, mantendo a proporção de fraudes.
3. Padronização com `StandardScaler` dentro do `Pipeline`, ajustada apenas no treino para evitar vazamento de dados.
4. Undersampling e SMOTE aplicados somente no treino.

## Comparação dos modelos (classe fraude)

| Modelo                    |   Limiar |   Recall |   Precisão |    F1 |   PR-AUC |
|:--------------------------|---------:|---------:|-----------:|------:|---------:|
| Logística + Undersampling |      0.3 |    0.899 |      0.029 | 0.056 |    0.547 |
| Logística + SMOTE         |      0.3 |    0.892 |      0.031 | 0.061 |    0.706 |
| Logística + Undersampling |      0.5 |    0.878 |      0.058 | 0.11  |    0.547 |
| Logística + SMOTE         |      0.5 |    0.872 |      0.062 | 0.116 |    0.706 |
| XGBoost (GridSearch)      |      0.3 |    0.831 |      0.496 | 0.621 |    0.786 |
| XGBoost (GridSearch)      |      0.5 |    0.824 |      0.61  | 0.701 |    0.786 |
| Random Forest             |      0.3 |    0.818 |      0.658 | 0.729 |    0.788 |
| XGBoost                   |      0.3 |    0.791 |      0.907 | 0.845 |    0.84  |
| XGBoost                   |      0.5 |    0.777 |      0.943 | 0.852 |    0.84  |
| Random Forest             |      0.5 |    0.764 |      0.837 | 0.799 |    0.788 |
| Regressão Logística       |      0.3 |    0.655 |      0.795 | 0.719 |    0.71  |
| Regressão Logística       |      0.5 |    0.622 |      0.86  | 0.722 |    0.71  |

**Modelo escolhido:** [nome], porque [justificativa considerando recall, precisão e F1].

## Limiar de decisão

Foram comparados os limiares 0,5 e 0,3. Reduzir o limiar tende a encontrar mais fraudes, ao custo de mais alarmes falsos.

**Limiar escolhido:** [valor]. No modelo escolhido, o recall passou de [x] para [y] e a precisão de [x] para [y].

## Busca de hiperparâmetros

`GridSearchCV` no XGBoost, com `n_estimators`, `max_depth` e `scale_pos_weight`, escolhendo pelo recall.
Melhores parâmetros: [colar do notebook].

## O que o SHAP mostrou

- Variáveis com maior peso nas decisões: [ex.: V14, V4...].
- Na transação de fraude analisada, o que mais aumentou a probabilidade foi [variáveis do gráfico waterfall].

Como `V1` a `V28` são componentes de PCA, não é possível associá-las a características reais da transação.

## O que mudei em relação à Expert

- Comparei undersampling e SMOTE na Regressão Logística.
- Levei o Random Forest para o `Pipeline` e testei o limiar de 0,3.
- Incluí `scale_pos_weight` na busca do `GridSearchCV`.
- Comparei todos os modelos em uma única tabela, com PR-AUC.

## Como executar

Abra o notebook pelo botão do Colab e use **Ambiente de execução > Executar tudo**.

## Tecnologias

Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, SHAP e Matplotlib.
