# 🏢 EcoSense IoT — Predição de Ocupação Ambiental com Machine Learning

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2.2-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5.2-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Conclu%C3%ADdo-2EA44F?style=for-the-badge)

Pipeline completo (End-to-End) de Ciência de Dados e Machine Learning desenvolvido para prever em tempo real a ocupação de salas técnicas e escritórios corporativos (`0 = Desocupado`, `1 = Ocupado`) a partir de sensores ambientais IoT.

---

## 🎯 Contexto e Problema de Negócio

Sistemas prediais de iluminação e climatização (HVAC) frequentemente operam em horários fixos ou dependem de sensores de presença infravermelhos passivos (PIR), que falham quando os ocupantes permanecem imóveis.

* **Objetivo:** Utilizar variáveis ambientais contínuas (temperatura, umidade, luminosidade e concentração de CO2) para classificar automaticamente o estado de ocupação da sala.
* **Impacto Esperado:** Redução do desperdício energético em períodos ociosos sem comprometer o conforto dos colaboradores (priorizando alto *Recall* para evitar desligamentos indevidos com pessoas no ambiente).

---

## 🗂️ Estrutura do Repositório

```text
predicao-ocupacao-iot/
├── data/
│   └── occupancy_completo.csv        # Base consolidada (20.560 registros brutos)
├── notebooks/
│   └── pipeline_ocupacao_iot.ipynb   # Notebook completo estruturado em 7 fases
├── .gitignore                        # Exclusão de ambientes virtuais e arquivos temporários
├── requirements.txt                  # Dependências pinadas para reprodutibilidade
└── README.md                         # Documentação técnica do projeto
```

---

## 📊 Dicionário de Dados

Base pública *Occupancy Detection* (UCI Machine Learning Repository), com leituras realizadas entre **02/02/2015 e 18/02/2015**:

| Variável | Tipo | Descrição | Papel no Pipeline |
| :--- | :---: | :--- | :---: |
| `date` | `datetime` | Timestamp da leitura do sensor | Removida na Fase 1 (evitar vazamento temporal) |
| `Temperature` | `float64` | Temperatura ambiente em graus Celsius (°C) | Preditora |
| `Humidity` | `float64` | Umidade relativa do ar (%) | Preditora |
| `Light` | `float64` | Nível de iluminação ambiente em Lux | Preditora |
| `CO2` | `float64` | Concentração de dióxido de carbono em ppm | Preditora |
| `HumidityRatio` | `float64` | Razão de umidade derivada de temperatura e umidade relativa | Preditora |
| `razao_co2_luz` | `float64` | Feature criada: `CO2 / (Light + 1)` | Preditora (Feature Engineering) |
| `Occupancy` | `int64` | Estado real da sala (`0` = Desocupada, `1` = Ocupada) | **Variável Alvo (`y`)** |

---

## 🔬 Metodologia (Pipeline em 7 Fases)

1. **Fase 1 — Análise Exploratória (EDA):** Inspeção de dimensões (`20.560 x 7`), tipos, resumo estatístico, 3 gráficos analíticos (histogramas, barras da variável alvo e matriz de correlação). Identificado desbalanceamento natural (**76,9%** desocupado vs. **23,1%** ocupado) e forte correlação de `Light` (r = 0,91), `Temperature` (r = 0,56) e `CO2` (r = 0,50).
2. **Fase 2 — Limpeza e Tratamento (Data Prep):** Verificação de nulos (`0` ausentes; estratégia definida de imputação pela **Mediana** devido à assimetria e outliers). Remoção de **1.441 vetores duplicados** após descarte de `date` (base limpa com **19.119 registros**). Outliers analisados via boxplots e IQR e **mantidos** por representarem condições físicas legítimas de ocupação.
3. **Fase 3 — Feature Engineering:** Criação da variável `razao_co2_luz = CO2 / (Light + 1)` sem erros ou nulos, combinando acúmulo de CO2 com iluminação para distinguir salas iluminadas pelo sol de salas ocupadas.
4. **Fase 4 — Divisão Treino/Teste:** Separação estratificada em **80% treino (15.295)** e **20% teste (3.824)** com `stratify=y` e `random_state=42`, executada antes do escalonamento para prevenir *Data Leakage*.
5. **Fase 5 — Escalonamento (`StandardScaler`):** Aplicado com `fit_transform()` apenas no treino e `transform()` no teste exclusivamente para o **KNN** (sensível a distâncias). A **Árvore de Decisão** recebeu os dados originais por ser imune à diferença de escala.
6. **Fase 6 — Ajuste de Hiperparâmetros e Overfitting:**
   * **KNN (`K = 3, 5, 7, 9`):** `K=5` atingiu a maior acurácia no teste (**99,48%**) com máxima estabilidade (diferença de `-0,02 p.p.` entre treino e teste).
   * **Árvore de Decisão (`max_depth = 3, 5, 10, None`):** `max_depth=None` apresentou **overfitting** claro (`100,00%` no treino vs. `99,16%` no teste, diferença de `0,84 p.p.`), enquanto `max_depth=3` foi a mais estável (`0,07 p.p.`).
7. **Fase 7 — Avaliação e Veredito Final:** Comparação via Acurácia, Precisão, Recall, F1-Score e Matrizes de Confusão no conjunto de teste.

---

## 📈 Resultados Comparativos (Conjunto de Teste — 3.824 amostras)

| Modelo | Acurácia | Precisão (Classe 1) | Recall (Classe 1) | F1-Score (Classe 1) | Falsos Positivos | Falsos Negativos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **🏆 KNN (`K=5`, escalonado)** | **99,48%** | **98,64%** | **99,26%** | **0,9895** | **13** | **7** |
| **Árvore de Decisão (`max_depth=5`)** | 98,85% | 96,51% | 98,95% | 0,9771 | 34 | 10 |

### 🏆 Modelo Campeão
O **KNN (`K=5`)** foi escolhido para o sistema de automação predial por entregar maior acurácia (**99,48%**), maior equilíbrio entre precisão e sensibilidade (**F1-Score = 0,9895**), menor taxa de falsos alarmes (**13** vs. **34**) e ausência de sobreajuste.

---

## 🚀 Melhorias Futuras

* **Validação Cruzada Temporal (`TimeSeriesSplit`):** Avaliar os modelos respeitando a ordem cronológica das medições para simular ainda mais fielmente o ambiente de produção.
* **Testes com Modelos Ensemble:** Comparar o KNN campeão com algoritmos como *Random Forest*, *XGBoost* e *LightGBM*.
* **Pipeline Automatizado (`sklearn.pipeline.Pipeline`):** Encapsular `StandardScaler` e `KNeighborsClassifier` em um único objeto serializável (`joblib`) para integração via API REST com sensores IoT em tempo real.

---

## 🌿 Fluxo de Versionamento (Git Flow)

* `main`: Versão final estável do projeto.
* `develop`: Branch de integração contínua das etapas validadas.
* `feature/fase1-eda`: Carga dos dados e análise exploratória.
* `feature/fase2-limpeza`: Remoção de duplicados e diagnóstico de outliers.
* `feature/fase3-modelagem`: Feature engineering, modelagem e métricas comparativas.
* `feature/fase6-hiperparametros`: Ajuste de hiperparâmetros, análise de overfitting e justificativas técnicas.
* `feature/readme-docs`: Documentação completa no `README.md`.

---

## ⚙️ Como Executar Localmente

1. **Clone o repositório:**
   ```bash
   git clone [https://github.com/Juyuria/predicao-ocupacao-iot.git](https://github.com/Juyuria/predicao-ocupacao-iot.git)
   cd predicao-ocupacao-iot
   ```
2. **Crie e ative um ambiente virtual (opcional):**
   ```bash
   py -m venv .venv
   source .venv/Scripts/activate  # Windows (Git Bash)
   ```
3. **Instale as dependências:**
   ```bash
   py -m pip install -r requirements.txt
   ```
4. **Execute o notebook:**
   Abra `notebooks/pipeline_ocupacao_iot.ipynb` no VS Code ou Jupyter e clique em **Run All**.

---

## 👩‍💻 Autoria

**Juliana Matsuda**  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/julianamatsuda)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/Juyuria)