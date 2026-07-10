# Detección de Anomalías Financieras

Proyecto de **Machine Learning** enfocado en la detección de fraude financiero mediante técnicas de **detección de anomalías (anomaly detection)**. Combina enfoques no supervisados, supervisados y de ensemble para identificar transacciones fraudulentas en distintos escenarios del mundo real.

---

## Requisitos

- **Python >= 3.11**
- **[uv](https://docs.astral.sh/uv/)** — gestor de proyectos y entornos virtuales ultrarrápido.

---

## Uso con `uv`

Este proyecto usa `uv` para manejar dependencias y el entorno virtual. Los principales comandos son:

```bash
# Clonar el repositorio y entrar al directorio
cd detectionanomalia

# Crear el entorno virtual e instalar todas las dependencias
uv sync

# Activar el entorno virtual (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Lanzar Jupyter Notebook
uv run jupyter notebook

# O bien, Jupyter Lab
uv run jupyter lab
```

`uv sync` lee el archivo `pyproject.toml` y el `uv.lock` para instalar las versiones exactas de las dependencias (numpy, pandas, scikit-learn, matplotlib, seaborn, jupyter, etc.). No es necesario instalar nada manualmente con `pip`.

---

## Estructura del proyecto

```
detectionanomalia/
├── 1deteccion_anomalias_sin_etiqueta.ipynb
├── deteccion_fraude_financiero.ipynb
├── deteccion_fraude_no_supervisado_paysim.ipynb
├── pyproject.toml
├── uv.lock
├── .python-version
├── bank_transactions.csv
├── creditcard.csv
├── paysim.csv
└── transacciones_priorizadas_revision.csv
```

| Archivo | Descripción |
|---|---|
| `*.ipynb` | Notebooks de Jupyter con los experimentos completos |
| `pyproject.toml` | Configuración del proyecto y dependencias |
| `uv.lock` | Bloqueo de versiones exactas generado por `uv` |
| `.python-version` | Versión de Python requerida (3.11) |
| `*.csv` | Datasets de entrada (Kaggle) |
| `transacciones_priorizadas_revision.csv` | Output generado por el primer notebook con el ranking de anomalías |

---

## Notebooks

### 1. `1deteccion_anomalias_sin_etiqueta.ipynb`

**Detección de anomalías sin etiquetas — Priorización para revisión humana**

- **Objetivo:** Construir un sistema que priorice transacciones para revisión manual en un escenario donde **no existe ninguna etiqueta de fraude** (aprendizaje no supervisado puro). No se busca clasificar binariamente, sino generar un ranking de sospecha.
- **Dataset:** [Bank Transactions Dataset](https://www.kaggle.com/datasets/thuandao/bank-transactions-dataset-for-fraud-detection) (~50,000 transacciones bancarias). No incluye columna de fraude. Si el archivo no está disponible, el notebook genera un dataset sintético equivalente inyectando ~1.5% de comportamientos anómalos.
- **Pipeline:**
  1. **Feature engineering:** Creación de 5 variables contextuales (`time_since_last_tx_h`, `amount_zscore_cuenta`, `es_horario_nocturno`, `ratio_monto_saldo`, `freq_transacciones_cuenta`).
  2. **5 modelos no supervisados:** Isolation Forest, Local Outlier Factor (LOF), One-Class SVM, Elliptic Envelope, Autoencoder (MLPRegressor).
  3. **Ensemble:** Normalización percentil de scores, promedio de rankings y votación por consenso.
  4. **Exportación:** Genera `transacciones_priorizadas_revision.csv` con el ranking final.
- **Hallazgos:** Las anomalías detectadas tienen montos más altos (media $642 vs $291), z-scores de cuenta elevados (0.97 vs -0.02), más intentos de login y mayor ratio monto/saldo. Muchas anomalías se concentran en una misma cuenta (AC00456), sugiriendo un patrón sospechoso focalizado.
- **Conclusión práctica:** Cuando no hay etiquetas, el objetivo cambia de "clasificar" a "priorizar". El consenso entre múltiples modelos reduce falsos positivos y la ingeniería de variables relacionales (comportamiento histórico por cuenta) es más informativa que las variables crudas.

---

### 2. `deteccion_fraude_financiero.ipynb`

**Detección de fraude en tarjetas de crédito — Comparativa supervisado vs. no supervisado**

- **Objetivo:** Comparar el rendimiento de modelos **no supervisados** (anomaly detection) frente a modelos **supervisados** (clasificación) en un dataset real de fraude con tarjetas de crédito, para entender qué se pierde/gana al no disponer de etiquetas.
- **Dataset:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle — Worldline/ULB). 284,807 transacciones, 492 fraudes (0.172%). Variables V1–V28 transformadas con PCA por confidencialidad. Incluye generación de dataset sintético como respaldo.
- **Pipeline:**
  1. **Preprocesamiento:** RobustScaler en `Amount` y `Time`, split estratificado 70/30.
  2. **Modelos no supervisados:** Isolation Forest, LOF, One-Class SVM.
  3. **Modelos supervisados:** Regresión Logística (class_weight balanced), Random Forest (200 árboles, balanced).
  4. **Métricas:** Precisión, Recall, F1, AUC-ROC, AUPRC (crítica para datasets desbalanceados).
- **Resultados:**

  | Modelo | F1 (fraude) | AUC-ROC | AUPRC |
  |---|---|---|---|
  | **Random Forest** (supervisado) | **0.8271** | 0.9480 | **0.8178** |
  | Regresión Logística (supervisado) | 0.1243 | 0.9679 | 0.7042 |
  | **Isolation Forest** (no supervisado) | **0.2648** | **0.9435** | **0.1931** |
  | One-Class SVM (no supervisado) | 0.0835 | 0.9275 | 0.3243 |
  | LOF (no supervisado) | 0.0000 | 0.5403 | 0.0029 |

- **Conclusión:** Random Forest domina cuando hay etiquetas (F1=0.83). Isolation Forest es el mejor no supervisado (F1=0.26). En producción se recomienda **combinar ambos enfoques**: no supervisado para fraudes nuevos/desconocidos, supervisado para patrones conocidos.

---

### 3. `deteccion_fraude_no_supervisado_paysim.ipynb`

**Detección de fraude no supervisado en transacciones de dinero móvil — PaySim**

- **Objetivo:** Detectar fraude en un dataset masivo de ~6.3 millones de transacciones de dinero móvil usando **exclusivamente aprendizaje no supervisado**. La etiqueta `isFraud` existe pero solo se usa al final para evaluar (no se entrena con ella), simulando un escenario real donde no hay fraude etiquetado histórico.
- **Dataset:** [PaySim1](https://www.kaggle.com/datasets/ealaxi/paysim1) (Kaggle). 6,362,620 transacciones simuladas en 744 pasos de tiempo (~30 días). 8,213 fraudes (0.13%). El fraude se concentra en transacciones `TRANSFER` y `CASH_OUT`. Incluye generación de dataset sintético como respaldo.
- **Pipeline:**
  1. **Feature engineering:** Creación de `errorBalanceOrig`, `errorBalanceDest`, `saldoOrigVacio` y `ratioMontoSaldo` — variables que capturan el patrón de "vaciado de cuenta" característico del fraude en PaySim.
  2. **Filtrado:** Solo transacciones `TRANSFER` y `CASH_OUT` (~2.77M registros, donde ocurre el fraude).
  3. **7 modelos no supervisados:** Isolation Forest, LOF, One-Class SVM, Elliptic Envelope, Autoencoder (MLPRegressor), DBSCAN, KMeans (distancia a centroide).
  4. **Evaluación ciega:** AUC-ROC y AUPRC contra la etiqueta `isFraud` real (no usada en entrenamiento).
- **Resultados:**

  | Modelo | AUC-ROC | AUPRC |
  |---|---|---|
  | **Autoencoder** | **0.9075** | **0.2110** |
  | KMeans (distancia a centroide) | 0.8762 | 0.0827 |
  | One-Class SVM | 0.8389 | 0.0691 |
  | Elliptic Envelope | 0.8610 | 0.0272 |
  | Isolation Forest | 0.8546 | 0.0186 |
  | LOF | 0.6066 | 0.0059 |
  | DBSCAN | — | — |

- **Conclusión:** El Autoencoder es el mejor modelo (AUPRC=0.211, AUC-ROC=0.9075). Es viable detectar fraude financiero sin etiquetas mediante detección de anomalías, especialmente con ingeniería de variables que captura inconsistencias de saldos. El enfoque no supervisado es ideal al lanzar un sistema desde cero, antes de acumular fraudes etiquetados.

---

## Dependencias principales

- `jupyter` — Entorno interactivo para ejecutar los notebooks
- `numpy`, `pandas` — Procesamiento y análisis de datos
- `scikit-learn` — Modelos de machine learning (IsolationForest, LOF, OneClassSVM, EllipticEnvelope, DBSCAN, KMeans, MLPRegressor, PCA, métricas)
- `matplotlib`, `seaborn` — Visualización de datos y resultados

Todas las dependencias se instalan automáticamente con `uv sync`.

---
### 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author / Autor

**Diego Ivan Perea Montealegre**

- GitHub: [@diegoperea20](https://github.com/diegoperea20)

---

Created by [Diego Ivan Perea Montealegre](https://github.com/diegoperea20)
