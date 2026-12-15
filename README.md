# Modelos de Ensamble Aplicados a la Focalización de Pobreza en Perú y Puno (ENAHO 2024)

**Exposición de Curso — Semana 5: Modelos de Ensamble**  
- **Estudiante:** CAPIA TINTAYA HARRISON  
- **Código:** `221301` (N.º 5)  
- **IDE:** Positron + Python 3.12  
- **Repositorio:** https://github.com/Hacapoxd/focalizacion_de_pobreza  
- **Video en YouTube:** https://youtu.be/LhsXgmWyv_M

---

## 1. Descripción del Proyecto
Este proyecto aplica y compara **6 algoritmos de modelos de ensamble** frente a un **Árbol de Decisión base** para predecir la pobreza monetaria en hogares del Perú, con énfasis en el departamento de **Puno**, utilizando microdatos reales de la **Encuesta Nacional de Hogares (ENAHO 2024)** del INEI.

Siguiendo un enfoque realista de focalización social (tipo **SISFOH**), los modelos utilizan exclusivamente **26 variables estructurales observables** de la vivienda, servicios básicos, Necesidades Básicas Insatisfechas (NBI) y composición del hogar, **excluyendo ingresos y gastos** para evitar fuga de datos (*data leakage*).

- **Total de hogares integrados (Módulo 01 + Módulo 34):** `33,691` (Perú) | `1,123` (Puno, UBIGEO `21`)
- **Tasa de pobreza monetaria muestral:** `20.22%` en Perú vs. `34.82%` en Puno (`41.07%` en Puno rural)

---

## 2. Resultados Comparativos

### Test Nacional (Perú)
| Modelo | CV5 ROC-AUC | ROC-AUC | F1-Score | Recall | Precision | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Árbol de Decisión (Base) | 0.7847 | 0.7840 | 0.4954 | 0.7107 | 0.3802 | 0.7074 |
| Bagging | 0.8122 | 0.8089 | 0.5212 | 0.6894 | 0.4190 | 0.7440 |
| Random Forest | 0.8187 | 0.8177 | 0.5284 | 0.7298 | 0.4142 | 0.7368 |
| Gradient Boosting | 0.8277 | 0.8261 | 0.4277 | 0.3289 | 0.6112 | 0.8221 |
| **XGBoost** | **0.8278** | **0.8301** | **0.5379** | 0.7687 | 0.4137 | 0.7330 |
| LightGBM | 0.8261 | 0.8272 | 0.5369 | 0.7643 | 0.4138 | 0.7335 |
| Stacking (RF+XGB+LGBM) | 0.8277 | 0.8287 | 0.5348 | **0.7724** | 0.4090 | 0.7284 |

### Test Regional (Puno)
| Modelo | ROC-AUC | F1-Score | Recall | Precision | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Árbol de Decisión (Base) | 0.6270 | 0.5150 | 0.7692 | 0.3871 | 0.4978 |
| Bagging | 0.7234 | 0.5806 | 0.6923 | 0.5000 | 0.6533 |
| Random Forest | 0.7411 | 0.5951 | 0.7821 | 0.4803 | 0.6311 |
| Gradient Boosting | 0.7375 | 0.5113 | 0.4359 | **0.6182** | **0.7111** |
| **XGBoost** | **0.7503** | **0.5956** | 0.8590 | 0.4558 | 0.5956 |
| LightGBM | 0.7334 | 0.5887 | **0.8718** | 0.4444 | 0.5778 |
| Stacking (RF+XGB+LGBM) | 0.7430 | 0.5841 | 0.8462 | 0.4459 | 0.5822 |

![Comparación de modelos](outputs/figures/04_comparacion_modelos.png)
![Importancia de variables](outputs/figures/07_importancia_variables.png)
![Umbral Precision vs Recall](outputs/figures/08_umbral_precision_recall.png)
![Perfil de errores en Puno](outputs/figures/09_perfil_errores_puno.png)
![OOB y Permutación](outputs/figures/10_oob_y_permutacion.png)
![Demo 3 hogares Puno](outputs/figures/11_demo_hogares_puno.png)
![Curva sobreajuste Boosting](outputs/figures/12_curva_sobreajuste_boosting.png)

---

## 3. Instrucciones de Reproducción

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/Hacapoxd/focalizacion_de_pobreza.git
   cd focalizacion_de_pobreza
   ```

2. **Crear entorno virtual e instalar dependencias:**
   ```bash
   python -m venv .venv
   # En Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Ejecutar el pipeline completo de Data Science:**
   ```bash
   python src/download_data.py        # Descarga ENAHO 2024 (Módulo 01 y 34) desde INEI
   python src/clean_data.py           # Integra y limpia 33,691 hogares
   python src/eda.py                  # Genera gráficos exploratorios Perú vs Puno
   python src/features.py             # Construye 26 variables estructurales
   python src/train_models.py         # Entrena y compara los 7 modelos
   python src/threshold_and_errors.py # Optimiza umbrales y analiza errores en Puno
   python src/course_alignment.py     # OOB, importancia por permutación, AdaBoost y parada temprana
   python src/demo_hogares_puno.py    # Simulación con 3 hogares reales de Puno
   python src/boosting_overfitting.py # Curva de sobreajuste de Boosting
   ```

4. **Abrir la demostración interactiva en Positron:**
   - Abrir la carpeta del proyecto en **Positron**.
   - Seleccionar el intérprete `.venv` y ejecutar `notebooks/exposicion_modelos_ensamble.ipynb`.

---

## 4. Estructura del Repositorio
```text
├── data/
│   ├── raw/                  # Microdatos crudos INEI (ignorados en Git; descargables con src/download_data.py)
│   └── processed/            # Bases limpias y con ingeniería de variables
├── docs/
│   ├── generate_pdf.py       # Generador de ficha PDF de 1 página
│   └── entrega_exposicion_221301.pdf
├── notebooks/
│   └── exposicion_modelos_ensamble.ipynb
├── outputs/
│   ├── figures/              # Gráficos comparativos y de importancia de variables
│   ├── feature_importance.csv
│   ├── metrics_nacional.csv
│   └── metrics_puno.csv
├── slides/
│   └── diapositivas_modelos_ensamble.html
├── src/
│   ├── download_data.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── features.py
│   └── train_models.py
├── requirements.txt
└── README.md
```
