# Proyecto Final · Deep Learning

**Estudiante:** Alessandro Alecio  
**Carnet:** 21001224

## Descripción

Implementación en PyTorch de las tres arquitecturas fundamentales de redes neuronales, cada una sobre un problema y un dataset distintos de Kaggle.

| Notebook | Arquitectura | Pregunta | Resultado en test | Pérdida final |
|---|---|---|---|---|
| [`01_MLP.ipynb`](01_MLP.ipynb) | Perceptrón multicapa | ¿Qué tipo de carrocería tiene un carro según sus especificaciones? | **85.2 %** accuracy · F1 macro 0.844 | 0.479 (test) |
| [`02_CNN.ipynb`](02_CNN.ipynb) | Red convolucional | ¿Quién es ese Pokémon? (150 clases) | **93.0 %** accuracy · top-5 98.6 % | 0.467 (test) |
| [`03_RNN.ipynb`](03_RNN.ipynb) | Red recurrente (BiLSTM) | ¿Esta reseña de Steam recomienda el juego? | **90.6 %** accuracy · ROC AUC 0.967 | 0.233 (validación) |

La pérdida es la entropía cruzada (binaria en la RNN). Sus valores no se comparan entre notebooks porque cada problema tiene distinto número de clases. En la RNN se reporta la de validación porque el notebook no calcula la pérdida en test.

Cada notebook recorre todo el proceso, desde la exploración de los datos hasta el análisis de los resultados.

## Datasets

Los notebooks los descargan automáticamente con `kagglehub` (son públicos y no requieren credenciales). No se incluyen en el repositorio.

| | MLP | CNN | RNN |
|---|---|---|---|
| Dataset | [Car Specification Dataset 1945-2020](https://www.kaggle.com/datasets/jahaidulislam/car-specification-dataset-1945-2020) | [7,000 Labeled Pokemon](https://www.kaggle.com/datasets/lantian773030/pokemonclassification) | [Steam Reviews](https://www.kaggle.com/datasets/andrewmvd/steam-reviews) |
| Tipo | Tabular | Imágenes | Texto |
| Tamaño original | 70 823 filas, 78 columnas | 6 837 archivos | 6 417 106 reseñas |
| Usado tras limpiar | 50 043 filas, 32 variables | 6 808 imágenes | 4 409 835 reseñas (muestra de 560 000) |
| Clases | 8 | 150 | 2 |
| Train / val / test | 35 206 / 7 359 / 7 478 | 4 762 / 1 023 / 1 023 | 400 000 / 40 000 / 40 000 (+ 2 tests de 40 000) |
| Licencia | CC0 | © autores originales de las imágenes (uso académico) | CC BY-NC 4.0 |

* **Carros:** especificaciones reales (dimensiones, motor, peso, frenos…). Retos: muchos faltantes, decimales con coma, una columna que revela la respuesta y muchas versiones casi idénticas del mismo carro.
* **Pokémon:** arte oficial, capturas, peluches y dibujos de la primera generación. Retos: pocas imágenes por clase, archivos ilegibles, duplicados y etiquetas contradictorias.
* **Reseñas de Steam:** texto escrito por jugadores, etiquetado por ellos mismos. Retos: 82 % positivas, millones de textos repetidos o plantillas, jerga y sarcasmo.

## Modelos y resultados

### 1. MLP: tipo de carrocería

* **Modelo final:** entrada de 93 variables → 256 → 128 → 8 clases, con BatchNorm, ReLU y Dropout (58 760 parámetros).
* **Entrenamiento:** entropía cruzada con *label smoothing*, AdamW, `OneCycleLR`, 60 épocas, mejor checkpoint por F1 de validación.
* **División:** por generación del carro, para que no haya versiones gemelas entre entrenamiento y test.

| Modelo (test) | Accuracy | F1 macro |
|---|---|---|
| Clase mayoritaria | 24.6 % | 0.049 |
| Lineal (baseline) | 78.1 % | 0.760 |
| **MLP 256-128** | **85.2 %** | **0.844** |

Pérdida final del MLP en test: 0.479 (entropía cruzada), con el modelo de la época 59 de 60.

La forma de dividir los datos cambia mucho el resultado:

| División | Accuracy test |
|---|---|
| Aleatoria por filas (tiene fuga de información) | 92.8 % |
| **Por generación (reportada)** | **85.2 %** |
| Por modelo completo (la más exigente) | 74.8 % |

Pickup, SUV y Minivan son las clases más fáciles (F1 ≥ 0.93); Coupé y Convertible las más difíciles (F1 ≈ 0.68).

![Matriz de confusión del MLP](figuras/mlp_matriz_confusion.png)

### 2. CNN: 150 Pokémon

* **Modelo final (entrenado desde cero):** *PokeResNet*, una red residual propia de 4 etapas (64-128-256-512 canales), *global average pooling* y 11.3 millones de parámetros.
* **Entrenamiento:** *data augmentation* en GPU, MixUp/CutMix, *label smoothing*, AdamW, `OneCycleLR`, precisión mixta, 400 épocas.
* **Comparación:** ResNet-18 pre-entrenada en ImageNet. **Pre-entrenado:** todas las capas convolucionales. **Implementado y entrenado aquí:** la capa final de 150 salidas y el *fine-tuning*.

| Modelo (test) | Accuracy | Top-5 | F1 macro | Pérdida |
|---|---|---|---|---|
| A · CNN simple | 58.8 % | 81.6 % | 0.577 | 2.719 |
| B · CNN simple + augmentation | 72.7 % | 90.5 % | 0.719 | 1.234 |
| C · PokeResNet + augmentation | 81.2 % | 94.3 % | 0.809 | 0.771 |
| **D · PokeResNet + aug + MixUp/CutMix** | **93.0 %** | **98.6 %** | **0.927** | **0.467** |
| Transfer learning (ResNet-18) | 95.1 % | 99.2 % | 0.948 | 0.550 |

![Experimentos de la CNN](figuras/cnn_experimentos.png)

### 3. RNN: sentimiento en reseñas de Steam

* **Modelo final:** Embedding (30 000 × 128) → LSTM bidireccional de 2 capas (128 unidades) → *max + mean pooling* → capa densa (4.5 millones de parámetros).
* **Secuencias:** hasta 200 tokens (150 iniciales + 50 finales), *padding* ignorado con `pack_padded_sequence`.
* **Entrenamiento:** entropía cruzada binaria, AdamW, *gradient clipping*, *early stopping*.

| Modelo | Accuracy validación |
|---|---|
| Promedio de embeddings (sin orden) | 86.9 % |
| RNN simple | 86.9 % |
| TF-IDF + regresión logística | 89.7 % |
| LSTM | 89.7 % |
| GRU | 90.1 % |
| **BiLSTM 2 capas + pooling** | **90.7 %** |

Pérdida final de la BiLSTM, en su mejor época (la 6): entrenamiento 0.225, validación 0.233 (entropía cruzada binaria).

| Test (modelo final) | Accuracy BiLSTM | Accuracy TF-IDF |
|---|---|---|
| Juegos vistos (balanceado) | 90.6 % | 89.6 % |
| **Juegos nunca vistos** (balanceado) | **90.9 %** | 89.9 % |
| Juegos vistos (proporción real, 82 % positivas) | 89.6 % | 89.3 % |

La red generaliza a juegos que nunca vio: aprendió a reconocer sentimiento y no solo juegos.

![La red leyendo palabra por palabra](figuras/rnn_palabra_por_palabra.png)

## Estructura del repositorio

```
├── 01_MLP.ipynb              # Perceptrón multicapa
├── 02_CNN.ipynb              # Red convolucional
├── 03_RNN.ipynb              # Red recurrente
├── results/                  # Métricas finales en JSON
├── figuras/                  # Gráficas usadas en este README
└── requirements.txt
```

Al ejecutar se crean además `data/` (datasets), `checkpoints/` (modelos entrenados) y `runs/` (registros de TensorBoard), que no se suben a GitHub.

## Entorno de ejecución

Los tres notebooks se ejecutaron en una computadora local (no en Google Colab). Las salidas guardadas en cada uno (tablas, gráficas y métricas) corresponden a esas ejecuciones, por lo que los resultados se pueden revisar sin volver a ejecutar nada.

| Componente | Especificación utilizada |
|---|---|
| Sistema operativo | Windows 11 Home |
| Procesador | Intel Core i7-14700F |
| Memoria RAM | 32 GB |
| GPU | NVIDIA GeForce RTX 4070 SUPER (12 GB), controlador 616.64 |
| Python | 3.12.10 |
| PyTorch | 2.11.0 con CUDA 12.8 |
| Espacio en disco | ≈ 7.5 GB (entorno virtual 4.8 GB + datasets 2.5 GB) |

Las versiones del resto de librerías están en [`requirements.txt`](requirements.txt). Esta es la configuración usada, no un mínimo requerido (el mínimo no se midió). Solo se probó en Windows.

### Sobre Google Colab

Los notebooks no se han probado en Google Colab y están preparados para ejecutarse en local. Para usarlos en Colab hay que considerar:

* Colab no incluye `torchinfo`: sin ejecutar antes `%pip install torchinfo`, los notebooks se detienen en la primera celda de código.
* Hay que seleccionar un entorno de ejecución con GPU.
* Colab usa otras versiones de Python y de las librerías, así que podrían aparecer diferencias en los resultados o errores no detectados aquí.
* El notebook de la RNN carga 6.4 millones de reseñas en memoria y podría superar la RAM de la versión gratuita (no se midió su consumo).

## Instalación y ejecución

Requisitos: Python 3.12 y, muy recomendable, una GPU NVIDIA.

```bash
git clone https://github.com/SebastianAlecio/deep-learning-project-2026.git
cd deep-learning-project-2026

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

pip install -r requirements.txt
jupyter lab
```

Abre cada notebook y selecciona Run → Run All Cells. Son independientes entre sí y deben ejecutarse desde la carpeta raíz del proyecto.

Para ejecutar uno completo desde la terminal:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_MLP.ipynb
```

Monitoreo del entrenamiento (opcional): `tensorboard --logdir runs`

| Notebook | Descarga aproximada | Tiempo en una RTX 4070 SUPER |
|---|---|---|
| 01_MLP | 2 MB | ≈ 15 min |
| 02_CNN | 440 MB (+ 45 MB de ResNet-18) | ≈ 25 min |
| 03_RNN | 700 MB (2 GB descomprimido) | ≈ 20 min |

Sin GPU el código usa la CPU automáticamente (no se probó así); la CNN y la RNN tardarían muchas horas. Se fijan semillas aleatorias (`SEED = 42`); aun así, con otro hardware o versiones los resultados pueden variar ligeramente.

## Conclusiones y aprendizajes

1. **Revisar los datos:** es tan importante como diseñar la red. En los carros, una columna contenía la respuesta en el 94.6 % de las filas; en Pokémon había la misma imagen con dos etiquetas; en Steam cerca del 16 % de las reseñas eran una plantilla sin opinión.
2. **División de los datos:** la forma de hacerla define lo que se está midiendo. En el MLP, pasar de una división aleatoria a una por modelo baja el accuracy de 92.8 % a 74.8 %.
3. **Baseline:** siempre conviene comparar con uno. Un modelo TF-IDF simple queda a solo un punto de la mejor red recurrente.
4. **Regularización:** pesa mucho cuando hay pocos datos. La CNN propia pasó de 58.8 % a 93.0 % combinando augmentation, arquitectura residual, MixUp/CutMix y un entrenamiento más largo.
5. **Transfer learning:** ahorra tiempo. La red pre-entrenada superó a la mía por unos 2 puntos entrenando una fracción del tiempo.
6. **Celdas con memoria:** sí importan. LSTM y GRU conservan mejor la información lejana que una RNN simple.
7. **Errores:** explican los límites, por ejemplo carrocerías que solo difieren en puertas o techo, evoluciones de Pokémon casi idénticas y reseñas sarcásticas o con opiniones mezcladas.

Cada notebook detalla sus limitaciones y posibles mejoras en la sección 7.

## Referencias

* He et al. (2016), *Deep Residual Learning for Image Recognition*.
* Zhang et al. (2018), *mixup: Beyond Empirical Risk Minimization*.
* Yun et al. (2019), *CutMix: Regularization Strategy to Train Strong Classifiers*.
* Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks*.
* Hochreiter y Schmidhuber (1997), *Long Short-Term Memory*.
* Documentación de [PyTorch](https://pytorch.org/docs/stable/index.html).
