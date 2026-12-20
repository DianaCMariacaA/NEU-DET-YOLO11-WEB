
# NEU-DET | YOLO11n

Aplicación web para la detección y análisis de defectos superficiales en acero mediante un modelo YOLO11n entrenado con el dataset NEU-DET.

## Objetivo

Desarrollar una herramienta interactiva que permita detectar defectos superficiales en imágenes de acero y consultar los resultados experimentales del modelo YOLO11n.

## Clases de defectos

El modelo identifica seis categorías:

- Crazing
- Inclusion
- Patches
- Pitted surface
- Rolled-in scale
- Scratches

## Funcionalidades

La aplicación está organizada en tres secciones:

### 1. Detección

- Carga de imágenes en formatos JPG, JPEG y PNG.
- Detección de defectos mediante YOLO11n.
- Ajuste del umbral de confianza.
- Visualización comparativa de la imagen original y procesada.
- Consulta de clases detectadas y niveles de confianza.
- Medición del tiempo de procesamiento.

### 2. Evaluación del modelo

- Consulta de métricas de evaluación en Test.
- Visualización de Precision, Recall, F1-score y mAP.
- Métricas de localización y estimación de áreas.
- Rendimiento computacional.
- Análisis de métricas por clase.
- Visualización de la matriz de confusión.

### 3. Información del modelo

- Descripción de la arquitectura.
- Resultados de optimización de hiperparámetros mediante Optuna.
- Información del entrenamiento final.
- Condiciones experimentales.
- Distribución del dataset.

## Dataset

Se utiliza la versión E0 del conjunto de datos NEU-DET, organizada en tres particiones:

| Conjunto | Imágenes | Objetos |
|---|---:|---:|
| Train | 1440 | 3335 |
| Validation | 180 | 426 |
| Test | 180 | 428 |

## Tecnologías

- Python
- Streamlit
- Ultralytics YOLO11n
- Pandas
- Plotly

## Estructura del proyecto

```text
NEU-DET-YOLO11-WEB/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   └── yolo11n/
│       └── best.pt
├── data/
│   └── results/
└── assets/
    └── YOLO11n_confusion_matrix.png
```

## Despliegue

La aplicación está preparada para su publicación mediante:

- GitHub como repositorio del proyecto.
- Streamlit Community Cloud como plataforma de despliegue.

El archivo `requirements.txt` contiene las dependencias necesarias para instalar el entorno de ejecución.

## Modelo

Se utiliza el checkpoint final `best.pt` correspondiente al entrenamiento de YOLO11n sobre NEU-DET E0.
