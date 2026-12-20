
import json
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageDraw, ImageFont


# ==================================================
# 1. CONFIGURACIÓN
# ==================================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models/yolo11n/best.pt"

METRICS_FILE = (
    BASE_DIR / "data/results/test_metrics_comparison.json"
)

CLASS_FILE = (
    BASE_DIR / "data/results/YOLO11n_test_per_class.csv"
)

CONFUSION_FILE = (
    BASE_DIR / "assets/YOLO11n_confusion_matrix.png"
)

TRAINING_FILE = (
    BASE_DIR / "data/results/training_summary.json"
)

st.set_page_config(
    page_title="NEU-DET | YOLO11n",
    page_icon="🔍",
    layout="wide"
)


# ==================================================
# 2. FUNCIONES DE LECTURA
# ==================================================

@st.cache_data
def load_metrics():
    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["YOLO11n"]


@st.cache_data
def load_class_metrics():
    data = pd.read_csv(CLASS_FILE)

    # Eliminar columna de índice si existe
    data = data.loc[
        :,
        ~data.columns.astype(str).str.startswith("Unnamed")
    ]

    return data


@st.cache_data
def load_training_summary():
    with open(TRAINING_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["YOLO11n"]


# ==================================================
# 3. CARGA DEL MODELO YOLO11n
# ==================================================

@st.cache_resource
def load_yolo_model():
    from ultralytics import YOLO

    return YOLO(str(MODEL_PATH))


# ==================================================
# 4. ENCABEZADO
# ==================================================

st.title("NEU-DET | Detección de defectos industriales")

st.caption(
    "Sistema de detección y análisis de defectos superficiales "
    "en acero mediante YOLO11n."
)

st.divider()

col1, col2, col3 = st.columns(3)

col1.metric("Modelo", "YOLO11n")
col2.metric("Número de clases", "6")
col3.metric("Dataset", "NEU-DET E0")

st.divider()


# ==================================================
# 5. PESTAÑAS
# ==================================================

tab1, tab2, tab3 = st.tabs([
    "🔍 Detección",
    "📊 Evaluación del modelo",
    "⚙️ Información del modelo"
])


# ==================================================
# PESTAÑA 1: DETECCIÓN
# ==================================================

with tab1:

    st.header("Detección de defectos")

    st.write(
        "Carga una imagen para detectar defectos superficiales "
        "mediante el modelo YOLO11n."
    )

    uploaded_file = st.file_uploader(
        "Selecciona una imagen",
        type=["jpg", "jpeg", "png"],
        help="Formatos admitidos: JPG y PNG."
    )

    if uploaded_file is not None:

        try:
            original_image = Image.open(uploaded_file).convert("RGB")

            st.subheader("Imagen seleccionada")

            confidence = st.slider(
                "Umbral de confianza",
                min_value=0.05,
                max_value=1.0,
                value=0.25,
                step=0.05
            )

            if st.button("Analizar imagen", type="primary"):

                if not MODEL_PATH.exists():

                    st.error(
                        "No se encontró el modelo YOLO11n. "
                        "Verifica la ruta models/yolo11n/best.pt."
                    )

                else:

                    try:
                        with st.spinner("Analizando imagen..."):

                            model = load_yolo_model()

                            start_time = time.perf_counter()

                            results = model.predict(
                                source=original_image,
                                imgsz=224,
                                conf=confidence,
                                iou=0.50,
                                verbose=False
                            )

                            elapsed_time = (
                                time.perf_counter() - start_time
                            )

                            result = results[0]

                            # Imagen anotada sin etiquetas de texto.
                            # Las cajas se dibujan con un borde fino para
                            # evitar cubrir visualmente los defectos.
                            boxes = result.boxes
                            annotated_image = original_image.copy()
                            draw = ImageDraw.Draw(annotated_image)

                            if boxes is not None and len(boxes) > 0:
                                coordinates = boxes.xyxy.cpu().numpy()
                                line_width = max(
                                    1,
                                    round(min(annotated_image.size) / 250)
                                )
                                marker_font_size = max(
                                    9,
                                    round(min(annotated_image.size) / 22)
                                )
                                try:
                                    marker_font = ImageFont.truetype(
                                        "DejaVuSans-Bold.ttf",
                                        marker_font_size
                                    )
                                except OSError:
                                    marker_font = ImageFont.load_default()

                                for detection_id, (x1, y1, x2, y2) in enumerate(
                                    coordinates, start=1
                                ):
                                    x1_i, y1_i, x2_i, y2_i = map(
                                        int, (x1, y1, x2, y2)
                                    )

                                    draw.rectangle(
                                        (x1_i, y1_i, x2_i, y2_i),
                                        outline=(0, 220, 255),
                                        width=line_width
                                    )

                                    # Identificador compacto y legible,
                                    # situado junto a la esquina superior derecha.
                                    marker_text = str(detection_id)
                                    text_box = draw.textbbox(
                                        (0, 0), marker_text, font=marker_font,
                                        stroke_width=1
                                    )
                                    text_width = text_box[2] - text_box[0]
                                    text_height = text_box[3] - text_box[1]
                                    padding_x = 4
                                    padding_y = 2
                                    badge_width = text_width + 2 * padding_x
                                    badge_height = max(
                                        14, text_height + 2 * padding_y
                                    )

                                    # Primero intenta colocarlo fuera de la caja,
                                    # arriba y a la derecha. Si no cabe, lo mueve
                                    # hacia dentro sin salir de la imagen.
                                    badge_x = x2_i + 2
                                    if badge_x + badge_width > annotated_image.width:
                                        badge_x = x2_i - badge_width - 2
                                    badge_x = max(
                                        0,
                                        min(annotated_image.width - badge_width, badge_x)
                                    )

                                    badge_y = y1_i - badge_height - 2
                                    if badge_y < 0:
                                        badge_y = y1_i + 2
                                    badge_y = max(
                                        0,
                                        min(annotated_image.height - badge_height, badge_y)
                                    )

                                    draw.rounded_rectangle(
                                        (
                                            badge_x, badge_y,
                                            badge_x + badge_width,
                                            badge_y + badge_height
                                        ),
                                        radius=4,
                                        fill=(0, 65, 82),
                                        outline=(0, 220, 255),
                                        width=1
                                    )
                                    draw.text(
                                        (
                                            badge_x + padding_x - text_box[0],
                                            badge_y + (badge_height - text_height) / 2 - text_box[1]
                                        ),
                                        marker_text,
                                        font=marker_font,
                                        fill=(255, 255, 255),
                                        stroke_width=1,
                                        stroke_fill=(0, 35, 45)
                                    )

                        st.success("Análisis completado.")

                        # COMPARACIÓN DE IMÁGENES
                        st.subheader("Comparación de imágenes")

                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("**Imagen original**")
                            st.image(
                                original_image,
                                use_container_width=True
                            )

                        with col2:
                            st.markdown("**Imagen procesada**")
                            st.image(
                                annotated_image,
                                use_container_width=True
                            )

                        # RESULTADOS DE DETECCIÓN
                        boxes = result.boxes

                        if boxes is not None and len(boxes) > 0:

                            class_ids = (
                                boxes.cls.cpu().numpy().astype(int)
                            )

                            confidences = boxes.conf.cpu().numpy()

                            class_names = [
                                result.names[class_id]
                                for class_id in class_ids
                            ]

                            coordinates = boxes.xyxy.cpu().numpy()
                            widths = coordinates[:, 2] - coordinates[:, 0]
                            heights = coordinates[:, 3] - coordinates[:, 1]
                            areas = widths * heights

                            image_area = (
                                original_image.width * original_image.height
                            )
                            area_percentages = (areas / image_area) * 100

                            detections = pd.DataFrame({
                                "ID": range(1, len(class_names) + 1),
                                "Clase": class_names,
                                "Confianza": confidences,
                                "Ancho caja (px)": widths,
                                "Alto caja (px)": heights,
                                "Área estimada (px²)": areas,
                                "Área (% imagen)": area_percentages
                            })

                            st.subheader("Resultados de detección")

                            col1, col2 = st.columns(2)

                            col1.metric(
                                "Defectos detectados",
                                len(detections)
                            )

                            col2.metric(
                                "Confianza promedio",
                                f"{detections['Confianza'].mean():.2%}"
                            )

                            st.caption(
                                "El número de cada marcador en la imagen corresponde "
                                "al ID de la misma fila en la tabla. Así puedes "
                                "relacionar cada defecto con su clase, confianza y área."
                            )

                            st.dataframe(
                                detections.style.format({
                                    "Confianza": "{:.2%}",
                                    "Ancho caja (px)": "{:.1f}",
                                    "Alto caja (px)": "{:.1f}",
                                    "Área estimada (px²)": "{:,.1f}",
                                    "Área (% imagen)": "{:.2f}%"
                                }),
                                use_container_width=True,
                                hide_index=True
                            )

                            st.info(
                                "El área estimada corresponde al área de la caja "
                                "delimitadora (ancho × alto), expresada en píxeles "
                                "cuadrados. No representa una medición física exacta "
                                "del área real del defecto."
                            )

                        else:

                            st.info(
                                "No se detectaron defectos con el "
                                "umbral de confianza seleccionado."
                            )

                        st.metric(
                            "Tiempo de procesamiento",
                            f"{elapsed_time * 1000:.2f} ms"
                        )

                        st.caption(
                            "El tiempo corresponde al procesamiento "
                            "de esta imagen e incluye la inferencia. "
                            "Puede variar según los recursos disponibles "
                            "en el servidor."
                        )

                    except Exception as error:

                        st.error(
                            f"No fue posible procesar la imagen: {error}"
                        )

        except Exception:
            st.error(
                "No fue posible abrir la imagen seleccionada. "
                "Verifica que el archivo sea una imagen válida."
            )


# ==================================================
# PESTAÑA 2: EVALUACIÓN DEL MODELO
# ==================================================

with tab2:

    st.header("Evaluación de YOLO11n en Test")

    try:

        metrics = load_metrics()
        class_metrics = load_class_metrics()

        # ------------------------------------------
        # MÉTRICAS DE DETECCIÓN
        # ------------------------------------------

        st.subheader("1. Métricas de detección")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "mAP@50-95",
            f"{metrics['map_50_95']:.4f}"
        )

        col2.metric(
            "mAP@50",
            f"{metrics['map_50']:.4f}"
        )

        col3.metric(
            "mAP@75",
            f"{metrics['map_75']:.4f}"
        )

        # ------------------------------------------
        # MÉTRICAS DE CLASIFICACIÓN
        # ------------------------------------------

        st.subheader("2. Métricas de clasificación")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Precision",
            f"{metrics['precision']:.2%}"
        )

        col2.metric(
            "Recall",
            f"{metrics['recall']:.2%}"
        )

        col3.metric(
            "F1-score",
            f"{metrics['f1']:.4f}"
        )

        # ------------------------------------------
        # LOCALIZACIÓN Y ÁREAS
        # ------------------------------------------

        st.subheader("3. Localización y estimación de áreas")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "IoU promedio",
            f"{metrics['mean_iou']:.4f}"
        )

        col2.metric(
            "MAE de áreas",
            f"{metrics['area_mae']:.2f} px²"
        )

        col3.metric(
            "RMSE de áreas",
            f"{metrics['area_rmse']:.2f} px²"
        )

        st.caption(
            "Los errores de área corresponden a la estimación "
            "de las áreas de las cajas delimitadoras."
        )

        # ------------------------------------------
        # RENDIMIENTO COMPUTACIONAL
        # ------------------------------------------

        st.subheader("4. Rendimiento computacional")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Tiempo por imagen",
            f"{metrics['time_per_image_ms']:.2f} ms"
        )

        col2.metric(
            "Velocidad",
            f"{metrics['fps']:.2f} FPS"
        )

        col3.metric(
            "Predicciones",
            f"{metrics['predictions']:,}"
        )

        st.caption(
            f"Tiempo total de inferencia en Test: "
            f"{metrics['inference_time_seconds']:.3f} segundos."
        )

        st.divider()

        # ------------------------------------------
        # MÉTRICAS POR CLASE
        # ------------------------------------------

        st.subheader("5. Métricas por clase")

        required_columns = [
            "Clase",
            "Precision",
            "Recall",
            "F1"
        ]

        if not all(
            column in class_metrics.columns
            for column in required_columns
        ):

            st.error(
                "El CSV no contiene las columnas esperadas: "
                + ", ".join(required_columns)
            )

        else:

            chart_data = class_metrics[
                ["Clase", "Precision", "Recall", "F1"]
            ].copy()

            chart_data = chart_data.melt(
                id_vars="Clase",
                var_name="Métrica",
                value_name="Valor"
            )

            fig = px.bar(
                chart_data,
                x="Clase",
                y="Valor",
                color="Métrica",
                barmode="group",
                range_y=[0, 1],
                text_auto=".2f",
                title="Precision, Recall y F1-score por clase"
            )

            fig.update_layout(
                xaxis_title="Clase de defecto",
                yaxis_title="Valor",
                legend_title="Métrica"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                class_metrics,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # ------------------------------------------
        # MATRIZ DE CONFUSIÓN
        # ------------------------------------------

        st.subheader("6. Matriz de confusión")

        if CONFUSION_FILE.exists():

            st.image(
                str(CONFUSION_FILE),
                caption="Matriz de confusión de YOLO11n - Test",
                use_container_width=True
            )

        else:

            st.warning(
                "No se encontró la imagen de la matriz de confusión."
            )

    except FileNotFoundError as error:

        st.error(
            f"No se encontró uno de los archivos de evaluación: {error}"
        )

    except Exception as error:

        st.error(
            f"No fue posible cargar los resultados: {error}"
        )


# ==================================================
# PESTAÑA 3: INFORMACIÓN DEL MODELO
# ==================================================

with tab3:

    st.header("Información del modelo")

    try:

        yolo_training = load_training_summary()

        # ------------------------------------------
        # ARQUITECTURA
        # ------------------------------------------

        st.subheader("1. Arquitectura")

        st.write("**Modelo:** YOLO11n")
        st.write("**Familia:** YOLO11")
        st.write("**Dataset:** NEU-DET E0")
        st.write("**Número de clases:** 6")
        st.write("**Tamaño de entrada:** 224 × 224 píxeles")

        st.divider()

        # ------------------------------------------
        # OPTUNA
        # ------------------------------------------

        st.subheader("2. Optimización de hiperparámetros")

        st.write(
            "Optimización realizada mediante Optuna."
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Trials realizados",
            "8"
        )

        col2.metric(
            "Mejor trial",
            "4"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "mAP@50-95 del mejor trial",
            "0.31915"
        )

        col2.metric(
            "Scheduler",
            "Linear"
        )

        st.markdown("**Hiperparámetros seleccionados**")

        optuna_params = pd.DataFrame({
            "Hiperparámetro": [
                "Optimizador",
                "Learning rate inicial",
                "Weight decay",
                "Momentum registrado",
                "Scheduler"
            ],
            "Valor": [
                "AdamW",
                "0.0006647136",
                "0.0000219305",
                "0.858457",
                "Linear"
            ]
        })

        st.dataframe(
            optuna_params,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "El momentum fue registrado en la configuración del trial, "
            "pero no intervino como parámetro de actualización de AdamW."
        )

        st.divider()

        # ------------------------------------------
        # ENTRENAMIENTO FINAL
        # ------------------------------------------

        st.subheader("3. Entrenamiento final")

        col1, col2 = st.columns(2)

        col1.metric(
            "Épocas ejecutadas",
            yolo_training["epochs_executed"]
        )

        col2.metric(
            "Mejor época",
            yolo_training["best_epoch"]
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "mAP@50-95 en validación",
            f"{yolo_training['best_validation_map_50_95']:.5f}"
        )

        col2.metric(
            "Tiempo de entrenamiento",
            f"{yolo_training['training_time_minutes']:.2f} min"
        )

        st.divider()

        # ------------------------------------------
        # CONDICIONES EXPERIMENTALES
        # ------------------------------------------

        st.subheader("4. Condiciones experimentales")

        conditions = pd.DataFrame({
            "Condición": [
                "Semilla aleatoria",
                "Tamaño de imagen",
                "Máximo de épocas finales",
                "Paciencia (Early Stopping)",
                "Trials de Optuna",
                "Máximo de épocas por trial",
                "Umbral de confianza",
                "Umbral IoU"
            ],
            "Valor": [
                "42",
                "224 × 224",
                "25",
                "5",
                "8",
                "10",
                "0.25",
                "0.50"
            ]
        })

        st.dataframe(
            conditions,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ------------------------------------------
        # DATASET
        # ------------------------------------------

        st.subheader("5. Distribución del dataset")

        dataset_data = pd.DataFrame({
            "Conjunto": [
                "Train",
                "Validation",
                "Test"
            ],
            "Imágenes": [
                1440,
                180,
                180
            ],
            "Objetos": [
                3335,
                426,
                428
            ]
        })

        st.dataframe(
            dataset_data,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Los resultados de Test corresponden a la evaluación "
            "final del modelo y no se utilizaron para optimizar "
            "los hiperparámetros."
        )

    except FileNotFoundError:

        st.error(
            "No se encontró training_summary.json."
        )

    except Exception as error:

        st.error(
            f"No fue posible cargar la información del modelo: {error}"
        )


# ==================================================
# 6. PIE DE PÁGINA
# ==================================================

st.divider()

st.caption(
    "NEU-DET E0 | Sistema de detección de defectos industriales | YOLO11n"
)
