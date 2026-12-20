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
METRICS_FILE = BASE_DIR / "data/results/test_metrics_comparison.json"
CLASS_FILE = BASE_DIR / "data/results/YOLO11n_test_per_class.csv"
CONFUSION_FILE = BASE_DIR / "assets/YOLO11n_confusion_matrix.png"
TRAINING_FILE = BASE_DIR / "data/results/training_summary.json"

st.set_page_config(
    page_title="Sistema de Detección y Clasificación de Defectos Industriales | YOLO11n",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. ESTILO VISUAL
# ==================================================

st.markdown(
    """
    <style>
    :root {
        --navy: #15324b;
        --blue: #2477a8;
        --blue-light: #eaf4fa;
        --cyan: #36a9c8;
        --text: #243746;
        --muted: #637786;
        --line: #dce7ee;
        --surface: #ffffff;
        --background: #f5f8fb;
    }

    .stApp {
        background: var(--background);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(245, 248, 251, 0.92);
    }

    [data-testid="stSidebar"] {
        background: #edf4f8;
        border-right: 1px solid #dce7ee;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--text);
    }

    .sidebar-brand {
        padding: 8px 4px 18px 4px;
        border-bottom: 1px solid #d5e2ea;
        margin-bottom: 18px;
    }

    .sidebar-brand .brand-kicker {
        color: #527084;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .sidebar-brand .brand-title {
        color: #15324b;
        font-size: 1.35rem;
        line-height: 1.2;
        font-weight: 800;
        margin: 0;
    }

    .sidebar-brand .brand-subtitle {
        color: #60798a;
        font-size: 0.82rem;
        margin-top: 5px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #526b7d;
        font-weight: 700;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 5px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: transparent;
        border-radius: 8px;
        padding: 8px 10px;
        border: 1px solid transparent;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: #dcecf5;
        border-color: #c6deeb;
    }

    .sidebar-footer {
        margin-top: 30px;
        padding: 14px 11px;
        border: 1px solid #d5e2ea;
        border-radius: 10px;
        background: rgba(255,255,255,0.72);
        color: #526b7d;
        font-size: 0.73rem;
        line-height: 1.5;
    }

    .sidebar-footer strong {
        color: #15324b;
    }

    .page-eyebrow {
        color: #2477a8;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-weight: 800;
        font-size: 0.73rem;
        margin-bottom: 5px;
    }

    .page-title {
        color: #15324b;
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0 0 8px 0;
    }

    .page-description {
        color: #637786;
        font-size: 1rem;
        margin-bottom: 18px;
    }

    .hero-panel {
        background: linear-gradient(120deg, #e8f3f9 0%, #f8fbfd 100%);
        border: 1px solid #d7e7f0;
        border-radius: 15px;
        padding: 25px 27px;
        margin: 8px 0 20px 0;
    }

    .hero-panel h2 {
        color: #15324b;
        font-size: 1.55rem;
        margin: 0 0 9px 0;
    }

    .hero-panel p {
        color: #526b7d;
        font-size: 0.98rem;
        line-height: 1.65;
        margin: 0;
    }

    .section-heading {
        color: #15324b;
        font-size: 1.15rem;
        font-weight: 750;
        margin: 18px 0 9px 0;
    }

    .info-card {
        background: #ffffff;
        border: 1px solid #dce7ee;
        border-radius: 12px;
        padding: 17px 18px;
        min-height: 132px;
        margin-bottom: 10px;
    }

    .info-card .card-label {
        color: #688092;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 700;
        margin-bottom: 7px;
    }

    .info-card .card-value {
        color: #15324b;
        font-size: 1.2rem;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .info-card .card-detail {
        color: #637786;
        font-size: 0.84rem;
        line-height: 1.45;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dce7ee;
        border-radius: 10px;
        padding: 12px 14px;
    }

    div[data-testid="stMetricLabel"] {
        color: #637786;
    }

    div[data-testid="stMetricValue"] {
        color: #15324b;
    }

    .class-chip {
        display: inline-block;
        background: #eaf4fa;
        color: #245d7d;
        border: 1px solid #d2e6f0;
        border-radius: 7px;
        padding: 7px 10px;
        margin: 4px 5px 4px 0;
        font-size: 0.82rem;
        font-weight: 650;
    }

    .note-panel {
        background: #f0f6fa;
        border-left: 4px solid #36a9c8;
        padding: 12px 15px;
        border-radius: 5px;
        color: #526b7d;
        font-size: 0.88rem;
        line-height: 1.55;
        margin: 12px 0;
    }

    h1, h2, h3 {
        color: #15324b;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #dce7ee;
        border-radius: 9px;
        overflow: hidden;
    }

    .stButton > button[kind="primary"] {
        background: #2477a8;
        border: 1px solid #2477a8;
    }

    .stButton > button[kind="primary"]:hover {
        background: #195f89;
        border-color: #195f89;
    }

    hr {
        border-color: #dce7ee;
    }

    @media (max-width: 700px) {
        .page-title { font-size: 1.6rem; }
        .hero-panel { padding: 19px; }
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 3. FUNCIONES DE LECTURA Y CARGA DEL MODELO
# ==================================================

@st.cache_data
def load_metrics():
    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data["YOLO11n"]


@st.cache_data
def load_class_metrics():
    data = pd.read_csv(CLASS_FILE)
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


@st.cache_resource
def load_yolo_model():
    from ultralytics import YOLO
    return YOLO(str(MODEL_PATH))


def page_heading(eyebrow, title, description):
    st.markdown(
        f"""
        <div class="page-eyebrow">{eyebrow}</div>
        <div class="page-title">{title}</div>
        <div class="page-description">{description}</div>
        """,
        unsafe_allow_html=True
    )


def info_card(label, value, detail):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="card-label">{label}</div>
            <div class="card-value">{value}</div>
            <div class="card-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 4. BARRA LATERAL Y NAVEGACIÓN
# ==================================================

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-kicker">Sistema de visión artificial</div>
            <div class="brand-title">Detección y Clasificación de Defectos en Láminas de Acero</div>
            <div class="brand-subtitle">Detección de defectos · YOLO11n</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    selected_page = st.radio(
        "NAVEGACIÓN",
        [
            "Inicio",
            "Detección de defectos",
            "Evaluación del modelo",
            "Información del modelo"
        ],
        index=0,
        label_visibility="visible"
    )

    st.markdown(
        """
        <div class="sidebar-footer">
            <strong>Proyecto académico</strong><br>
            <strong>Autora:</strong> Diana Carolina Mariaca Alvares<br>
            <strong>Asignatura:</strong> Aprendizaje de máquina en bioingeniería<br>
            <strong>Institución:</strong> Universidad del Cauca<br>
            <strong>Facultad:</strong> Facultad de Ingeniería Electrónica y
            Telecomunicaciones<br>
            <strong>Año:</strong> 2026
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 5. PÁGINA: INICIO
# ==================================================

if selected_page == "Inicio":

    page_heading(
        "Sistema de Detección y Clasificación de Defectos Industriales · YOLO11n",
        "Detección de defectos superficiales en acero laminado en caliente",
        "Plataforma web para explorar la detección automática y el "
        "desempeño de un modelo de visión artificial."
    )

    st.markdown(
        """
        <div class="hero-panel">
            <h2>Inspección automatizada de superficies metálicas</h2>
            <p>
                Este proyecto implementa un sistema de detección de defectos
                superficiales en acero a partir de imágenes. Utiliza
                <strong>YOLO11n</strong>, un modelo de detección de objetos
                que identifica y localiza posibles defectos mediante cajas
                delimitadoras, asignando a cada predicción una clase y un
                nivel de confianza. La aplicación permite analizar imágenes
                nuevas y consultar los resultados de evaluación obtenidos
                sobre el conjunto de prueba NEU-DET E0.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="section-heading">El proyecto en cifras</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modelo", "YOLO11n")
    c2.metric("Clases de defectos", "6")
    c3.metric("Imágenes del dataset", "1.800")
    c4.metric("Objetos anotados", "4.189")

    st.markdown('<div class="section-heading">¿Qué hace el modelo?</div>',
                unsafe_allow_html=True)

    model_col, output_col = st.columns(2)

    with model_col:
        info_card(
            "Detección de objetos",
            "Identifica defectos",
            "Procesa una imagen y predice la ubicación de las regiones "
            "que pueden corresponder a defectos superficiales."
        )
        info_card(
            "Clasificación",
            "Asigna una categoría",
            "Cada detección se asocia con una de las seis clases del "
            "dataset NEU-DET."
        )

    with output_col:
        info_card(
            "Nivel de confianza",
            "Cuantifica la predicción",
            "Cada resultado incluye una puntuación de confianza. El "
            "umbral puede ajustarse antes de analizar una imagen."
        )
        info_card(
            "Localización y área",
            "Delimita cada región",
            "Las cajas delimitadoras permiten estimar ancho, alto y área "
            "en píxeles cuadrados para cada detección."
        )

    st.markdown('<div class="section-heading">Dataset NEU-DET E0</div>',
                unsafe_allow_html=True)

    st.write(
        "El conjunto de datos utilizado en este proyecto corresponde a "
        "NEU-DET E0. Está organizado en tres particiones: entrenamiento, "
        "validación y prueba. Contiene imágenes de superficies de acero "
        "con anotaciones de seis tipos de defectos."
    )

    class_names = [
        "crazing",
        "inclusion",
        "patches",
        "pitted_surface",
        "rolled-in_scale",
        "scratches"
    ]

    st.markdown(
        "".join(
            f'<span class="class-chip">{name}</span>'
            for name in class_names
        ),
        unsafe_allow_html=True
    )

    dataset_data = pd.DataFrame({
        "Conjunto": ["Entrenamiento", "Validación", "Prueba", "Total"],
        "Imágenes": [1440, 180, 180, 1800],
        "Objetos anotados": [3335, 426, 428, 4189]
    })

    st.dataframe(
        dataset_data,
        use_container_width=True,
        hide_index=True
    )

    st.markdown('<div class="section-heading">Etapas del proyecto</div>',
                unsafe_allow_html=True)

    stage1, stage2, stage3 = st.columns(3)

    with stage1:
        info_card(
            "01 · Preparación",
            "Dataset E0",
            "Organización de las particiones, revisión de imágenes y "
            "anotaciones para las seis clases."
        )

    with stage2:
        info_card(
            "02 · Optimización y entrenamiento",
            "Optuna + YOLO11n",
            "Búsqueda de hiperparámetros con Optuna y entrenamiento final "
            "del modelo seleccionado."
        )

    with stage3:
        info_card(
            "03 · Evaluación",
            "Conjunto Test",
            "Análisis de métricas de detección, clasificación, localización "
            "y rendimiento computacional."
        )

    st.markdown(
        """
        <div class="note-panel">
            <strong>Alcance de la estimación de área:</strong>
            el área presentada por la aplicación se calcula a partir del
            ancho y alto de la caja delimitadora (ancho × alto), en píxeles
            cuadrados. Es una estimación rectangular de la región localizada,
            no una medición física exacta del área del defecto.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "Utiliza el menú lateral para analizar una imagen, consultar las "
        "métricas de evaluación o revisar la información experimental."
    )


# ==================================================
# 6. PÁGINA: DETECCIÓN DE DEFECTOS
# ==================================================

elif selected_page == "Detección de defectos":

    page_heading(
        "ANÁLISIS DE IMÁGENES",
        "Detección de defectos",
        "Carga una imagen de una superficie de acero para analizarla "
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

            st.subheader("Configuración del análisis")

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

                            elapsed_time = time.perf_counter() - start_time
                            result = results[0]

                            # Dibujo manual de cajas e identificadores.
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
                                    8,
                                    round(min(annotated_image.size) / 28)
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

                                    marker_text = str(detection_id)
                                    text_box = draw.textbbox(
                                        (0, 0),
                                        marker_text,
                                        font=marker_font,
                                        stroke_width=1
                                    )

                                    text_width = text_box[2] - text_box[0]
                                    text_height = text_box[3] - text_box[1]

                                    padding_x = 2
                                    padding_y = 1

                                    badge_width = text_width + 2 * padding_x
                                    badge_height = max(
                                        11,
                                        text_height + 2 * padding_y
                                    )

                                    # Coloca el ID junto a la esquina superior
                                    # derecha, procurando mantenerlo dentro.
                                    badge_x = x2_i + 1

                                    if badge_x + badge_width > annotated_image.width:
                                        badge_x = x2_i - badge_width - 2

                                    badge_x = max(
                                        0,
                                        min(
                                            annotated_image.width - badge_width,
                                            badge_x
                                        )
                                    )

                                    badge_y = y1_i - badge_height - 1

                                    if badge_y < 0:
                                        badge_y = y1_i + 2

                                    badge_y = max(
                                        0,
                                        min(
                                            annotated_image.height - badge_height,
                                            badge_y
                                        )
                                    )

                                    draw.rounded_rectangle(
                                        (
                                            badge_x,
                                            badge_y,
                                            badge_x + badge_width,
                                            badge_y + badge_height
                                        ),
                                        radius=2,
                                        fill=(0, 65, 82),
                                        outline=(0, 220, 255),
                                        width=1
                                    )

                                    draw.text(
                                        (
                                            badge_x + padding_x - text_box[0],
                                            badge_y
                                            + (badge_height - text_height) / 2
                                            - text_box[1]
                                        ),
                                        marker_text,
                                        font=marker_font,
                                        fill=(255, 255, 255),
                                        stroke_width=1,
                                        stroke_fill=(0, 35, 45)
                                    )

                        st.success("Análisis completado.")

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

                        boxes = result.boxes

                        if boxes is not None and len(boxes) > 0:
                            class_ids = boxes.cls.cpu().numpy().astype(int)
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
                            col1.metric("Defectos detectados", len(detections))
                            col2.metric(
                                "Confianza promedio",
                                f"{detections['Confianza'].mean():.2%}"
                            )

                            st.caption(
                                "El número de cada marcador en la imagen "
                                "corresponde al ID de la misma fila en la tabla. "
                                "Así puedes relacionar cada defecto con su clase, "
                                "confianza y área."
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
                                "El área estimada corresponde al área de la "
                                "caja delimitadora (ancho × alto), expresada "
                                "en píxeles cuadrados. No representa una "
                                "medición física exacta del área real del defecto."
                            )

                        else:
                            st.info(
                                "No se detectaron defectos con el umbral "
                                "de confianza seleccionado."
                            )

                        st.metric(
                            "Tiempo de procesamiento",
                            f"{elapsed_time * 1000:.2f} ms"
                        )

                        st.caption(
                            "El tiempo corresponde al procesamiento de esta "
                            "imagen e incluye la inferencia. Puede variar según "
                            "los recursos disponibles en el servidor."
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
# 7. PÁGINA: EVALUACIÓN DEL MODELO
# ==================================================

elif selected_page == "Evaluación del modelo":

    page_heading(
        "RESULTADOS EXPERIMENTALES",
        "Evaluación de YOLO11n",
        "Métricas obtenidas durante la evaluación final del modelo "
        "sobre el conjunto de prueba (Test)."
    )

    try:
        metrics = load_metrics()
        class_metrics = load_class_metrics()

        st.subheader("1. Métricas de detección")

        col1, col2, col3 = st.columns(3)

        col1.metric("mAP@50-95", f"{metrics['map_50_95']:.4f}")
        col2.metric("mAP@50", f"{metrics['map_50']:.4f}")
        col3.metric("mAP@75", f"{metrics['map_75']:.4f}")

        st.subheader("2. Métricas de clasificación")

        col1, col2, col3 = st.columns(3)

        col1.metric("Precision", f"{metrics['precision']:.2%}")
        col2.metric("Recall", f"{metrics['recall']:.2%}")
        col3.metric("F1-score", f"{metrics['f1']:.4f}")

        st.subheader("3. Localización y estimación de áreas")

        col1, col2, col3 = st.columns(3)

        col1.metric("IoU promedio", f"{metrics['mean_iou']:.4f}")
        col2.metric("MAE de áreas", f"{metrics['area_mae']:.2f} px²")
        col3.metric("RMSE de áreas", f"{metrics['area_rmse']:.2f} px²")

        st.caption(
            "Los errores de área corresponden a la estimación de las áreas "
            "de las cajas delimitadoras."
        )

        st.subheader("4. Rendimiento computacional")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Tiempo por imagen",
            f"{metrics['time_per_image_ms']:.2f} ms"
        )
        col2.metric("Velocidad", f"{metrics['fps']:.2f} FPS")
        col3.metric("Predicciones", f"{metrics['predictions']:,}")

        st.caption(
            f"Tiempo total de inferencia en Test: "
            f"{metrics['inference_time_seconds']:.3f} segundos."
        )

        st.divider()
        st.subheader("5. Métricas por clase")

        required_columns = ["Clase", "Precision", "Recall", "F1"]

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
                legend_title="Métrica",
                plot_bgcolor="white",
                paper_bgcolor="white",
                font_color="#243746"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                class_metrics,
                use_container_width=True,
                hide_index=True
            )

        st.divider()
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
# 8. PÁGINA: INFORMACIÓN DEL MODELO
# ==================================================

elif selected_page == "Información del modelo":

    page_heading(
        "CONFIGURACIÓN EXPERIMENTAL",
        "Información del modelo",
        "Arquitectura, optimización de hiperparámetros, entrenamiento "
        "y condiciones experimentales."
    )

    try:
        yolo_training = load_training_summary()

        st.subheader("1. Arquitectura")

        col1, col2, col3 = st.columns(3)
        col1.metric("Modelo", "YOLO11n")
        col2.metric("Familia", "YOLO11")
        col3.metric("Clases", "6")

        architecture = pd.DataFrame({
            "Característica": [
                "Modelo",
                "Familia",
                "Dataset",
                "Número de clases",
                "Tamaño de entrada"
            ],
            "Configuración": [
                "YOLO11n",
                "YOLO11",
                "NEU-DET E0",
                "6",
                "224 × 224 píxeles"
            ]
        })

        st.dataframe(
            architecture,
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        st.subheader("2. Optimización de hiperparámetros")

        st.write("Optimización realizada mediante Optuna.")

        col1, col2 = st.columns(2)
        col1.metric("Trials realizados", "8")
        col2.metric("Mejor trial", "4")

        col1, col2 = st.columns(2)
        col1.metric("mAP@50-95 del mejor trial", "0.31915")
        col2.metric("Scheduler", "Linear")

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
        st.subheader("5. Distribución del dataset")

        dataset_data = pd.DataFrame({
            "Conjunto": ["Train", "Validation", "Test"],
            "Imágenes": [1440, 180, 180],
            "Objetos": [3335, 426, 428]
        })

        st.dataframe(
            dataset_data,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Los resultados de Test corresponden a la evaluación final "
            "del modelo y no se utilizaron para optimizar los hiperparámetros."
        )

    except FileNotFoundError:
        st.error("No se encontró training_summary.json.")

    except Exception as error:
        st.error(
            f"No fue posible cargar la información del modelo: {error}"
        )


# ==================================================
# 9. PIE DE PÁGINA
# ==================================================

st.divider()

st.caption(
    "Sistema de Detección y Clasificación de Defectos Industriales | "
    "YOLO11n | Universidad del Cauca | 2026"
)
