
import streamlit as st
from PIL import Image

from src.predictor import load_model, predict
from src.preprocessing import preprocess_image


# Configuração da página
st.set_page_config(
    page_title="DisasterAI",
    page_icon="🌎",
    layout="wide"
)


# Carregamento do modelo
@st.cache_resource
def initialize_model():
    return load_model()


# Tradução das classes
DISPLAY_NAMES = {
    "Cyclone": "Ciclone",
    "Earthquake": "Terremoto",
    "Flood": "Enchente",
    "Wildfire": "Incêndio florestal"
}


# Cabeçalho
st.title("🌎 DisasterAI")

st.markdown(
    "### Identificação de desastres naturais com inteligência artificial"
)

st.write(
    "Envie uma imagem para que nossa rede neural "
    "realize a classificação do possível desastre natural."
)

st.divider()


# Upload
uploaded_file = st.file_uploader(
    "Selecione uma imagem para análise",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file:

    try:
        image = Image.open(uploaded_file)

        image.load()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Imagem enviada")

            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("Análise")

            if st.button(
                "🔍 Identificar desastre",
                use_container_width=True
            ):

                with st.spinner("Processando imagem..."):

                    model, class_names = initialize_model()

                    processed_image = preprocess_image(
                        image.copy()
                    )

                    result = predict(
                        model,
                        class_names,
                        processed_image
                    )

                predicted_class = DISPLAY_NAMES.get(
                    result["class"],
                    result["class"]
                )

                st.success(
                    f"Classificação: {predicted_class}"
                )

                st.metric(
                    "Pontuação da previsão",
                    f"{result['confidence'] * 100:.2f}%"
                )

                st.divider()

                st.subheader("Resultados por categoria")

                chart_data = {
                    DISPLAY_NAMES.get(name, name): value * 100
                    for name, value
                    in result["probabilities"].items()
                }

                st.bar_chart(chart_data)

                st.info(
                    "O resultado é uma classificação "
                    "experimental gerada pelo modelo. "
                    "Não representa confirmação de um "
                    "desastre natural."
                )

    except Exception as error:

        st.error(
            f"Erro ao processar a imagem: {error}"
        )


st.divider()

st.caption(
    "DisasterAI | Classificação de desastres naturais "
    "utilizando redes neurais convolucionais."
)
