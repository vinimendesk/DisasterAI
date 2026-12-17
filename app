
import streamlit as st

from PIL import Image

from src.predictor import load_model, predict
from src.preprocessing import preprocess_image
from src.config import CONFIDENCE_THRESHOLD, CLASSES


st.set_page_config(
    page_title="DisasterAI",
    page_icon="🌎",
    layout="wide"
)


# Carrega o modelo apenas uma vez
@st.cache_resource
def get_model():
    return load_model()


# Identidade visual
st.title("🌎 DisasterAI")

st.markdown(
    "### Identificação inteligente de desastres naturais"
)

st.write(
    "Envie uma imagem para que nossa inteligência "
    "artificial analise e classifique o possível "
    "desastre natural."
)

st.divider()


# Upload
uploaded_file = st.file_uploader(
    "Selecione uma imagem",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Imagem selecionada")
            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("Análise da imagem")

            if st.button(
                "🔍 Identificar desastre",
                use_container_width=True
            ):

                with st.spinner(
                    "Analisando imagem..."
                ):

                    model = get_model()

                    processed_image = preprocess_image(
                        image.copy()
                    )

                    result = predict(
                        model,
                        processed_image
                    )

                st.divider()

                if result["confidence"] >= CONFIDENCE_THRESHOLD:

                    st.success(
                        f"Resultado: {result['class']}"
                    )

                else:

                    st.warning(
                        "Não foi possível identificar "
                        "o desastre com confiança suficiente."
                    )

                st.metric(
                    "Pontuação da previsão",
                    f"{result['confidence'] * 100:.2f}%"
                )

                st.subheader(
                    "Distribuição das previsões"
                )

                st.bar_chart(
                    result["probabilities"]
                )

                st.caption(
                    "As pontuações são estimativas do modelo, "
                    "não uma confirmação da ocorrência."
                )

    except Exception as error:

        st.error(
            f"Não foi possível processar a imagem: {error}"
        )


st.divider()

st.caption(
    "DisasterAI | Projeto de classificação de "
    "desastres naturais utilizando Deep Learning."
)
