
import numpy as np
from PIL import Image, ImageOps


def preprocess_image(image):

    # Corrigir orientação EXIF
    image = ImageOps.exif_transpose(image)

    # Garantir imagem RGB
    image = image.convert("RGB")

    # Redimensionar
    image = image.resize((150, 150))

    # Converter para NumPy
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Normalização igual ao treinamento
    image_array = image_array / 255.0

    # Adicionar dimensão do batch
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array
