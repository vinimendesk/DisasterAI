
import numpy as np
import tensorflow as tf

from src.config import MODEL_PATH, CLASSES


@tf.keras.utils.register_keras_serializable()
def identity(x):
    return x


@tf.keras.utils.register_keras_serializable()
def dummy_placeholder(x):
    return x


@tf.keras.utils.register_keras_serializable()
def placeholder(x):
    return x


@tf.keras.utils.register_keras_serializable()
def unused_placeholder(x):
    return x


def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def predict(model, image_array):

    predictions = model.predict(
        image_array,
        verbose=0
    )

    probabilities = np.asarray(predictions)[0]

    if len(probabilities) != len(CLASSES):
        raise ValueError(
            "A quantidade de saídas do modelo "
            "não corresponde às classes configuradas."
        )

    predicted_index = int(np.argmax(probabilities))

    result = {
        "class": CLASSES[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            name: float(probability)
            for name, probability in zip(
                CLASSES, probabilities
            )
        }
    }

    return result
