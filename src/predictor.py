
import json
import numpy as np
import tensorflow as tf

MODEL_PATH = "models/disaster_cnn.keras"
CLASSES_PATH = "models/class_mapping.json"


def load_model():

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    with open(CLASSES_PATH, "r") as file:
        class_mapping = json.load(file)

    # Recuperar classes na ordem dos índices
    classes = sorted(
        class_mapping.items(),
        key=lambda item: item[1]
    )

    class_names = [name for name, index in classes]

    return model, class_names


def predict(model, class_names, image_array):

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    if len(predictions) != len(class_names):
        raise ValueError(
            "Número de saídas incompatível com as classes."
        )

    predicted_index = int(np.argmax(predictions))

    return {
        "class": class_names[predicted_index],
        "confidence": float(predictions[predicted_index]),
        "probabilities": {
            name: float(value)
            for name, value in zip(
                class_names,
                predictions
            )
        }
    }
