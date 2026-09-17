"""Smoke test: confirm the trained model loads from the configured path."""
import tensorflow as tf

import config

if __name__ == "__main__":
    try:
        model = tf.keras.models.load_model(str(config.MODEL_PATH))
        print("Modèle chargé avec succès depuis :", config.MODEL_PATH)
    except Exception as exc:
        print(f"Échec du chargement du modèle : {exc}")
        raise
