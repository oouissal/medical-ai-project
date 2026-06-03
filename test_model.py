import tensorflow as tf

model = tf.keras.models.load_model("model/chest_xray_model.keras")

print("Modèle chargé avec succès !")