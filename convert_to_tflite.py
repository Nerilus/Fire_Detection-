"""
Convertit fire_model.keras en TFLite quantifie pour Raspberry Pi.
A executer UNE SEULE FOIS sur ta machine de developpement (pas sur le RPi).

Usage:
    python convert_to_tflite.py
"""
import tensorflow as tf

print("Chargement du modele Keras...")
model = tf.keras.models.load_model("fire_model.keras")
print(f"Parametres : {model.count_params():,}")

# Quantification dynamique :
#  - Poids en INT8, activations en float32 a la volee
#  - Aucun dataset de calibration necessaire
#  - Reduction ~4x de la taille, ~2-3x plus rapide sur CPU
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

print("Conversion en cours (quelques secondes)...")
tflite_model = converter.convert()

output_path = "fire_model_quantized.tflite"
with open(output_path, "wb") as f:
    f.write(tflite_model)

size_mb = len(tflite_model) / (1024 * 1024)
print(f"\nModele TFLite sauvegarde : {output_path}")
print(f"Taille : {size_mb:.1f} MB  (original : ~13 MB)")
print("\nFichiers a copier sur le Raspberry Pi :")
print(f"  - {output_path}")
print("  - app_rpi.py")
print("  - templates/index.html")
