import os
import tensorflow as tf
import numpy as np

def init_GPU(device=0):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)

    if str(device) == '-1' or (isinstance(device, int) and device < 0):
        tf.config.set_visible_devices([], 'GPU')
        print("GPU disabled, running on CPU.")
        return

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logical_gpus = tf.config.list_logical_devices('GPU')
            print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs initialized.")
        except RuntimeError as e:
            print("Memory growth error:", e)
    else:
        print("No physical GPUs detected.")

import argparse

def run_verification(device=0):
    print("--------------------------------------------------")
    print(f"1. Initializing device override: {device}...")
    init_GPU(device)
    
    print("\n2. Checking active devices in TensorFlow...")
    devices = tf.config.list_logical_devices()
    for d in devices:
        print(f" - Logical device: {d.name} ({d.device_type})")

    print("\n3. Constructing a simple Keras model...")
    # Using 3D Convolutions similar to MoviNet architectures
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(10, 64, 64, 3)), # batch, frames, height, width, channels
        tf.keras.layers.Conv3D(16, (3, 3, 3), activation='relu'),
        tf.keras.layers.GlobalAveragePooling3D(),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=0.01) if hasattr(tf.keras.optimizers, 'legacy') else tf.keras.optimizers.Adam(learning_rate=0.01)
    model.compile(optimizer=optimizer, loss='binary_crossentropy')
    print("Model constructed successfully.")

    print("\n4. Generating dummy random gait data...")
    # 8 samples, 10 frames each, 64x64 resolution, 3 color channels
    x_dummy = np.random.rand(8, 10, 64, 64, 3).astype(np.float32)
    y_dummy = np.random.randint(0, 2, size=(8, 1)).astype(np.float32)
    print(f"Inputs shape: {x_dummy.shape}, Labels shape: {y_dummy.shape}")

    print("\n5. Running model training step...")
    # Running under tf.device to explicitly ensure correct device usage
    gpu_devices = tf.config.list_logical_devices('GPU')
    device_to_use = "/GPU:0" if (gpu_devices and str(device) != '-1') else "/CPU:0"
    
    print(f"Targeting device: {device_to_use}")
    with tf.device(device_to_use):
        history = model.fit(x_dummy, y_dummy, epochs=3, batch_size=4, verbose=1)
        
    print("\nTraining step completed successfully!")
    print(f"Loss values across 3 epochs: {history.history['loss']}")
    print("--------------------------------------------------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    
    run_verification(args.device)
