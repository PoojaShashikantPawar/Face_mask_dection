import tensorflow as tf
import os
from .config import *
from .dataset import load_data_paths, FaceMaskDataset
from .model import create_model, yolo_loss

def train():
    # Load data
    image_paths, annotation_paths = load_data_paths()
    
    if len(image_paths) == 0:
        print("No data found! Please check data directory.")
        return
        
    # Split
    val_count = int(len(image_paths) * VAL_SPLIT)
    train_image_paths = image_paths[val_count:]
    train_annotation_paths = annotation_paths[val_count:]
    val_image_paths = image_paths[:val_count]
    val_annotation_paths = annotation_paths[:val_count]
    
    # Datasets
    train_ds = FaceMaskDataset(train_image_paths, train_annotation_paths, shuffle=True)
    val_ds = FaceMaskDataset(val_image_paths, val_annotation_paths, shuffle=False)
    
    # Model
    model = create_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss=yolo_loss)
    
    # Callbacks
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        os.path.join(BASE_DIR, 'model_checkpoint.keras'), 
        save_best_only=True, 
        monitor='val_loss'
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
    
    # Train
    print("Starting training...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[checkpoint, reduce_lr]
    )
    
    # Save final
    model.save(os.path.join(BASE_DIR, 'face_mask_model.keras'))
    print("Training complete. Model saved.")

if __name__ == "__main__":
    train()
