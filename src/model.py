import tensorflow as tf
from tensorflow.keras import layers, models, applications
from .config import *

def create_model(input_shape=IMAGE_SIZE + (3,), grid_size=7):
    # Backbone
    base_model = applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base_model.trainable = False # Freeze first
    
    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    
    # MobileNetV2 output is 7x7x1280 for 224x224 input
    
    # Detection Head
    x = layers.Conv2D(256, (3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    # Output: 7x7x(5 + NUM_CLASSES)
    # 5: [conf, x, y, w, h]
    # NUM_CLASSES: [p1, p2, p3]
    output_filters = 5 + NUM_CLASSES
    outputs = layers.Conv2D(output_filters, (1, 1), activation='linear')(x)
    
    # Reshape is not strictly needed if we keep it as (7, 7, filters)
    
    model = models.Model(inputs, outputs)
    return model

def yolo_loss(y_true, y_pred):
    # y_true/pred: (batch, 7, 7, 8)
    # 0: conf, 1: x, 2: y, 3: w, 4: h, 5-7: classes
    
    # Masks
    object_mask = y_true[..., 0:1] # (batch, 7, 7, 1)
    no_object_mask = 1 - object_mask
    
    # 1. Coordinate Loss (x, y, w, h) - only for cells with objects
    # Use sigmoid for x, y (relative to cell 0-1) and w, h (0-1)
    # But our model outputs linear, so we apply sigmoid here or in model?
    # Let's apply sigmoid in loss or use from_logits=True equivalent.
    # Simpler: Apply sigmoid activation in model for coords and conf, softmax for classes?
    # Mixing activations in one Conv2D is hard.
    # Better: Split outputs in loss.
    
    pred_conf = tf.sigmoid(y_pred[..., 0:1])
    pred_xy = tf.sigmoid(y_pred[..., 1:3])
    pred_wh = tf.sigmoid(y_pred[..., 3:5]) # Assuming w, h are normalized 0-1
    pred_class = tf.nn.softmax(y_pred[..., 5:])
    
    true_conf = y_true[..., 0:1]
    true_xy = y_true[..., 1:3]
    true_wh = y_true[..., 3:5]
    true_class = y_true[..., 5:]
    
    # Coordinate loss
    xy_loss = object_mask * tf.square(true_xy - pred_xy)
    wh_loss = object_mask * tf.square(tf.sqrt(true_wh) - tf.sqrt(pred_wh)) # Sqrt for size stability
    coord_loss = tf.reduce_sum(xy_loss + wh_loss)
    
    # Confidence loss
    # Object present
    conf_loss_obj = object_mask * tf.square(true_conf - pred_conf)
    # Object absent (downweight)
    conf_loss_noobj = no_object_mask * tf.square(true_conf - pred_conf) * 0.5
    conf_loss = tf.reduce_sum(conf_loss_obj + conf_loss_noobj)
    
    # Class loss
    class_loss = object_mask * tf.square(true_class - pred_class) # MSE for simplicity or CrossEntropy
    # Categorical Cross Entropy is better
    # class_loss = object_mask * tf.keras.losses.categorical_crossentropy(true_class, pred_class) 
    # But shapes need to match.
    class_loss = tf.reduce_sum(class_loss)
    
    return (coord_loss * 5.0 + conf_loss + class_loss) / tf.cast(tf.shape(y_true)[0], tf.float32)
