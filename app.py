import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from src.config import *
from src.utils import decode_grid_output, non_max_suppression, visualize_sample


# Load model
@st.cache_resource
def load_model():
    model_path = os.path.join(BASE_DIR, 'face_mask_model.keras')
    if not os.path.exists(model_path):
        return None
    return tf.keras.models.load_model(model_path, compile=False)

st.title("Face Mask Detection")
st.write("Upload an image to detect face masks.")

model = load_model()

if model is None:
    st.warning("Model not found! Please train the model first.")
else:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Image', use_column_width=True)
        
        if st.button('Detect'):
            # Preprocess
            img_array = np.array(image)
            h, w, _ = img_array.shape
            
            # Resize for model
            input_img = tf.image.resize(img_array, IMAGE_SIZE)
            input_img = input_img / 127.5 - 1.0
            input_img = tf.expand_dims(input_img, 0)
            
            # Predict
            pred = model.predict(input_img)
            
            # Decode
            boxes, labels, scores = decode_grid_output(pred[0])
            
            # NMS
            idxs = non_max_suppression(boxes, scores)
            if len(idxs) > 0:
                boxes = boxes[idxs]
                labels = labels[idxs]
                scores = scores[idxs]
                
                # Scale boxes back to original image size
                # boxes are normalized [0, 1]
                boxes[:, 0] *= w
                boxes[:, 1] *= h
                boxes[:, 2] *= w
                boxes[:, 3] *= h
                
                # Visualize
                # We need to draw on the original image
                img_draw = img_array.copy()
                
                for i, box in enumerate(boxes):
                    xmin, ymin, xmax, ymax = box.astype(int)
                    label_idx = int(labels[i])
                    label_name = CLASSES[label_idx]
                    score = scores[i]
                    
                    color = (0, 255, 0)
                    if label_name == 'without_mask':
                        color = (255, 0, 0)
                    elif label_name == 'mask_weared_incorrect':
                        color = (255, 255, 0)
                        
                    cv2.rectangle(img_draw, (xmin, ymin), (xmax, ymax), color, 3)
                    text = f"{label_name} {score:.2f}"
                    cv2.putText(img_draw, text, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                st.image(img_draw, caption='Detections', use_column_width=True)
            else:
                st.write("No detections found.")
