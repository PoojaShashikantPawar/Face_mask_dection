import cv2
import matplotlib.pyplot as plt
import numpy as np
from .config import CLASS_MAP, CLASSES

def visualize_sample(image, boxes, labels, scores=None):
    """
    image: numpy array (H, W, 3)
    boxes: numpy array (N, 4) [xmin, ymin, xmax, ymax]
    labels: numpy array (N,)
    """
    img = image.copy()
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
        
    for i, box in enumerate(boxes):
        xmin, ymin, xmax, ymax = box.astype(int)
        label_idx = int(labels[i])
        label_name = CLASSES[label_idx]
        
        color = (0, 255, 0)
        if label_name == 'without_mask':
            color = (255, 0, 0)
        elif label_name == 'mask_weared_incorrect':
            color = (255, 255, 0)
            
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, 2)
        
        text = label_name
        if scores is not None:
            text += f" {scores[i]:.2f}"
            
        cv2.putText(img, text, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
    plt.figure(figsize=(10, 10))
    plt.imshow(img)
    plt.axis('off')
    plt.show()

def decode_grid_output(output, grid_size=7, threshold=0.5):
    """
    output: (7, 7, 8)
    Returns: boxes, labels, scores
    """
    boxes = []
    labels = []
    scores = []
    
    # Sigmoid activations were not applied in model output layer (linear), 
    # so we apply them here as in loss function
    # output[..., 0:1] -> sigmoid (conf)
    # output[..., 1:3] -> sigmoid (xy)
    # output[..., 3:5] -> sigmoid (wh)
    # output[..., 5:] -> softmax (class)
    
    # Using numpy for post-processing
    import numpy as np
    
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
        
    def softmax(x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum(axis=-1, keepdims=True)
        
    conf = sigmoid(output[..., 0])
    xy = sigmoid(output[..., 1:3])
    wh = sigmoid(output[..., 3:5])
    classes = softmax(output[..., 5:])
    
    for row in range(grid_size):
        for col in range(grid_size):
            score = conf[row, col]
            if score > threshold:
                # Get class
                class_idx = np.argmax(classes[row, col])
                class_score = classes[row, col, class_idx]
                
                # Final score
                final_score = score * class_score
                if final_score > threshold:
                    # Decode box
                    cx = (xy[row, col, 0] + col) / grid_size
                    cy = (xy[row, col, 1] + row) / grid_size
                    w = wh[row, col, 0]
                    h = wh[row, col, 1]
                    
                    xmin = cx - w/2
                    ymin = cy - h/2
                    xmax = cx + w/2
                    ymax = cy + h/2
                    
                    # Scale to image size (assuming normalized)
                    # We return normalized boxes
                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(class_idx)
                    scores.append(final_score)
                    
    return np.array(boxes), np.array(labels), np.array(scores)

def non_max_suppression(boxes, scores, iou_threshold=0.5):
    if len(boxes) == 0:
        return [], []
        
    # Convert to x1, y1, x2, y2
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    
    area = (x2 - x1) * (y2 - y1)
    idxs = np.argsort(scores)
    
    pick = []
    
    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)
        
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        
        overlap = (w * h) / area[idxs[:last]]
        
        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > iou_threshold)[0])))
        
    return pick

