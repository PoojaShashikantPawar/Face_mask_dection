import os
import xml.etree.ElementTree as ET
import numpy as np
import tensorflow as tf
from .config import *

def parse_annotation(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    boxes = []
    labels = []
    
    # Get image size from xml to normalize
    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)
    
    for obj in root.findall('object'):
        name = obj.find('name').text
        if name not in CLASS_MAP:
            continue
            
        label = CLASS_MAP[name]
        
        bndbox = obj.find('bndbox')
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('ymax').text)
        
        # Normalize to [0, 1]
        boxes.append([xmin/width, ymin/height, xmax/width, ymax/height])
        labels.append(label)
        
    return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int32)

def load_data_paths():
    image_paths = []
    annotation_paths = []
    
    if not os.path.exists(ANNOTATIONS_DIR):
        return [], []

    xml_files = [f for f in os.listdir(ANNOTATIONS_DIR) if f.endswith('.xml')]
    
    for xml_file in xml_files:
        basename = os.path.splitext(xml_file)[0]
        img_name = basename + '.png'
        img_path = os.path.join(IMAGES_DIR, img_name)
        
        if not os.path.exists(img_path):
            img_name = basename + '.jpg'
            img_path = os.path.join(IMAGES_DIR, img_name)
            
        if os.path.exists(img_path):
            image_paths.append(img_path)
            annotation_paths.append(os.path.join(ANNOTATIONS_DIR, xml_file))
            
    return image_paths, annotation_paths

def encode_grid(boxes, labels, grid_size=7):
    """
    boxes: (N, 4) [xmin, ymin, xmax, ymax] normalized
    labels: (N,)
    Returns: (grid_size, grid_size, 5 + NUM_CLASSES)
    """
    target = np.zeros((grid_size, grid_size, 5 + NUM_CLASSES), dtype=np.float32)
    
    for i, box in enumerate(boxes):
        xmin, ymin, xmax, ymax = box
        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2
        w = xmax - xmin
        h = ymax - ymin
        
        # Grid cell coordinates
        col = int(cx * grid_size)
        row = int(cy * grid_size)
        
        if col >= grid_size: col = grid_size - 1
        if row >= grid_size: row = grid_size - 1
        
        # If cell is empty, fill it (simple YOLOv1 logic)
        if target[row, col, 0] == 0:
            # Objectness
            target[row, col, 0] = 1.0
            
            # Box coordinates relative to cell
            # cx_cell = cx * grid_size - col
            # cy_cell = cy * grid_size - row
            # Actually, let's predict absolute relative to image for simplicity in this custom head
            # Or relative to cell. Relative to cell is better for stability.
            target[row, col, 1] = cx * grid_size - col
            target[row, col, 2] = cy * grid_size - row
            target[row, col, 3] = w
            target[row, col, 4] = h
            
            # Class one-hot
            target[row, col, 5 + labels[i]] = 1.0
            
    return target

class FaceMaskDataset(tf.keras.utils.Sequence):
    def __init__(self, image_paths, annotation_paths, batch_size=BATCH_SIZE, target_size=IMAGE_SIZE, shuffle=True, grid_size=7):
        self.image_paths = image_paths
        self.annotation_paths = annotation_paths
        self.batch_size = batch_size
        self.target_size = target_size
        self.shuffle = shuffle
        self.grid_size = grid_size
        self.indexes = np.arange(len(self.image_paths))
        if self.shuffle:
            np.random.shuffle(self.indexes)
            
    def __len__(self):
        return int(np.floor(len(self.image_paths) / self.batch_size))
    
    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        
        batch_images = []
        batch_targets = []
        
        for k in indexes:
            img_path = self.image_paths[k]
            xml_path = self.annotation_paths[k]
            
            # Load and resize image
            img = tf.io.read_file(img_path)
            img = tf.image.decode_image(img, channels=3, expand_animations=False)
            img = tf.image.resize(img, self.target_size)
            img = img / 127.5 - 1.0 # MobileNetV2 expects [-1, 1]
            
            # Parse and encode annotations
            boxes, labels = parse_annotation(xml_path)
            target = encode_grid(boxes, labels, self.grid_size)
            
            batch_images.append(img)
            batch_targets.append(target)
            
        return np.array(batch_images), np.array(batch_targets)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)
