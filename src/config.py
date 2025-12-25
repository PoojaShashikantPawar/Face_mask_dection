import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
ANNOTATIONS_DIR = os.path.join(DATA_DIR, 'annotations')

# Model Config
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 3
CLASSES = ['with_mask', 'without_mask', 'mask_weared_incorrect']
CLASS_MAP = {name: idx for idx, name in enumerate(CLASSES)}

# Training Config
LEARNING_RATE = 1e-4
EPOCHS = 10
TEST_SPLIT = 0.1
VAL_SPLIT = 0.1
