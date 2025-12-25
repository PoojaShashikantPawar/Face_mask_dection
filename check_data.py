import os
from src.config import *
from src.dataset import parse_annotation

def check_data():
    if not os.path.exists(IMAGES_DIR) or not os.path.exists(ANNOTATIONS_DIR):
        print("Data directories not found!")
        return
        
    images = os.listdir(IMAGES_DIR)
    xmls = os.listdir(ANNOTATIONS_DIR)
    
    print(f"Found {len(images)} images.")
    print(f"Found {len(xmls)} annotations.")
    
    if len(xmls) > 0:
        sample_xml = os.path.join(ANNOTATIONS_DIR, xmls[0])
        boxes, labels = parse_annotation(sample_xml)
        print(f"Sample {xmls[0]}: {len(boxes)} boxes.")
        print("Boxes:", boxes)
        print("Labels:", labels)

if __name__ == "__main__":
    check_data()
