import os
import glob
import cv2
import numpy as np

def generate_yolo_labels(base_dir="dataset"):
    images_dir = os.path.join(base_dir, "images")
    masks_dir = os.path.join(base_dir, "masks")
    labels_dir = os.path.join(base_dir, "labels")
    
    os.makedirs(labels_dir, exist_ok=True)
    
    mask_files = glob.glob(os.path.join(masks_dir, "*.png"))
    if not mask_files:
        print("masks folder is empty! First collect dataset in CARLA.")
        return
        
    print(f"Found {len(mask_files)} masks. Starting YOLO labels generation...")
    
    for mask_path in mask_files:
        filename = os.path.basename(mask_path)
        frame_id = os.path.splitext(filename)[0]
        label_path = os.path.join(labels_dir, f"{frame_id}.txt")
        
        # Read mask. CARLA saves it in BGRA format
        # R (channel 2) = Semantic class (10 = Vehicle)
        # G (channel 1) and B (channel 0) = Instance ID
        img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
            
        h, w = img.shape[:2]
        
        # Extract only vehicle pixels (class 10)
        # In OpenCV BGR format, R is index 2
        vehicle_mask = (img[:, :, 2] == 10)
        
        if not np.any(vehicle_mask):
            # No vehicles in the frame
            open(label_path, 'w').close()
            continue
            
        # Create a unique ID for each vehicle based on G and B channels
        # Shift G channel by 8 bits and add B channel
        instance_ids = img[:, :, 1].astype(np.uint16) << 8 | img[:, :, 0].astype(np.uint16)
        
        # Keep only IDs belonging to vehicles
        vehicle_instances = instance_ids[vehicle_mask]
        unique_vehicles = np.unique(vehicle_instances)
        
        yolo_lines = []
        
        for v_id in unique_vehicles:
            # Find pixel coordinates of a specific vehicle
            y_indices, x_indices = np.where((instance_ids == v_id) & vehicle_mask)
            
            if len(y_indices) < 50:
                # Ignore vehicles with less than 50 visible pixels (too far or 99% occluded)
                continue
                
            min_x, max_x = np.min(x_indices), np.max(x_indices)
            min_y, max_y = np.min(y_indices), np.max(y_indices)
            
            # Convert to YOLO format (normalized coordinates 0-1)
            x_center = (min_x + max_x) / 2.0 / w
            y_center = (min_y + max_y) / 2.0 / h
            bbox_w = (max_x - min_x) / w
            bbox_h = (max_y - min_y) / h
            
            # class_id = 0 (we only have one class - vehicle)
            yolo_lines.append(f"0 {x_center:.6f} {y_center:.6f} {bbox_w:.6f} {bbox_h:.6f}")
            
        # Write result to .txt
        with open(label_path, 'w') as f:
            f.write("\n".join(yolo_lines))
            
    print(f"✅ Done! Generated {len(mask_files)} .txt files in folder {labels_dir}")

if __name__ == "__main__":
    # Make sure you have opencv-python installed: pip install opencv-python
    generate_yolo_labels()
