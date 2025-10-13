import os
import numpy as np
import matplotlib.pyplot as plt
from deepforest import main
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import rasterio
import torch
import gc
from deepforest import visualize

gc.collect()
torch.cuda.empty_cache() if torch.cuda.is_available() else None

os.makedirs('outputs', exist_ok=True)

print("Starting tree detection using DeepForest...")

# Load and initialize the model
model = main.deepforest()
model.use_release()
print("Model loaded successfully.")

try:

    image_path = 'data/odm_orthophoto/odm_orthophoto.tif'
    
    # Process orthomosaic and remove alpha channel if present
    with rasterio.open(image_path) as src:
        if src.count == 4:
            rgb_data = src.read([1, 2, 3])
            
            # Create a temporary 3-band GeoTIFF
            temp_path = 'outputs/temp_rgb.tif'
            
            # Copy metadata from source
            meta = src.meta.copy()
            meta.update({'count': 3, 'dtype': 'uint8'})
            
            with rasterio.open(temp_path, 'w', **meta) as dst:
                dst.write(rgb_data)
            
            print(f"Created temporary 3-band image at: {temp_path}")
            detection_path = temp_path
        else:
            detection_path = image_path
    
    # Detect trees
    boxes = model.predict_tile(detection_path)

    if isinstance(boxes, np.ndarray):
        boxes = pd.DataFrame(boxes, columns=['xmin', 'ymin', 'xmax', 'ymax', 'score', 'label'])
    boxes['label'] = 1  # Assign numeric labels
    
    # Save results to CSV
    boxes.to_csv('outputs/tree_positions.csv', index=False)
    print(f"Tree positions saved to outputs/tree_positions.csv")
    
    print("Generating visualization...")
    with rasterio.open(detection_path) as src:
    # Read and normalize image data
        image = src.read([1, 2, 3])  # Read RGB bands
    
    # Convert to 8-bit (0-255) if needed
        if image.dtype != np.uint8:
        # Normalize to 0-255 range
            image = image.astype(np.float32)
            image = (image - image.min()) / (image.max() - image.min()) * 255
            image = image.astype(np.uint8)
    
    # Transpose to channels-last format
        image = np.transpose(image, (1, 2, 0))

# Create figure and plot
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(image)

# Plot bounding boxes
    for _, row in boxes.iterrows():
        xmin, ymin, xmax, ymax = row['xmin'], row['ymin'], row['xmax'], row['ymax']
        width = xmax - xmin
        height = ymax - ymin
        rect = plt.Rectangle((xmin, ymin), width, height, 
                            linewidth=1, edgecolor='red', facecolor='none')
        ax.add_patch(rect)

    ax.annotate(f'Total Trees Detected: {len(boxes)}', 
                xy=(0.05, 0.05), 
                xycoords='axes fraction',
                bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="red", alpha=0.8),
                fontsize=12)

    plt.title('Tree Detection Results', fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('outputs/detected_trees.png', dpi=300, bbox_inches='tight')
    print(f"Tree detection visualization saved to outputs/detected_trees.png")

    if 'temp_path' in locals() and os.path.exists(temp_path):
        try:
            os.remove(temp_path)
            print(f"Cleaned up temporary file: {temp_path}")
        except:
            print(f"Note: Could not remove temporary file: {temp_path}")

except FileNotFoundError as e:
    print(f"Error: {e}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
