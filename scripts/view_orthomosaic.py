import os
import rasterio
import matplotlib.pyplot as plt
import numpy as np

# Create outputs directory if it doesn't exist
os.makedirs('outputs', exist_ok=True)

def visualize_orthomosaic(input_path, output_path):
    """Visualizes and saves the orthomosaic as an image file."""
    with rasterio.open(input_path) as src:
        # Read RGB bands (1,2,3) or first 3 bands if >3
        if src.count >= 3:
            bands = [1, 2, 3]
        else:
            bands = [1] * 3  # Grayscale
        
        image = src.read(bands)
        
        # Convert to channels-last format
        image = np.transpose(image, (1, 2, 0))
        
        # Normalize 16-bit to 8-bit if needed
        if image.dtype == np.uint16:
            image = (image / 256).astype(np.uint8)
        
        # Plot and save
        plt.figure(figsize=(12, 10))
        plt.imshow(image)
        plt.axis('off')
        plt.title('Orthomosaic (Stitched Image)')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Orthomosaic saved to: {output_path}")

# Paths (modify if needed)
orthomosaic_path = 'data/odm_orthophoto/odm_orthophoto.tif'
output_image_path = 'outputs/orthomosaic_visualization.png'

# Generate visualization
visualize_orthomosaic(orthomosaic_path, output_image_path)
