import rasterio
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('outputs', exist_ok=True)

with rasterio.open("data/odm_dem/dsm.tif") as dsm, rasterio.open('data/odm_dem/dtm.tif') as dtm:
    dsm_data = dsm.read(1)
    dtm_data = dtm.read(1)

    chm = dsm_data - dtm_data

    with rasterio.open('outputs/chm.tif', 'w', **dsm.meta) as dst:
        dst.write(chm, 1)

    plt.imshow(chm, cmap='viridis')
    plt.colorbar(label='Height (m)')
    plt.title('Canopy Height Model')
    plt.savefig('outputs/chm_visualization.png')
    plt.show()
