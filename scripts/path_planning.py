import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
import matplotlib.pyplot as plt
import os
from scipy.spatial import distance

class ReforestationPlanner:
    def __init__(self):
        # File paths
        self.ORTHO_PATH = r'data/odm_orthophoto/odm_orthophoto.tif'
        self.DSM_PATH = r'data/odm_dem/dsm.tif'
        self.DTM_PATH = r'data/odm_dem/dtm.tif'
        self.TREE_CSV = r'outputs/tree_positions.csv'
        
        # Load and align all raster data and initialize masks
        self.ortho, self.ortho_mask = self._load_ortho_with_mask()
        self.dsm = self._load_dem(self.DSM_PATH)
        self.dtm = self._load_dem(self.DTM_PATH)
        self._align_dimensions()
        self.height, self.width = self.dsm.shape
        self.forest_mask = np.zeros((self.height, self.width), dtype=bool)
        self.road_mask = np.zeros_like(self.forest_mask)
        self.slope_mask = np.zeros_like(self.forest_mask)
        self.viable_area = None

    def _load_ortho_with_mask(self):
        # Load orthomosaic and create mask of valid data
        with rasterio.open(self.ORTHO_PATH) as src:
            data = src.read()
            if data.ndim == 3:
                mask = np.any(data > 0, axis=0)
                return data.transpose(1, 2, 0), mask
            else:
                mask = data[0] > 0
                return data[0], mask

    def _load_dem(self, path):
        # Load elevation model as 2D array
        with rasterio.open(path) as src:
            return src.read(1)

    def _align_dimensions(self):
        # Crop all rasters and masks to smallest common dimensions
        h = min(self.ortho.shape[0], self.dsm.shape[0], self.dtm.shape[0], self.ortho_mask.shape[0])
        w = min(self.ortho.shape[1], self.dsm.shape[1], self.dtm.shape[1], self.ortho_mask.shape[1])
        if self.ortho.ndim == 3:
            self.ortho = self.ortho[:h, :w, :]
        else:
            self.ortho = self.ortho[:h, :w]
        self.ortho_mask = self.ortho_mask[:h, :w]
        self.dsm = self.dsm[:h, :w]
        self.dtm = self.dtm[:h, :w]

    def load_trees(self, buffer=25):
        # Exclude buffered regions around detected trees
        try:
            df = pd.read_csv(self.TREE_CSV)
            for _, row in df.iterrows():
                if 'xmin' in df.columns:
                    x1 = max(0, int(row['xmin']) - buffer)
                    y1 = max(0, int(row['ymin']) - buffer)
                    x2 = min(self.width, int(row['xmax']) + buffer)
                    y2 = min(self.height, int(row['ymax']) + buffer)
                    self.forest_mask[y1:y2, x1:x2] = True
                elif 'x' in df.columns and 'y' in df.columns:
                    x, y = int(row['x']), int(row['y'])
                    radius = buffer
                    y_min = max(0, y - radius)
                    y_max = min(self.height, y + radius + 1)
                    x_min = max(0, x - radius)
                    x_max = min(self.width, x + radius + 1)
                    y_coords, x_coords = np.ogrid[y_min:y_max, x_min:x_max]
                    dist = np.sqrt((x_coords - x)**2 + (y_coords - y)**2)
                    circle_mask = dist <= radius
                    self.forest_mask[y_min:y_max, x_min:x_max] |= circle_mask
        except Exception as e:
            print(f"Tree loading error: {str(e)}")
        self.forest_mask = ndimage.binary_dilation(self.forest_mask, iterations=2)

    def detect_roads(self, brightness_thresh=160, texture_thresh=35):
        # Mask roads using brightness and texture
        if self.ortho.ndim == 3:
            gray = np.mean(self.ortho, axis=2)
        else:
            gray = self.ortho
        texture = ndimage.uniform_filter(gray**2, size=7) - ndimage.uniform_filter(gray, size=7)**2
        self.road_mask = (gray > brightness_thresh) & (texture < texture_thresh)
        self.road_mask = ndimage.binary_closing(self.road_mask, iterations=4)
        self.road_mask = ndimage.binary_dilation(self.road_mask, iterations=2)

    def calculate_slope(self, max_degrees=12):
        # Mask out steep slopes
        dx, dy = np.gradient(self.dtm)
        self.slope_mask = np.degrees(np.arctan(np.sqrt(dx**2 + dy**2))) < max_degrees

    def find_viable_area(self):
        # Combine all masks and keep largest contiguous viable region
        self.viable_area = (
            self.slope_mask & 
            ~self.forest_mask & 
            ~self.road_mask &
            self.ortho_mask
        )
        self.viable_area = ndimage.binary_erosion(self.viable_area, iterations=2)
        self.viable_area = ndimage.binary_opening(self.viable_area, iterations=3)
        labels, num_features = ndimage.label(self.viable_area)
        if num_features > 0:
            largest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
            self.viable_area = (labels == largest)
        else:
            print("No viable planting areas found!")
            self.viable_area = np.zeros_like(self.slope_mask)

    def generate_path(self, row_spacing=40, point_spacing=50):
        # Generate zig-zag planting path with specified spacing
        rows, cols = np.where(self.viable_area)
        if len(rows) == 0:
            print("Warning: No viable areas found for planting!")
            return np.array([])
        path = []
        min_row, max_row = rows.min(), rows.max()
        min_col, max_col = cols.min(), cols.max()
        for i, y in enumerate(range(min_row, max_row, row_spacing)):
            if y >= self.height:
                continue
            x_range = range(min_col, max_col) if i%2 == 0 else range(max_col-1, min_col-1, -1)
            row_points = []
            last_added_x = None
            for x in x_range:
                if x < self.width and self.viable_area[y, x]:
                    if last_added_x is None or abs(x - last_added_x) >= point_spacing:
                        row_points.append((x, y))
                        last_added_x = x
            path.extend(row_points)
        return np.array(path) if path else np.array([])

    def simplify_path(self, path, epsilon=10):
        # Reduce number of waypoints using Douglas-Peucker algorithm
        if len(path) <= 2:
            return path
        def _simplify(points, start, end, epsilon):
            if end <= start + 1:
                return []
            line = np.array([points[start], points[end]])
            dists = []
            for i in range(start+1, end):
                p = points[i]
                d = np.abs(np.cross(line[1]-line[0], line[0]-p)) / distance.euclidean(line[1], line[0])
                dists.append(d)
            max_dist = max(dists) if dists else 0
            index = dists.index(max_dist) + start + 1 if dists else start
            if max_dist > epsilon:
                results1 = _simplify(points, start, index, epsilon)
                results2 = _simplify(points, index, end, epsilon)
                return results1 + [index] + results2
            else:
                return []
        indices = [0]
        indices.extend(_simplify(path, 0, len(path)-1, epsilon))
        indices.append(len(path)-1)
        indices.sort()
        return path[indices]

    def visualize_and_save(self, path):
        # Visualize orthomosaic, masks, and path; save results
        plt.figure(figsize=(15, 15))
        if self.ortho.ndim == 3:
            plt.imshow(self.ortho)
        else:
            plt.imshow(self.ortho, cmap='gray')
        plt.imshow(self.forest_mask, cmap='Reds', alpha=0.3, vmin=0, vmax=1)
        plt.imshow(self.road_mask, cmap='Greys', alpha=0.3, vmin=0, vmax=1)
        plt.imshow(~self.ortho_mask, cmap='Purples', alpha=0.5, vmin=0, vmax=1)
        plt.imshow(self.viable_area, cmap='Greens', alpha=0.3, vmin=0, vmax=1)
        if len(path) > 0:
            plt.plot(path[:,0], path[:,1], 'y-', linewidth=2)
            plt.scatter(path[:,0], path[:,1], c='blue', s=10)
        plt.title('Reforestation Planting Plan\n(Red=Trees, Grey=Roads, Purple=Invalid Data, Green=Viable)')
        plt.axis('off')
        plt.savefig(r'outputs/final_plan.png', dpi=300, bbox_inches='tight')
        plt.close()
        pd.DataFrame(path, columns=['x_pixel', 'y_pixel']).to_csv(r'outputs/path.csv', index=False)

    def debug_masks(self):
        # Save individual masks for debugging
        os.makedirs('outputs', exist_ok=True)
        plt.figure(figsize=(10, 10))
        plt.imshow(self.ortho_mask, cmap='gray')
        plt.title('Orthomosaic Valid Data Mask')
        plt.savefig(r'outputs/ortho_mask.png')
        plt.close()
        plt.figure(figsize=(10, 10))
        plt.imshow(self.forest_mask, cmap='Reds')
        plt.title('Tree Exclusion Mask')
        plt.savefig(r'outputs/forest_mask.png')
        plt.close()
        plt.figure(figsize=(10, 10))
        plt.imshow(self.road_mask, cmap='Greys')
        plt.title('Road Exclusion Mask')
        plt.savefig(r'outputs/road_mask.png')
        plt.close()
        plt.figure(figsize=(10, 10))
        plt.imshow(self.viable_area, cmap='Greens')
        plt.title('Final Viable Area Mask')
        plt.savefig(r'outputs/viable_mask.png')
        plt.close()

if __name__ == "__main__":
    os.makedirs('outputs', exist_ok=True)
    planner = ReforestationPlanner()
    planner.load_trees(buffer=25)
    planner.detect_roads(brightness_thresh=160, texture_thresh=35)
    planner.calculate_slope(max_degrees=12)
    planner.find_viable_area()
    planner.debug_masks()
    path = planner.generate_path(row_spacing=40, point_spacing=50)
    path = planner.simplify_path(path, epsilon=10)
    planner.visualize_and_save(path)
    print(f"Processing complete! Generated {len(path)} planting waypoints.")
    print(f"Files saved to:\n- outputs\\final_plan.png\n- outputs\\path.csv")
