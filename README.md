# Drone-Based Reforestation Project

This project focuses on using drone imagery and computer vision techniques to plan and simulate reforestation efforts. It includes scripts for processing drone imagery, detecting trees, planning optimal flight paths for planting, and simulating the reforestation process.

## Key Features

-   **Image Processing:** Utilizes libraries like `rasterio` and `opencv_python` to process orthomosaics, DSMs (Digital Surface Models), and DTMs (Digital Terrain Models).
-   **Tree Detection:** Employs `deepforest` for identifying tree locations within the orthomosaic.
-   **Path Planning:** Generates efficient planting paths based on identified viable areas, avoiding existing trees, roads, and steep slopes.
-   **Simulation:** Simulates drone flight and reforestation, providing visualizations of the planting process.

## Folder Structure

-   `data/`: Contains drone imagery, elevation models, and output from OpenDroneMap (ODM) processing.
-   `datasets/`: Includes sample drone datasets.
-   `outputs/`: Contains generated canopy height models, planting paths, and simulation results.
-   `scripts/`: Python scripts for generating CHMs, planning paths, simulating drone flights, and detecting trees.

## Scripts

-   [`generate_chm.py`](https://github.com/lemonredwood/drone-based-reforestation/blob/main/scripts/generate_chm.py): Generates a Canopy Height Model (CHM) from DSM and DTM data.
-   [`path_planning.py`](https://github.com/lemonredwood/drone-based-reforestation/blob/main/scripts/path_planning.py): Implements path planning algorithms for reforestation, considering factors like tree locations, roads, and slope.
-   [`simulate.py`](https://github.com/lemonredwood/drone-based-reforestation/blob/main/scripts/simulate.py): Simulates drone flight along a planned path, creating an animation of the reforestation process.
-   [`sim_video.py`](https://github.com/lemonredwood/drone-based-reforestation/blob/main/scripts/sim_video.py): Renders a 2.5D MP4 of the drone flying the planned path over the orthophoto with a CHM overlay (writes to `outputs/sim_results/`).
-   [`build_results_page.py`](https://github.com/lemonredwood/drone-based-reforestation/blob/main/scripts/build_results_page.py): Builds the interactive results page in `results_page/`: map layers, headline figures and GPS waypoints.
-   [`tree_detection.py`](https://github.com/lemonredwood/drone-based-reforestation/blob/main/scripts/tree_detection.py): Uses a DeepForest model to detect tree locations in orthomosaic imagery.
-   [`view_orthomosaic.py`](https://github.com/lemonredwood/drone-based-reforestation/blob/main/scripts/view_orthomosaic.py): Visualizes the orthomosaic.

## Usage

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Process Data:** Process drone imagery using OpenDroneMap (ODM) and place the outputs in the `data/` directory.

3.  **Run Analysis Scripts:** Run the scripts in the following order to execute the full workflow:
    ```bash
    python scripts/generate_chm.py
    python scripts/view_orthomosaic.py
    python scripts/tree_detection.py
    python scripts/path_planning.py
    python scripts/simulate.py
    python scripts/sim_video.py   # optional: MP4 render
    python scripts/build_results_page.py   # interactive results page
    ```