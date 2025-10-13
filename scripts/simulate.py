import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os


# Create grid and path (same as before)
grid_size = (200, 200)
grid = np.ones(grid_size, dtype=int)
grid[:25, :] = 0          # Top border
grid[180:, :] = 0         # Bottom border
grid[50:70, 80:120] = 2   # Tree block
grid[120:130, :] = 3      # Horizontal road

# Generate path with strict obstacle avoidance
path = []
for y in range(30, 180, 25):
    x_range = range(10, 190) if (y//25) % 2 == 0 else range(189, 9, -1)
    for x in x_range:
        if grid[y, x] == 1:
            if not path or abs(path[-1][0] - x) >= 15:
                path.append((x, y))

path = np.array(path)
print(f"Generated {len(path)} waypoints")

# Only create animation if path exists
if len(path) > 0:
    fig, ax = plt.subplots(figsize=(10, 10))
    cmap = plt.cm.colors.ListedColormap(['royalblue', 'black', 'lightpink', 'lightblue'])
    ax.imshow(grid, cmap=cmap, norm=plt.Normalize(0, 3))
    
    line, = ax.plot([], [], 'y-', lw=2, label='Path')
    drone, = ax.plot([], [], 'ro', markersize=10, label='Drone')
    waypoints, = ax.plot([], [], 'go', markersize=5, alpha=0.5, label='Waypoints')
    
    ax.legend(loc='upper right')
    ax.set_title('Drone Path Simulation')

    def init():
        line.set_data([], [])
        drone.set_data([], [])
        waypoints.set_data([], [])
        return line, drone, waypoints

    def update(frame):
        line.set_data(path[:frame+1, 0], path[:frame+1, 1])
        drone.set_data([path[frame, 0]], [path[frame, 1]])  # Wrap in lists
        waypoints.set_data(path[:frame+1, 0], path[:frame+1, 1])
        return line, drone, waypoints

    anim = FuncAnimation(fig, update, frames=len(path), init_func=init, blit=True, interval=100)
    anim.save('outputs/drone_path.gif', writer='pillow', fps=15)
    plt.close()
    print("Animation saved successfully!")
else:
    print("No viable path found - cannot create animation")