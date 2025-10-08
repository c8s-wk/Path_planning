import numpy as np
import matplotlib.pyplot as plt
import heapq

# Define the map size
MAP_SIZE = 10

# Create a 10x10 grid map
grid = np.zeros((MAP_SIZE, MAP_SIZE))

# Add some obstacles
obstacles = [(1, 2), (1, 3), (1, 4), (3, 0), (3, 1), (4, 4), (5, 4), (6, 4), (7, 4), (2, 7), (3, 7), (4, 7), (5, 7)]
for obs in obstacles:
    grid[obs] = 1

# Define start and goal points
start = (1, 0)
goal = (9, 9)

# A* algorithm implementation
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(array, start, goal):
    neighbors = [(0,1),(1,0),(-1,0),(0,-1)]
    close_set = set()
    came_from = {}
    gscore = {start:0}
    fscore = {start:heuristic(start, goal)}
    open_heap = []
    heapq.heappush(open_heap, (fscore[start], start))
    
    while open_heap:
        current = heapq.heappop(open_heap)[1]
        
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]
        
        close_set.add(current)
        for i, j in neighbors:
            neighbor = current[0] + i, current[1] + j
            tentative_g_score = gscore[current] + 1
            if 0 <= neighbor[0] < array.shape[0]:
                if 0 <= neighbor[1] < array.shape[1]:
                    if array[neighbor[0]][neighbor[1]] == 1:
                        continue
                else:
                    continue
            else:
                continue
            
            if neighbor in close_set and tentative_g_score >= gscore.get(neighbor, 0):
                continue
            
            if tentative_g_score < gscore.get(neighbor, float('inf')) or neighbor not in [i[1] for i in open_heap]:
                came_from[neighbor] = current
                gscore[neighbor] = tentative_g_score
                fscore[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                heapq.heappush(open_heap, (fscore[neighbor], neighbor))
    
    return []

# Find path using A*
path = astar(grid, start, goal)

# Visualization
fig, ax = plt.subplots()
ax.imshow(grid, cmap='gray')

# Plot start and goal
ax.plot(start[1], start[0], "go", label="Start")
ax.plot(goal[1], goal[0], "ro", label="Goal")

# Plot path
if path:
    path_x = [p[1] for p in path]
    path_y = [p[0] for p in path]
    ax.plot(path_x, path_y, "b-", label="Path")

# Add legend and grid
ax.legend()
ax.set_xticks(np.arange(-0.5, MAP_SIZE, 1), minor=True)
ax.set_yticks(np.arange(-0.5, MAP_SIZE, 1), minor=True)
ax.grid(which="minor", color="black", linestyle='-', linewidth=0.5)
ax.tick_params(which="minor", bottom=False, left=False)

plt.title("A* Pathfinding on 10x10 Grid")
plt.show()