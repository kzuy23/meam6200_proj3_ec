from heapq import heappush, heappop # Recommended
import numpy as np

from flightsim.world import World
from .occupancy_map import OccupancyMap # Recommended

def graph_search(world, resolution, margin, start, goal, astar):
    """
    Parameters:
        world,      World object representing the environment obstacles
        resolution, xyz resolution in meters for an occupancy map, shape=(3,)
        margin,     minimum allowed distance in meters from path to obstacles.
        start,      xyz position in meters, shape=(3,)
        goal,       xyz position in meters, shape=(3,)
        astar,      if True use A*, else use Dijkstra
    Output:
        return a tuple (path, nodes_expanded)
        path,       xyz position coordinates along the path in meters with
                    shape=(N,3). These are typically the centers of visited
                    voxels of an occupancy map. The first point must be the
                    start and the last point must be the goal. If no path
                    exists, return None.
        nodes_expanded, the number of nodes that have been expanded
    """

    # create occupancy grid
    occ_map = OccupancyMap(world, resolution, margin)
    
    # start and goal positions in grid indices
    start_index = tuple(occ_map.metric_to_index(start))
    goal_index = tuple(occ_map.metric_to_index(goal))
    
    # exit if the start or goal positions are occupied
    if occ_map.is_occupied_index(start_index) or occ_map.is_occupied_index(goal_index):
        return None, 0

    # priority queue
    Q = []
    counter = 0 # for two nodes having same priority
    
    # store g[v]
    g = {start_index: 0}
    
    # store parent node p[v]
    p = {start_index: None}
    
    # set for expanded nodes 
    closed_set = set()
    
    # heuristic function for A*
    def heuristic(node_index):
        """
        Heuristic h(v): estimated cost-to-go from node to goal.
        For Dijkstra: h(v) = 0 (no heuristic)
        For A*: h(v) = Euclidean distance to goal (admissible and consistent)
        """
        if not astar:
            return 0.0
        
        # compute Euclidean dist between node center and goal center
        node_pos = occ_map.index_to_metric_center(node_index)
        goal_pos = occ_map.index_to_metric_center(goal_index)
        return np.linalg.norm(goal_pos - node_pos)
    
    
    # initialize priority queue
    f_start = g[start_index] + heuristic(start_index)
    heappush(Q, (f_start, counter, start_index))
    counter += 1
    
    # define 26 neighbors
    neighbor_offsets = []
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dz in [-1, 0, 1]:
                if dx == 0 and dy == 0 and dz == 0:
                    continue  
                neighbor_offsets.append((dx, dy, dz))
    
    # track the expanded nodes
    nodes_expanded = 0
    
    # While goal is in Q and min cost in Q is finite
    while Q:
        # pop node u with minimum f[u]
        f_u, _, u = heappop(Q)
        
        # skip when already expanded
        if u in closed_set:
            continue
        
        # mark u as expanded
        closed_set.add(u)
        nodes_expanded += 1
        
        # check if reached goal
        if u == goal_index:
            # path reconstruction
            path_indices = []
            current = u
            while current is not None:
                path_indices.append(current)
                current = p[current]
            path_indices.reverse()
            
            # convert grid indices to metric coordinates
            path_voxels = np.array([occ_map.index_to_metric_center(idx) 
                                   for idx in path_indices])
            
            path = path_voxels.copy()
            # use start and goal position from JSON files
            path[0] = start   
            path[-1] = goal   
            
            return path, nodes_expanded
        
        # check neighbors of u
        for offset in neighbor_offsets:
            # compute neighbor index
            v = (u[0] + offset[0], 
                 u[1] + offset[1], 
                 u[2] + offset[2])
            
            # skip if the neighbor is occupied
            if not occ_map.is_valid_index(v) or occ_map.is_occupied_index(v):
                continue
            
            # skip if expanded already
            if v in closed_set:
                continue
            
            # edge cost
            u_pos = occ_map.index_to_metric_center(u)
            v_pos = occ_map.index_to_metric_center(v)
            edge_cost = np.linalg.norm(v_pos - u_pos)
            
            # g-score
            d = g[u] + edge_cost
            
            # update neighbors if better path found
            if v not in g or d < g[v]:
                g[v] = d
                p[v] = u
                
                # compute f[v] and add to priority queue
                f_v = g[v] + heuristic(v)
                heappush(Q, (f_v, counter, v))
                counter += 1
    
    # no path
    return None, nodes_expanded