import numpy as np
import imageio
import os
import torch
from skimage.morphology import label
from shapely.geometry import Point, Polygon
from skimage.draw import polygon as sk_polygon

from parameter import *


def get_cell_position_from_coords(coords, map_info, check_negative=True):
    single_cell = False
    if coords.flatten().shape[0] == 2:
        single_cell = True

    coords = coords.reshape(-1, 2)
    coords_x = coords[:, 0]
    coords_y = coords[:, 1]
    cell_x = ((coords_x - map_info.map_origin_x) / map_info.cell_size)
    cell_y = ((coords_y - map_info.map_origin_y) / map_info.cell_size)

    cell_position = np.around(np.stack((cell_x, cell_y), axis=-1)).astype(int)

    if check_negative:
        assert sum(cell_position.flatten() >= 0) == cell_position.flatten().shape[0], print(cell_position, coords, map_info.map_origin_x, map_info.map_origin_y)
    if single_cell:
        return cell_position[0]
    else:
        return cell_position


def get_coords_from_cell_position(cell_position, map_info):
    cell_position = cell_position.reshape(-1, 2)
    cell_x = cell_position[:, 0]
    cell_y = cell_position[:, 1]
    coords_x = cell_x * map_info.cell_size + map_info.map_origin_x
    coords_y = cell_y * map_info.cell_size + map_info.map_origin_y
    coords = np.stack((coords_x, coords_y), axis=-1)
    coords = np.around(coords, 1)
    if coords.shape[0] == OCCUPIED:
        return coords[0]
    else:
        return coords


def get_free_area_coords(map_info):
    free_indices = np.where(map_info.map == FREE)
    free_cells = np.asarray([free_indices[1], free_indices[0]]).T
    free_coords = get_coords_from_cell_position(free_cells, map_info)
    return free_coords


def get_free_and_connected_map(location, map_info):
    free = (map_info.map == FREE).astype(float)
    labeled_free = label(free, connectivity=2)
    cell = get_cell_position_from_coords(location, map_info)
    label_number = labeled_free[cell[1], cell[0]]
    connected_free_map = (labeled_free == label_number)
    return connected_free_map


def get_updating_node_coords(location, updating_map_info, check_connectivity=True):
    x_min = updating_map_info.map_origin_x
    y_min = updating_map_info.map_origin_y
    x_max = updating_map_info.map_origin_x + (updating_map_info.map.shape[1] - 1) * CELL_SIZE
    y_max = updating_map_info.map_origin_y + (updating_map_info.map.shape[0] - 1) * CELL_SIZE

    if x_min % NODE_RESOLUTION != 0:
        x_min = (x_min // NODE_RESOLUTION + 1) * NODE_RESOLUTION
    if x_max % NODE_RESOLUTION != 0:
        x_max = x_max // NODE_RESOLUTION * NODE_RESOLUTION
    if y_min % NODE_RESOLUTION != 0:
        y_min = (y_min // NODE_RESOLUTION + 1) * NODE_RESOLUTION
    if y_max % NODE_RESOLUTION != 0:
        y_max = y_max // NODE_RESOLUTION * NODE_RESOLUTION

    x_coords = np.arange(x_min, x_max + 0.1, NODE_RESOLUTION)
    y_coords = np.arange(y_min, y_max + 0.1, NODE_RESOLUTION)
    t1, t2 = np.meshgrid(x_coords, y_coords)
    nodes = np.vstack([t1.T.ravel(), t2.T.ravel()]).T
    nodes = np.around(nodes, 1)

    free_connected_map = None

    if not check_connectivity:
        indices = []
        nodes_cells = get_cell_position_from_coords(nodes, updating_map_info).reshape(-1, 2)
        for i, cell in enumerate(nodes_cells):
            assert 0 <= cell[1] < updating_map_info.map.shape[0] and 0 <= cell[0] < updating_map_info.map.shape[1]
            if updating_map_info.map[cell[1], cell[0]] == FREE:
                indices.append(i)
        indices = np.array(indices)
        nodes = nodes[indices].reshape(-1, 2)
    else:
        free_connected_map = get_free_and_connected_map(location, updating_map_info)
        free_connected_map = np.array(free_connected_map)

        indices = []
        nodes_cells = get_cell_position_from_coords(nodes, updating_map_info).reshape(-1, 2)
        for i, cell in enumerate(nodes_cells):
            assert 0 <= cell[1] < free_connected_map.shape[0] and 0 <= cell[0] < free_connected_map.shape[1]
            if free_connected_map[cell[1], cell[0]] == 1:
                indices.append(i)
        indices = np.array(indices)
        nodes = nodes[indices].reshape(-1, 2)

    return nodes, free_connected_map


def get_frontier_in_map(map_info):
    x_len = map_info.map.shape[1]
    y_len = map_info.map.shape[0]
    unknown = (map_info.map == UNKNOWN) * 1
    unknown = np.lib.pad(unknown, ((1, 1), (1, 1)), "constant", constant_values=0)
    unknown_neighbor = unknown[2:][:, 1:x_len + 1] + unknown[:y_len][:, 1:x_len + 1] + unknown[1:y_len + 1][:, 2:] \
                       + unknown[1:y_len + 1][:, :x_len] + unknown[:y_len][:, 2:] + unknown[2:][:, :x_len] + \
                       unknown[2:][:, 2:] + unknown[:y_len][:, :x_len]
    free_cell_indices = np.where(map_info.map.ravel(order="F") == FREE)[0]
    frontier_cell_1 = np.where(1 < unknown_neighbor.ravel(order="F"))[0]
    frontier_cell_2 = np.where(unknown_neighbor.ravel(order="F") < 8)[0]
    frontier_cell_indices = np.intersect1d(frontier_cell_1, frontier_cell_2)
    frontier_cell_indices = np.intersect1d(free_cell_indices, frontier_cell_indices)

    x = np.linspace(0, x_len - 1, x_len)
    y = np.linspace(0, y_len - 1, y_len)
    t1, t2 = np.meshgrid(x, y)
    cells = np.vstack([t1.T.ravel(), t2.T.ravel()]).T
    frontier_cell = cells[frontier_cell_indices]

    frontier_coords = get_coords_from_cell_position(frontier_cell, map_info).reshape(-1, 2)
    if frontier_cell.shape[0] > 0 and FRONTIER_CELL_SIZE != CELL_SIZE:
        frontier_coords = frontier_coords.reshape(-1, 2)
        frontier_coords = frontier_down_sample(frontier_coords)
    else:
        frontier_coords = set(map(tuple, frontier_coords))
    return frontier_coords


def frontier_down_sample(data, voxel_size=FRONTIER_CELL_SIZE):
    voxel_indices = np.array(data / voxel_size, dtype=int).reshape(-1, 2)

    voxel_dict = {}
    for i, point in enumerate(data):
        voxel_index = tuple(voxel_indices[i])

        if voxel_index not in voxel_dict:
            voxel_dict[voxel_index] = point
        else:
            current_point = voxel_dict[voxel_index]
            if np.linalg.norm(point - np.array(voxel_index) * voxel_size) < np.linalg.norm(
                    current_point - np.array(voxel_index) * voxel_size):
                voxel_dict[voxel_index] = point

    downsampled_data = set(map(tuple, voxel_dict.values()))
    return downsampled_data


def is_frontier(location, map_info):
    cell = get_cell_position_from_coords(location, map_info)
    if map_info.map[cell[1], cell[0]] != FREE:
        return False
    else:
        assert cell[1] - 1 > 0 and cell[1] - 1 > 0 and cell[1] + 2 < map_info.map.shape[1] and cell[0] + 2 < map_info.map.shape[0]
        unknwon = map_info.map[cell[1] - 1:cell[1] + 2, cell[0] - 1: cell[0] + 2] == UNKNOWN
        n = np.sum(unknwon)
        if 1 < n < 8:
            return True
        else:
            return False


def check_collision(start, end, map_info):
    collision = False

    start_cell = get_cell_position_from_coords(start, map_info)
    end_cell = get_cell_position_from_coords(end, map_info)
    map = map_info.map

    x0 = start_cell[0]
    y0 = start_cell[1]
    x1 = end_cell[0]
    y1 = end_cell[1]
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    x, y = x0, y0
    error = dx - dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    dx *= 2
    dy *= 2

    while 0 <= x < map.shape[1] and 0 <= y < map.shape[0]:
        k = map.item(int(y), int(x))
        if x == x1 and y == y1:
            break
        if k == OCCUPIED:
            collision = True
            break
        if k == UNKNOWN:
            collision = True
            break
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx
    return collision


def compute_teammate_intent_features(
    node_coords,
    node_utility_norm,
    node_observable_frontiers_list,
    map_info,
    teammate_intents,
    sensor_range,
    fov,
    node_resolution=NODE_RESOLUTION,
    gt_map_info=None,
    n_belief_nodes=None,
):
    """
    Compute 4 normalized [0, 1] spatial & FoV intent channels for earlier-decided teammates:
      0: intent_target_prox           - Gaussian proximity to teammates planned target waypoints
      1: intent_fov_coverage          - Whether node lies within teammates planned FoV cones
      2: intent_frontier_claimed_ratio - Fraction of node observable frontiers covered by teammates FoVs
      3: intent_claimed_utility       - node_utility_norm * intent_frontier_claimed_ratio
    """
    n_nodes = node_coords.shape[0]
    if not teammate_intents:
        return np.zeros((n_nodes, INTENT_INPUT_DIM), dtype=np.float32)

    node_coords_arr = np.asarray(node_coords, dtype=np.float64).reshape(-1, 2)
    targets = np.asarray([t[0] for t in teammate_intents], dtype=np.float64).reshape(-1, 2)
    headings = np.asarray([t[1] for t in teammate_intents], dtype=np.float64)

    # 1. Spatial proximity to planned target nodes
    diff = node_coords_arr[:, None, :] - targets[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    sigma = float(node_resolution)
    prox = np.exp(-dist_sq / (2.0 * sigma * sigma))
    intent_target_prox = np.max(prox, axis=1).astype(np.float32)

    # 2. Planned FoV coverage on graph nodes
    dist = np.sqrt(dist_sq)
    angles = np.degrees(np.arctan2(diff[:, :, 1], diff[:, :, 0])) % 360.0
    ang_diff = np.abs((angles - headings[None, :] + 180.0) % 360.0 - 180.0)
    in_sector = (dist <= sensor_range) & ((dist < 1e-6) | (ang_diff <= fov / 2.0 + 1e-6))

    intent_fov_coverage = np.zeros(n_nodes, dtype=np.float32)
    n_hits, m_hits = np.where(in_sector)
    for ni, mi in zip(n_hits, m_hits):
        d_val = dist[ni, mi]
        score = 1.0 - 0.5 * (d_val / max(float(sensor_range), 1e-6))
        if score <= intent_fov_coverage[ni]:
            continue
        if d_val < 1e-6:
            intent_fov_coverage[ni] = score
            continue
        los_map = map_info
        if gt_map_info is not None and n_belief_nodes is not None and ni >= n_belief_nodes:
            los_map = gt_map_info
        if not check_collision(targets[mi], node_coords_arr[ni], los_map):
            intent_fov_coverage[ni] = score

    # 3. Fraction of node observable frontiers claimed by teammates planned FoVs
    intent_frontier_claimed_ratio = np.zeros(n_nodes, dtype=np.float32)
    unique_frontiers = set()
    if node_observable_frontiers_list is not None:
        for fset in node_observable_frontiers_list:
            if fset:
                unique_frontiers.update(fset)

    if unique_frontiers:
        f_list = list(unique_frontiers)
        f_arr = np.asarray(f_list, dtype=np.float64).reshape(-1, 2)
        f_diff = f_arr[:, None, :] - targets[None, :, :]
        f_dist = np.linalg.norm(f_diff, axis=-1)
        f_angles = np.degrees(np.arctan2(f_diff[:, :, 1], f_diff[:, :, 0])) % 360.0
        f_ang_diff = np.abs((f_angles - headings[None, :] + 180.0) % 360.0 - 180.0)
        f_in_sector = (f_dist <= sensor_range) & ((f_dist < 1e-6) | (f_ang_diff <= fov / 2.0 + 1e-6))

        claimed_frontiers = set()
        claimed_flags = np.zeros(len(f_list), dtype=bool)
        f_hits, fm_hits = np.where(f_in_sector)
        for fi, mi in zip(f_hits, fm_hits):
            if claimed_flags[fi]:
                continue
            if f_dist[fi, mi] < 1e-6 or not check_collision(targets[mi], f_arr[fi], map_info):
                claimed_flags[fi] = True
                claimed_frontiers.add(f_list[fi])

        if claimed_frontiers:
            for ni, fset in enumerate(node_observable_frontiers_list):
                if fset:
                    cnt = sum(1 for pt in fset if pt in claimed_frontiers)
                    intent_frontier_claimed_ratio[ni] = cnt / float(len(fset))

    # 4. Absolute claimed utility
    util_flat = np.asarray(node_utility_norm, dtype=np.float32).reshape(-1)
    intent_claimed_utility = (util_flat * intent_frontier_claimed_ratio).astype(np.float32)

    return np.stack(
        [intent_target_prox, intent_fov_coverage, intent_frontier_claimed_ratio, intent_claimed_utility],
        axis=1,
    )


def create_sensing_mask_fast(location, heading, map_info, sensor_range, fov, labeled_free=None):
    """Fast visibility-aware sensing sector mask sharing a precomputed connected-component map."""
    loc_arr = np.asarray(location, dtype=np.float64)
    location_cell = get_cell_position_from_coords(loc_arr, map_info)
    mask = np.zeros(map_info.map.shape, dtype=bool)
    robot_point = Point(location_cell)

    start_angle = (heading - fov / 2 + 360) % 360
    end_angle = (heading + fov / 2) % 360

    sector_points = [robot_point]
    if start_angle <= end_angle:
        angle_range = np.linspace(start_angle, end_angle, 20)
    else:
        angle_range = np.concatenate([np.linspace(start_angle, 360, 10), np.linspace(0, end_angle, 10)])
    radius_cells = sensor_range / map_info.cell_size
    for angle in angle_range:
        x = location_cell[0] + radius_cells * np.cos(np.radians(angle))
        y = location_cell[1] + radius_cells * np.sin(np.radians(angle))
        sector_points.append(Point(x, y))
    sector_points.append(robot_point)
    sector = Polygon(sector_points)

    x_coords, y_coords = sector.exterior.xy
    y_coords = np.rint(y_coords).astype(int)
    x_coords = np.rint(x_coords).astype(int)
    rr, cc = sk_polygon(
        [int(round(y)) for y in y_coords],
        [int(round(x)) for x in x_coords],
        shape=mask.shape,
    )

    if labeled_free is None:
        free = (map_info.map == FREE).astype(float)
        labeled_free = label(free, connectivity=2)

    label_number = labeled_free[location_cell[1], location_cell[0]]
    mask[rr, cc] = (labeled_free[rr, cc] == label_number)
    return mask


def warmstart_load_state_dict(model, ckpt_state_dict):
    """
    Load a state_dict into model, supporting zero-initialized expansion of
    initial_embedding.weight when checkpoint input dim < model input dim.
    Returns True if input expansion was performed, False if exact shape match.
    """
    model_state = model.state_dict()
    expanded = False
    new_state = {}
    for k, v in model_state.items():
        if k not in ckpt_state_dict:
            raise KeyError(f"Missing key {k} in checkpoint state_dict")
        src = ckpt_state_dict[k]
        if k == "initial_embedding.weight" and src.shape != v.shape:
            assert src.dim() == 2 and v.dim() == 2
            assert src.shape[0] == v.shape[0] and src.shape[1] < v.shape[1], (
                f"Incompatible initial_embedding.weight shapes: ckpt={src.shape}, model={v.shape}"
            )
            w = torch.zeros_like(v)
            w[:, :src.shape[1]] = src.to(dtype=v.dtype, device=v.device)
            new_state[k] = w
            expanded = True
        else:
            assert src.shape == v.shape, f"Shape mismatch for {k}: ckpt={src.shape}, model={v.shape}"
            new_state[k] = src.to(dtype=v.dtype, device=v.device)
    model.load_state_dict(new_state)
    return expanded


def make_gif(path, n, frame_files, rate):
    with imageio.get_writer("{}/{}_explored_rate_{:.4g}.gif".format(path, n, rate), mode="I", duration=1) as writer:
        for frame in frame_files:
            image = imageio.imread(frame)
            writer.append_data(image)
    print("gif complete\n")

    for filename in frame_files[:-1]:
        os.remove(filename)


def make_gif_test(path, n, frame_files, rate, n_agents, fov, sensor_range):
    with imageio.get_writer("{}/{}_{}_{}_{}_explored_rate_{:.4g}.gif".format(path, n, n_agents, fov, sensor_range, rate), mode="I", duration=1) as writer:
        for frame in frame_files:
            image = imageio.imread(frame)
            writer.append_data(image)
    print("gif complete\n")
    for filename in frame_files[:-1]:
        os.remove(filename)


class MapInfo:
    def __init__(self, map, map_origin_x, map_origin_y, cell_size):
        self.map = map
        self.map_origin_x = map_origin_x
        self.map_origin_y = map_origin_y
        self.cell_size = cell_size

    def update_map_info(self, map, map_origin_x, map_origin_y):
        self.map = map
        self.map_origin_x = map_origin_x
        self.map_origin_y = map_origin_y
