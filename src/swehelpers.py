### This file contains helper functions for the estimation of 2DSWE via StatFEM

import time
import sys
import os
from datetime import datetime
from pathlib import Path
import json
import argparse
import h5py
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.spatial import KDTree
from scipy.special import gamma as gamma_func
from scipy.sparse.linalg import spsolve
from scipy.sparse.linalg import factorized
try:
    from pypardiso import spsolve as fast_solve
except ImportError:
    print("pypardiso not found, falling back to scipy's spsolve. For large problems, consider installing pypardiso for better performance.")
    fast_solve = spsolve
import gmsh
import skfem as fem
from skfem.helpers import grad, dot
from skfem.utils import condense

from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import scienceplots
plt.style.use('science')

# -- filepath managing --
def get_project_root() -> Path:
    """
    Returns the root directory of the project.
    Logic: This file is at root/src/swe_helpers.py, 
    so we go up two levels.
    """
    return Path(__file__).resolve().parent.parent

def dict_to_sns(data):
    if isinstance(data, dict):
        return SimpleNamespace(**{k: dict_to_sns(v) for k, v in data.items()})
    return data

def sns_to_dict(obj):
    """Recursively converts SimpleNamespace back to dict."""
    if isinstance(obj, SimpleNamespace):
        return {k: sns_to_dict(v) for k, v in obj.__dict__.items()}
    elif isinstance(obj, dict):
        return {k: sns_to_dict(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sns_to_dict(v) for v in obj]
    return obj

ROOT_DIR = get_project_root()

FIGURES_DIR = ROOT_DIR / "figures"
FIGURES_VERIFICATION_DIR = FIGURES_DIR / "verification"
MESH_VERIFICATION_DIR = FIGURES_VERIFICATION_DIR / "mesh_generation"
FIGURES_VIDEOS_DIR = FIGURES_DIR / "videos"

DATA_DIR = ROOT_DIR / "data"
MESHES_DIR = DATA_DIR / "meshes"
RESULTS_DIR = DATA_DIR / "results"
LOGS_DIR = DATA_DIR / "logs"

# -- utilities -- 
def eval_math_expr(expr):
    """Evaluates strings like '32*pi' safely."""
    if isinstance(expr, str):
        return eval(expr, {"__builtins__": None}, {"pi": np.pi, "np": np})
    return expr

def save_to_h5(filepath, groupname, data_dict, metadata, overwrite=True):
    """Saves dictionaries of numpy arrays to HDF5."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # --- FIX: Convert the entire metadata tree to dicts first ---
    # This handles both dict and SimpleNamespace as the input
    if not isinstance(metadata, dict):
        metadata = sns_to_dict(metadata)
    else:
        # If it was already a dict, we still want to make sure 
        # any nested SimpleNamespaces are converted
        metadata = sns_to_dict(metadata)

    with h5py.File(filepath, 'a') as f:
        if groupname in f:
            if overwrite:
                del f[groupname]
            else:
                raise ValueError(f"Group '{groupname}' exists in {filepath}.")
        
        g = f.create_group(groupname)
        
        # Save Data
        for key, val in data_dict.items():
            g.create_dataset(key, data=val, compression="gzip")
            
        # Save Metadata
        # Now metadata is GUARANTEED to be a dict and have .items()
        for m_key, m_val in metadata.items():
            # If the value is a dict (like PARAMETERS), dump to JSON
            if isinstance(m_val, dict):
                g.attrs[m_key] = json.dumps(m_val)
            else:
                g.attrs[m_key] = m_val
                
    print(f"Successfully saved to: {filepath.name} >> [{groupname}]")

def load_h5_dataset(filepath, groupname):
    """
    Loads datasets and metadata attributes from an HDF5 group.
    
    Args:
        filepath: Path to the .h5 file (string or Path object).
        groupname: The specific group (e.g., 'test') to load from.
        
    Returns:
        data: Dictionary of numpy arrays.
        metadata: Dictionary of attributes (automatically decodes JSON strings).
    """
    # Ensure filepath is a Path object
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"The file {filepath} does not exist.")

    with h5py.File(filepath, 'r') as f:
        if groupname not in f:
            # List available groups to make debugging easier if it fails
            available_groups = list(f.keys())
            raise ValueError(f"Group '{groupname}' not found in {filepath.name}. "
                             f"Available groups: {available_groups}")
        
        g = f[groupname]
        
        # Load all datasets in the group
        data = {key: g[key][()] for key in g.keys()}
            
        # Load attributes (metadata)
        metadata = {}
        for key, val in g.attrs.items():
            # Try to decode JSON strings back to dictionaries/lists
            if isinstance(val, str):
                try:
                    metadata[key] = json.loads(val)
                except json.JSONDecodeError:
                    metadata[key] = val
            else:
                metadata[key] = val
                
    print(f"Successfully loaded group [{groupname}] from {filepath.name}")
    return data, metadata

# --- MESH GENERATION --
def create_2DSWE_cylinder_meshes(config):

    MESH_TYPE_DGP = config.MESH_OPTS_DGP.MESH_TYPE
    BOUNDARIES_DGP = config.MESH_OPTS_DGP.BOUNDARIES
    ISLAND_DGP = config.MESH_OPTS_DGP.ISLAND
    WAKE_DGP = config.MESH_OPTS_DGP.WAKE
    SAVE_OPTIONS_DGP = config.MESH_OPTS_DGP.SAVE_OPTIONS

    MESH_TYPE_PRED = config.MESH_OPTS_PRED.MESH_TYPE
    BOUNDARIES_PRED = config.MESH_OPTS_PRED.BOUNDARIES
    ISLAND_PRED = config.MESH_OPTS_PRED.ISLAND
    WAKE_PRED = config.MESH_OPTS_PRED.WAKE
    SAVE_OPTIONS_PRED = config.MESH_OPTS_PRED.SAVE_OPTIONS

    if MESH_VERIFICATION_DIR .exists():
        print(f"Saving validation figures to {MESH_VERIFICATION_DIR}")
        files_to_delete = list(MESH_VERIFICATION_DIR.glob("*.png"))
        print(f"Cleaning up {len(files_to_delete)} old figures...")
        for file in MESH_VERIFICATION_DIR.glob("*.png"):
            file.unlink()

    print("\n--- Generating DGP Mesh ---")
    create_2DSWE_cylinder_mesh(MESH_TYPE_DGP, 
                               BOUNDARIES_DGP, 
                               ISLAND_DGP, 
                               WAKE_DGP, 
                               SAVE_OPTIONS_DGP)
    print("\n--- Generating PRED Mesh ---")
    create_2DSWE_cylinder_mesh(MESH_TYPE_PRED, 
                               BOUNDARIES_PRED, 
                               ISLAND_PRED, 
                               WAKE_PRED, 
                               SAVE_OPTIONS_PRED)
    
def create_2DSWE_cylinder_mesh(MESH_TYPE, 
                               BOUNDARIES, 
                               ISLAND, 
                               WAKE, 
                               SAVE_OPTIONS):
    
    MESH_SAVE_STRING = str(MESHES_DIR / f"{SAVE_OPTIONS.OUTPUT_FILENAME}_{MESH_TYPE}_{SAVE_OPTIONS.GROUPNAME}.msh")
    VALIDATING = bool(SAVE_OPTIONS.VALIDATE)
    VALIDATION_FIGURE_STRING = str(MESH_VERIFICATION_DIR)
    # VALIDATION_FIGURE_STRING = str(MESHstr(f"{MESH_VERIFICATION_DIR}_{SAVE_OPTIONS.OUTPUT_FILENAME}_{MESH_TYPE}_{SAVE_OPTIONS.GROUPNAME}")

    gmsh.initialize()
    gmsh.model.add("Optimized_Wake")

    factory = gmsh.model.occ
    rectangle = factory.addRectangle(0, 0, 0, BOUNDARIES.X_LENGTH, BOUNDARIES.Y_LENGTH)
    circle = factory.addDisk(ISLAND.CENTER_X, ISLAND.CENTER_Y, 0, ISLAND.RADIUS, ISLAND.RADIUS)
    factory.cut([(2, rectangle)], [(2, circle)])
    factory.synchronize()

    field_dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(field_dist, "CurvesList", [5])
    field_thresh = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(field_thresh, "InField", field_dist)
    gmsh.model.mesh.field.setNumber(field_thresh, "SizeMin", ISLAND.MESH_WIDTH)
    gmsh.model.mesh.field.setNumber(field_thresh, "SizeMax", BOUNDARIES.MESH_WIDTH)
    gmsh.model.mesh.field.setNumber(field_thresh, "DistMin", ISLAND.REFINE_RADIUS_1)
    gmsh.model.mesh.field.setNumber(field_thresh, "DistMax", ISLAND.REFINE_RADIUS_2)

    field_wake = gmsh.model.mesh.field.add("Box")
    gmsh.model.mesh.field.setNumber(field_wake, "VIn", WAKE.MESH_WIDTH)
    gmsh.model.mesh.field.setNumber(field_wake, "VOut", BOUNDARIES.MESH_WIDTH)
    gmsh.model.mesh.field.setNumber(field_wake, "XMin", WAKE.BOX_X_START)
    gmsh.model.mesh.field.setNumber(field_wake, "XMax", WAKE.BOX_X_END)
    gmsh.model.mesh.field.setNumber(field_wake, "YMin", WAKE.BOX_Y_START)
    gmsh.model.mesh.field.setNumber(field_wake, "YMax", WAKE.BOX_Y_END)

    field_min = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(field_min, "FieldsList", [field_thresh, field_wake])
    gmsh.model.mesh.field.setAsBackgroundMesh(field_min)
    factory.synchronize()

    # Identify the surface and get its boundary
    surfaces = gmsh.model.getEntities(2)
    water_surface_tag = surfaces[0][1]
    gmsh.model.addPhysicalGroup(2, [water_surface_tag], name="Domain")

    # Containers for line tags
    inflow_tags = []
    outflow_tags = []
    wall_tags = []
    island_tags = []

    # Get boundary entities
    boundary_entities = gmsh.model.getBoundary([(2, water_surface_tag)], combined=False, oriented=False)

    eps = BOUNDARIES.BOUNDARY_ID_TOLERANCE # tolerance

    for _, line_id in boundary_entities:
        # Get the bounding box of the line segment
        min_x, min_y, _, max_x, max_y, _ = gmsh.model.getBoundingBox(1, line_id)
        
        # Logic: If the ENTIRE line is within 10m of a boundary, tag it
        if max_x <= eps:
            inflow_tags.append(line_id)
        elif min_x >= BOUNDARIES.X_LENGTH - eps:
            outflow_tags.append(line_id)
        elif max_y <= eps or min_y >= BOUNDARIES.Y_LENGTH - eps:
            wall_tags.append(line_id)
        else:
            island_tags.append(line_id)

    # Now add them once
    if inflow_tags: gmsh.model.addPhysicalGroup(1, inflow_tags, name="Inflow")
    if outflow_tags: gmsh.model.addPhysicalGroup(1, outflow_tags, name="Outflow")
    if wall_tags: gmsh.model.addPhysicalGroup(1, wall_tags, name="Walls")
    if island_tags: gmsh.model.addPhysicalGroup(1, island_tags, name="Island")

    if VALIDATING:
        print(f"Final Count - Walls: {len(wall_tags)}, Inflow: {len(inflow_tags)}, Outflow: {len(outflow_tags)}, Island: {len(island_tags)}")

    gmsh.model.mesh.generate(2)
    gmsh.write(MESH_SAVE_STRING)
    gmsh.finalize()

    if VALIDATING:
        print('Validating...')

        timestring = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
        mesh = fem.MeshTri.load(MESH_SAVE_STRING) # lower test quality
        # basis_v = fem.Basis(mesh, fem.ElementTriP2(), intorder=4)
        # basis_h = fem.Basis(mesh, fem.ElementTriP1(), intorder=4)
        
        fig, ax = plt.subplots(figsize=(6, 4))

        # 1. Draw the mesh background in a very faint grey
        ax.triplot(mesh.p[0], mesh.p[1], mesh.t.T, color='grey', lw=0.2, alpha=0.9)

        # 2. Plot boundaries properly
        # We map each name to a specific color so they stay consistent
        colors = {'Inflow': 'blue', 'Outflow': 'red', 'Walls': 'green', 'Island': 'magenta'}

        for name, facets in mesh.boundaries.items():
            # Get all start and end points for the line segments in this group
            points = mesh.p[:, mesh.facets[:, facets]].T 
            # points shape is (N, 2, 2) -> (Segments, Start/End, X/Y)
            
            # Create a LineCollection for efficiency and color consistency
            lc = LineCollection(points, colors=colors.get(name, 'black'), lw=2, label=name)
            ax.add_collection(lc)

        # 3. Formatting
        ax.set_aspect('equal')
        ax.set_xlim(-1000, BOUNDARIES.X_LENGTH + 1000)
        ax.set_ylim(-1000, BOUNDARIES.Y_LENGTH + 1000)

        legend_elements = [Line2D([0], [0], color=c, lw=2, label=n) for n, c in colors.items()]
        ax.legend(handles=legend_elements, loc='upper right')

        plt.title("Boundary Group Verification")
        plt.savefig(VALIDATION_FIGURE_STRING + f"/mesh_boundaries_{SAVE_OPTIONS.OUTPUT_FILENAME}_{MESH_TYPE}_{SAVE_OPTIONS.GROUPNAME}_{timestring}.png", dpi=300)
        plt.close()

        p = mesh.p
        t = mesh.t
        x1, y1 = p[0, t[0]], p[1, t[0]]
        x2, y2 = p[0, t[1]], p[1, t[1]]
        x3, y3 = p[0, t[2]], p[1, t[2]]
        areas = 0.5 * np.abs(x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2))

        fig, ax = plt.subplots(figsize=(6, 4))
        # tripcolor uses facecolors to color the triangles
        pc = ax.tripcolor(p[0], p[1], t.T, facecolors=np.log10(areas), cmap='viridis_r')
        plt.colorbar(pc, label='log10 Element Area (m²)')

        ax.set_aspect('equal')
        plt.title("Mesh Area Validation")
        plt.savefig(VALIDATION_FIGURE_STRING + f"/mesh_areas_{SAVE_OPTIONS.OUTPUT_FILENAME}_{MESH_TYPE}_{SAVE_OPTIONS.GROUPNAME}_{timestring}.png", dpi=300)
        plt.close()

def get_mesh_extent(mesh):
    """
    Returns the bounding box of the mesh vertices.
    """
    # axis=1 operates across the columns (the nodes)
    mins = np.min(mesh.p, axis=1)
    maxs = np.max(mesh.p, axis=1)
    
    return {
        "x_min": mins[0],
        "x_max": maxs[0],
        "y_min": mins[1],
        "y_max": maxs[1],
        "width": maxs[0] - mins[0],
        "height": maxs[1] - mins[1]
    }

# --- BATHYMETRY PROFILE FUNCTIONS ---

def zb_func_simple_bump(x : float, 
                        x_offset: float = 8000, 
                        y_offset: float = 7500, 
                        hump_height: float = 10, 
                        width: float = 2e3) -> float:
    """f(x) corresponding to a simple gaussian bump, useful for bathymetry.

    Args:
        x (float): point (x,y) to evaluate bathymetry
        x_offset (float, optional): x-coordinate of the hump center. Defaults to 8000.
        y_offset (float, optional): y-coordinate of the hump center. Defaults to 7500.
        hump_height (float, optional): height of the hump. Defaults to 10.
        width (float, optional): width of the hump. Defaults to 2e3.
    Returns:
        float: bathymetry value at point x
    """
    # Flat bottom with a submerged hump
    dist_sq = ((x[0]-x_offset)**2 + (x[1]-y_offset)**2) / width**2
    seamount = hump_height * np.exp(-(dist_sq**2))
    return seamount

def zb_func_flat_top_with_wake(x: float, 
                               x0: float = 8000, 
                               y0: float = 7500, 
                               height: float = 10.0, 
                               R: float = 1800, 
                               tail_length: float = 4000) -> float:
    """f(x) corresponding to a flat-topped seamount with a wake, useful for bathymetry

    Args:
        x (float): point (x,y) to evaluate bathymetry
        x0 (float, optional): x-coordinate of the seamount center. Defaults to 8000.
        y0 (float, optional): y-coordinate of the seamount center. Defaults to 7500.
        height (float, optional): height of the seamount. Defaults to 10.0.
        R (float, optional): radius of the seamount. Defaults to 1800.
        tail_length (float, optional): length of the wake behind the seamount. Defaults to 4000.

    Returns:
        float: bathymetry value at point x
    """
    dx = x[0] - x0
    dy = x[1] - y0
    
    # Smooth transition weight
    w = 1 / (1 + np.exp(-dx / 500.0))
    sigma_x = R * (1 - w) + tail_length * w
    
    # Calculate standard normalized distance squared
    dist_sq = (dx / sigma_x)**2 + (dy / R)**2
    
    # SUPER-GAUSSIAN: Squaring dist_sq makes it a flat-topped plateau!
    seamount = height * np.exp(-(dist_sq**2))
    
    return seamount

# -- Drifter simulation --
def generate_starts(n, 
                    center = np.array([8000.0, 7500.0]), 
                    radius = 800.0, 
                    buffer = 1000,
                    random_seed = 42):
    
    rng = np.random.default_rng(random_seed)

    L = radius + buffer
    angles = np.linspace(0, 2*np.pi, n, endpoint=False) + (rng.random() * 2*np.pi / n) # Add small random offset to avoid perfect alignment
    return center + np.column_stack([L * np.cos(angles), L * np.sin(angles)])

def get_spatial_interp(pos_array, tree, data_at_t, k=6):
    """
    Interpolates data for N drifters simultaneously.
    pos_array: (N, 2)
    data_at_t: (Mesh_Nodes,)
    """
    # Query all drifters at once
    dists, indices = tree.query(pos_array, k=k)
    
    # Handle out-of-bounds (KDTree returns N_nodes if query fails/is outside)
    mask_invalid = indices >= len(data_at_t)
    indices[mask_invalid] = 0 # Temporary fix to avoid crash, will zero out later
    
    # Get values from mesh nodes: (N, k)
    vals = data_at_t[indices]
    
    # Inverse Distance Weighting
    weights = 1.0 / np.maximum(dists, 1e-10)
    # Zero out weights for invalid indices
    weights[mask_invalid] = 0
    
    weighted_sum = np.sum(vals * weights, axis=1)
    sum_of_weights = np.sum(weights, axis=1)
    
    # Avoid division by zero
    result = np.divide(weighted_sum, sum_of_weights, 
                       out=np.zeros_like(weighted_sum), 
                       where=sum_of_weights!=0)
    return result

def get_fluid_velocity(pos, t_idx, u_storage, v_storage, tree_v):
    u = get_spatial_interp(pos, tree_v, u_storage[t_idx])
    v = get_spatial_interp(pos, tree_v, v_storage[t_idx])
    return np.array([u, v])

def simulate_all_drifters(start_positions, 
                          t_start, 
                          t_end, 
                          u_storage, 
                          v_storage, 
                          h_storage, 
                          v_coords, 
                          h_coords,
                          bounding_box_x0,
                          bounding_box_x1,
                          bounding_box_y0,
                          bounding_box_y1, 
                          native_dt=50, 
                          noise_scale=0.01, 
                          island_center=np.array([8000.0, 7500.0]), 
                          island_radius=800.0, 
                          v_scale=1.0):
    
    # 1. Setup indices and time
    start_idx = int(t_start // native_dt)
    end_idx = int(t_end // native_dt)
    num_steps = end_idx - start_idx + 1
    times = np.arange(start_idx, end_idx + 1) * native_dt
    
    x_min, x_max, y_min, y_max = bounding_box_x0, bounding_box_x1, bounding_box_y0, bounding_box_y1

    N = start_positions.shape[0]
    all_paths = np.full((num_steps, N, 2), np.nan)
    all_h_obs = np.full((num_steps, N), np.nan)

    t_v = KDTree(v_coords)
    t_h = KDTree(h_coords)
    
    curr_pos = np.array(start_positions, dtype=float)
    # Mask to keep track of drifters inside the box
    active = np.ones(N, dtype=bool)

    # Initial Observation
    all_paths[0] = curr_pos
    all_h_obs[0] = get_spatial_interp(curr_pos, t_h, h_storage[start_idx])

    for t_step in range(num_steps - 1):
        s_idx = start_idx + t_step 
        
        # --- Update Active Mask ---
        # A drifter is active ONLY if it was already active AND is inside the box
        in_box = (curr_pos[:, 0] >= x_min) & (curr_pos[:, 0] <= x_max) & \
                 (curr_pos[:, 1] >= y_min) & (curr_pos[:, 1] <= y_max)
        active = active & in_box
        
        if not np.any(active):
            break # All drifters have left the region

        # --- Physics for Active Drifters Only ---
        # We only pass valid (finite) coordinates to the interpolation
        active_pos = curr_pos[active]
        
        # 1. Get Velocity (k1)
        u_f = get_spatial_interp(active_pos, t_v, u_storage[s_idx])
        v_f = get_spatial_interp(active_pos, t_v, v_storage[s_idx])
        v_vec_now = np.column_stack((u_f, v_f))
        
        # Island collision for active drifters
        d_island_sq = np.sum((active_pos - island_center)**2, axis=1)
        v_vec_now[d_island_sq < island_radius**2] = 0.0

        # RK2 Midpoint Predictor
        mid_pos = active_pos + (v_vec_now * v_scale) * (native_dt / 2)
        
        # 2. Get Velocity (Midpoint)
        u_m = get_spatial_interp(mid_pos, t_v, u_storage[s_idx + 1])
        v_m = get_spatial_interp(mid_pos, t_v, v_storage[s_idx + 1])
        v_vec_mid = (v_vec_now + np.column_stack((u_m, v_m))) / 2.0
        
        # 3. Final Step Update
        # Update only the active positions
        curr_pos[active] += (v_vec_mid * v_scale) * native_dt

        # --- Store Results ---
        # Fill paths for active drifters (inactive ones remain NaN)
        all_paths[t_step + 1, active] = curr_pos[active]
        
        # Observe height for active drifters
        h_val = get_spatial_interp(curr_pos[active], t_h, h_storage[s_idx + 1])
        obs_noise = np.random.normal(0, noise_scale, size=len(h_val))
        all_h_obs[t_step + 1, active] = h_val + obs_noise
        
    return {
        'times': times,
        'paths': all_paths,
        'h_observations': all_h_obs
    }

# -- statistical functions -- 

def matern_spectral_density_2d(omega_sq, nu, ell, rho):
    """
    Spectral density of 2D Matérn kernel.
    S(w) = C * (2nu/l^2 + w^2)^-(nu + d/2)
    """
    dim = 2
    
    coeff = (rho**2) * (4 * np.pi)**(dim / 2) * gamma_func(nu + dim / 2) / gamma_func(nu)
    coeff *= (2 * nu / ell**2)**nu
    
    base = (2 * nu / ell**2) + omega_sq
    return coeff * (base ** -(nu + dim / 2))

def get_2d_dirichlet_eigeninfo(rank, Lx, Ly):
    """
    Generates indices (kx, ky) and eigenvalues for Dirichlet BCs.
    """
    # 1. Generate a grid of positive integer wavenumbers (k >= 1)
    # We need enough to find the 'rank' smallest eigenvalues.
    K_max = int(np.sqrt(rank) * 2) + 2 
    k_range = np.arange(1, K_max + 1)
    kx, ky = np.meshgrid(k_range, k_range)
    
    kx = kx.flatten()
    ky = ky.flatten()
    
    # 2. Compute Eigenvalues (Laplacian Spectrum for Dirichlet)
    # Frequency is (k * pi) / L
    freq_x = (np.pi * kx) / Lx
    freq_y = (np.pi * ky) / Ly
    
    eigenvalues = freq_x**2 + freq_y**2
    
    # 3. Sort by eigenvalue (low freq -> high freq)
    idx_sorted = np.argsort(eigenvalues)
    
    # 4. Keep top modes
    idx_keep = idx_sorted[:rank]
    
    return kx[idx_keep], ky[idx_keep], eigenvalues[idx_keep]

def eval_sine_basis_1d(x, k, L):
    """Evaluates 1D Sine Basis at points x for wavenumber k."""
    # Dirichlet Eigenfunctions: sqrt(2/L) * sin(k * pi * x / L)
    # Note: x should be in the range [0, L]
    cn = np.sqrt(2.0 / L)
    return cn * np.sin(np.pi * k * x / L)

def build_dirichlet_hilbert_factor(basis_coords, 
                                   params, 
                                   rank, 
                                   Lx, 
                                   Ly):
    """
    Constructs the Low-Rank Factor L using Dirichlet Zero BCs.
    """
    rho, ell = params[0], params[1]
    nu = 1.5 # Or whatever nu you are using
    
    # 1. Get Dirichlet Spectral Info
    kx_vec, ky_vec, lambda_vec = get_2d_dirichlet_eigeninfo(rank, Lx, Ly)
    
    # 2. Calculate Spectral Density
    # The Matern spectral density function remains the same
    spectral_densities = matern_spectral_density_2d(lambda_vec, nu, ell, rho)
    
    # 3. Evaluate Eigenfunctions
    x_coords = basis_coords[:, 0]
    y_coords = basis_coords[:, 1]
    
    n_nodes = len(x_coords)
    actual_rank = len(kx_vec)
    
    Phi = np.zeros((n_nodes, actual_rank))
    
    for i in range(actual_rank):
        # Evaluate X-sine-basis
        val_x = eval_sine_basis_1d(x_coords, kx_vec[i], Lx)
        
        # Evaluate Y-sine-basis
        val_y = eval_sine_basis_1d(y_coords, ky_vec[i], Ly)
        
        Phi[:, i] = val_x * val_y
        
    # 4. Construct L (The approximate factor of the covariance matrix)
    L_true = Phi * np.sqrt(spectral_densities)
    return L_true

def build_L_for_islandSWE(basis_coords,
                          params,
                          rank,
                          Lx,
                          Ly,
                          island_indices):
    """Builds the L_factor for the dirichlet-zero hilbert GP over a domain, conditioning zero on island boundary indices

    Args:
        basis_coords (_type_): _description_
        params (_type_): _description_
        rank (_type_): _description_
        Lx (_type_): _description_
        Ly (_type_): _description_
        island_indices (bool): _description_

    Returns:
        _type_: L_factor for the required domain
    """
    L_true = build_dirichlet_hilbert_factor(basis_coords, params, rank, Lx, Ly)
    basis_coords_island = basis_coords[island_indices]
    L_island = build_dirichlet_hilbert_factor(basis_coords_island, params, rank, Lx, Ly)
    K_obs = L_island @ L_island.T + 1e-6 * np.eye(len(L_island))
    sol = np.linalg.solve(K_obs, L_island) 
    Projection = L_island.T @ sol
    return L_true @ np.linalg.cholesky(np.eye(rank) - Projection)