import json
import argparse
import time
import h5py

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import KDTree
import scipy.linalg as scilinalg
from sklearn.utils.extmath import randomized_svd

try:
    from pypardiso import PyPardisoSolver
    pardiso_solver = PyPardisoSolver()
    HAS_PARDISO = True
except ImportError:
    HAS_PARDISO = False

from tqdm import tqdm
import matplotlib.pyplot as plt

import skfem as fem
from skfem.helpers import grad, dot
from skfem.utils import condense
import scienceplots

import src.swehelpers as swehelpers

plt.style.use('science')

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
parser = argparse.ArgumentParser(description="Run 2D SWE LR-ExKF and LR-ExRTSS")
parser.add_argument("--config", type=str, required=True, help="Path to the JSON config file")
args = parser.parse_args()

with open(args.config, "r") as f:
    config_pred = swehelpers.dict_to_sns(json.load(f))

PROJECT_ROOT = swehelpers.get_project_root()
H5_FILEPATH = PROJECT_ROOT / "data" / "results" / f"{config_pred.PARENT_DATASET_OPTIONS.FILEPATH}.h5"

# Load parent Spinup Metadata to inherit physics & mesh
spin_data, spin_meta = swehelpers.load_h5_dataset(H5_FILEPATH, config_pred.PARENT_DATASET_OPTIONS.SPINUP_GROUPNAME)
print(spin_meta.keys())
spin_meta = swehelpers.dict_to_sns(spin_meta)

# Load Observations
obs_data, obs_meta = swehelpers.load_h5_dataset(H5_FILEPATH, config_pred.PARENT_DATASET_OPTIONS.OBS_GROUPNAME)
obs_meta = swehelpers.dict_to_sns(obs_meta)

mesh_name = f"{config_pred.SAVING_OPTIONS.MESH_FILENAME}_{config_pred.SAVING_OPTIONS.METADATA.TYPE}"
mesh_name += f"_{config_pred.SAVING_OPTIONS.MESH_TAG}"

MESH_DIR= PROJECT_ROOT / "data" / "meshes"
MESH_PATH = MESH_DIR / f"{mesh_name}.msh"

sim_opts = spin_meta
dt = sim_opts.DT
g = sim_opts.G
H_ref = sim_opts.REFERENCE_FLUID_HEIGHT
n_manning = sim_opts.MANNING_FRICTION_COEFFICIENT
nu = sim_opts.NU
u_ref_speed = sim_opts.REFERENCE_HORIZONTAL_VELOCITY_AT_INLET
wave_amp = sim_opts.VELOCITY_MODULATOR
wave_period = sim_opts.VELOCITY_PERIOD
kick_period = sim_opts.KICK_PERIOD

# Setup Time Arrays (Match the observation window)
obs_times = obs_data['time_coords_observed']
T_start = obs_times[0]
T_end = obs_times[-1]
time_steps = np.arange(T_start, T_end + dt/2, dt)
num_frames = len(time_steps)

# Observation map
obs_time_map = {}
for obs_idx, t_obs in enumerate(obs_times):
    sim_idx = np.argmin(np.abs(time_steps - t_obs))
    if np.abs(time_steps[sim_idx] - t_obs) <= dt * 0.5 + 1e-9:
        obs_time_map[sim_idx] = obs_idx

# ==========================================
# 2. MESH & FEM ASSEMBLY (Exact copy from spinup)
# ==========================================
mesh = fem.MeshTri.load(MESH_PATH)
basis_v = fem.Basis(mesh, fem.ElementTriP2(), intorder=4)
basis_h = fem.Basis(mesh, fem.ElementTriP1(), intorder=4)
n_v, n_h = basis_v.N, basis_h.N
N_state = 2*n_v + n_h

L_x, L_y = swehelpers.get_mesh_extent(mesh)['x_max'], swehelpers.get_mesh_extent(mesh)['y_max']

facet_basis_h = fem.FacetBasis(mesh, basis_h.elem, facets=mesh.boundaries['Inflow'], intorder=4)
facet_basis_out = fem.FacetBasis(mesh, basis_h.elem, facets=mesh.boundaries['Outflow'], intorder=4)
facet_basis_v_out = fem.FacetBasis(mesh, basis_v.elem, facets=mesh.boundaries['Outflow'], intorder=4)

inflow_v_idx = basis_v.get_dofs(mesh.boundaries['Inflow']).all()
island_v_idx = basis_v.get_dofs(mesh.boundaries['Island']).all()
wall_v_idx   = basis_v.get_dofs(mesh.boundaries['Walls']).all() 

total_dirichlet_indices = np.unique(np.concatenate([
    inflow_v_idx, inflow_v_idx + n_v,     
    island_v_idx, island_v_idx + n_v,     
    wall_v_idx + n_v                      
]))

zb_func = swehelpers.zb_func_flat_top_with_wake
zb_h_dofs = basis_h.project(zb_func)
izb_v = basis_v.interpolate(basis_v.project(zb_func))
izb_h = basis_h.interpolate(basis_h.project(zb_func))

h_e_func = lambda x: mesh.param()
ihe_v = basis_v.interpolate(basis_v.project(h_e_func))
ihe_h = basis_h.interpolate(basis_h.project(h_e_func))

u_prof_h_dofs = basis_h.project(lambda x: 4 * (x[1]/L_y) * (1 - x[1]/L_y))
u_prof_v_dofs = basis_v.project(lambda x: 4 * (x[1]/L_y) * (1 - x[1]/L_y))
iu_prof_facet = facet_basis_h.interpolate(u_prof_h_dofs)
izb_facet     = facet_basis_h.interpolate(zb_h_dofs)
iu_prof_v     = basis_v.interpolate(u_prof_v_dofs)
iu_prof_h     = basis_h.interpolate(u_prof_h_dofs)
izb_out       = facet_basis_out.interpolate(zb_h_dofs)

def get_phi_s(phi, w):
    vel_mag = np.sqrt(w['u'].value**2 + w['v'].value**2) + 1e-6
    tau = 1.0 / np.sqrt((2/dt)**2 + (2*vel_mag/w['h_e'].value)**2)
    return tau * (w['u'].value * grad(phi)[0] + w['v'].value * grad(phi)[1])

@fem.LinearForm
def inflow_flux(phi, w): 
    return - (np.maximum(H_ref + w['h'].value - w['zb'].value, 0.1) * w['u_target'].value) * phi

@fem.BilinearForm
def j_inflow_flux(psi, phi, w): 
    return - (w['u_target'].value) * phi * psi

@fem.LinearForm
def outflow_flather(phi, w): 
    return (np.maximum(H_ref + w['h'].value - w['zb'].value, 0.1) * w['u'].value + np.sqrt(g * H_ref) * w['h'].value) * phi

@fem.BilinearForm
def j_outflow_flather(psi, phi, w): 
    return (w['u'].value + np.sqrt(g * H_ref)) * psi * phi

@fem.BilinearForm
def j_outflow_flather_u(psi, phi, w): 
    return np.maximum(H_ref + w['h'].value - w['zb'].value, 0.1) * psi * phi

@fem.LinearForm
def res_u(phi, w):
    u, v, h, zb, un = w['u'], w['v'], w['h'], w['zb'], w['un']
    strong_res = ((u.value - un.value)/dt + u.value*u.grad[0] + v.value*u.grad[1] + g*h.grad[0] + (g * n_manning**2 * np.sqrt(u.value**2 + v.value**2 + 1e-6) / np.maximum(H_ref + h.value - zb.value, 0.1)**1.33) * u.value)
    return phi * strong_res + nu * dot(u.grad, grad(phi)) + strong_res * get_phi_s(phi, w)

@fem.LinearForm
def res_v(phi, w):
    u, v, h, zb, vn = w['u'], w['v'], w['h'], w['zb'], w['vn']
    strong_res = ((v.value - vn.value)/dt + u.value*v.grad[0] + v.value*v.grad[1] + g*h.grad[1] + (g * n_manning**2 * np.sqrt(u.value**2 + v.value**2 + 1e-6) / np.maximum(H_ref + h.value - zb.value, 0.1)**1.33) * v.value)
    return phi * strong_res + nu * dot(v.grad, grad(phi)) + strong_res * get_phi_s(phi, w)

@fem.LinearForm
def res_h(phi, w):
    return (w['h'].value - w['hn'].value)/dt * phi - dot(np.maximum(H_ref + w['h'].value - w['zb'].value, 0.1) * np.array([w['u'].value, w['v'].value]), grad(phi))

@fem.BilinearForm
def j_uu(psi, phi, w):
    phi_s = get_phi_s(phi, w)
    u_val, v_val = w['u'].value, w['v'].value
    depth = H_ref + w['h'].value - w['zb'].value
    depth_reg = np.maximum(depth, 0.1)
    speed = np.sqrt(u_val**2 + v_val**2 + 1e-6)
    C_fric = g * n_manning**2 / depth_reg**(1.33)
    fric_uu = C_fric * (speed + (u_val**2)/speed)
    d_res_du = (psi/dt + u_val*grad(psi)[0] + psi*w['u'].grad[0] + v_val*grad(psi)[1] + fric_uu * psi)
    return (phi + phi_s) * d_res_du + nu * dot(grad(psi), grad(phi))

@fem.BilinearForm
def j_uv(psi, phi, w):
    u_val, v_val = w['u'].value, w['v'].value
    u_val, v_val = w['u'].value, w['v'].value
    speed = np.sqrt(u_val**2 + v_val**2 + 1e-6)
    
    depth = H_ref + w['h'].value - w['zb'].value
    depth_reg = np.maximum(depth, 0.1)
    C_fric = g * n_manning**2 / depth_reg**(1.33)
    
    fric_uv = C_fric * (u_val * v_val)/speed

    return (phi + get_phi_s(phi, w)) * (psi * w['u'].grad[1] + fric_uv * psi)

@fem.BilinearForm
def j_uh(psi, phi, w):
    return (phi + get_phi_s(phi, w)) * (g * grad(psi)[0])

@fem.BilinearForm
def j_vu(psi, phi, w):
    u_val, v_val = w['u'].value, w['v'].value
    speed = np.sqrt(u_val**2 + v_val**2 + 1e-6)
    
    depth = H_ref + w['h'].value - w['zb'].value
    depth_reg = np.maximum(depth, 0.1)
    C_fric = g * n_manning**2 / depth_reg**(1.33)
    
    fric_uv = C_fric * (u_val * v_val)/speed
    return (phi + get_phi_s(phi, w)) * (psi * w['v'].grad[0] + fric_uv * psi)

@fem.BilinearForm
def j_vv(psi, phi, w):
    phi_s = get_phi_s(phi, w)
    u_val, v_val = w['u'].value, w['v'].value
    speed = np.sqrt(u_val**2 + v_val**2 + 1e-6)
    depth = H_ref + w['h'].value - w['zb'].value
    depth_reg = np.maximum(depth, 0.1)
    C_fric = g * n_manning**2 / depth_reg**(1.33)
    fric_uu = C_fric * (speed + (u_val**2)/speed)
    d_res_dv = (psi/dt + u_val*grad(psi)[0] + psi*w['v'].grad[1] + v_val*grad(psi)[1] + fric_uu * psi)
    return (phi + phi_s) * d_res_dv + nu * dot(grad(psi), grad(phi))

@fem.BilinearForm
def j_vh(psi, phi, w):
    return (phi + get_phi_s(phi, w)) * (g * grad(psi)[1])

@fem.BilinearForm
def j_hu(psi, phi, w):
    depth = H_ref + w['h'].value - w['zb'].value
    depth_reg = np.maximum(depth, 0.1)
    galerkin = - depth_reg * psi * grad(phi)[0]
    return galerkin

@fem.BilinearForm
def j_hv(psi, phi, w):
    depth = H_ref + w['h'].value - w['zb'].value
    depth_reg = np.maximum(depth, 0.1)
    galerkin = - depth_reg * psi * grad(phi)[1]
    return galerkin

@fem.BilinearForm
def j_hh(psi, phi, w):
    galerkin = (psi/dt)*phi - (psi) * (w['u'].value*grad(phi)[0] + w['v'].value*grad(phi)[1])
    return galerkin

@fem.BilinearForm
def mass_form(psi, phi, w): return psi * phi

M_v = mass_form.assemble(basis_v)
M_h = mass_form.assemble(basis_h)
J_prev = sp.block_array([[-1.0/dt * M_v, None, None], [None, -1.0/dt * M_v, None], [None, None, -1.0/dt * M_h]]).tocsr()

# --- PROCESS NOISE (L_Q) ---
gp_v_params = np.asarray(sim_opts.V_GP_PARAMS)
gp_h_params = np.asarray(sim_opts.H_GP_PARAMS)
L_v_q = swehelpers.build_L_for_islandSWE(basis_v.doflocs.T, [gp_v_params[0],gp_v_params[1]], int(gp_v_params[2]), L_x, L_y, island_v_idx)
L_h_q = swehelpers.build_L_for_islandSWE(basis_h.doflocs.T, [gp_h_params[0],gp_h_params[1]], int(gp_h_params[2]), L_x, L_y, basis_h.get_dofs(mesh.boundaries['Island']).all())

L_Q = np.block([
    [np.sqrt(dt) * M_v @ L_v_q, np.zeros((n_v, L_v_q.shape[1])), np.zeros((n_v, L_h_q.shape[1]))],
    [np.zeros((n_v, L_v_q.shape[1])), np.sqrt(dt) * M_v @ L_v_q, np.zeros((n_v, L_h_q.shape[1]))],
    [np.zeros((n_h, L_v_q.shape[1])), np.zeros((n_h, L_v_q.shape[1])), np.sqrt(dt) * M_h @ L_h_q]
]).astype(np.float32)

LOW_RANK_K = L_Q.shape[1]

# ==========================================
# 3. INITIALIZATION & STORAGE
# ==========================================
f_h5 = h5py.File(H5_FILEPATH, 'a')
group_name = str(f"{config_pred.PARENT_DATASET_OPTIONS.SPINUP_GROUPNAME}_{config_pred.SAVING_OPTIONS.GROUPNAME}")
if group_name in f_h5: del f_h5[group_name]
g_out = f_h5.create_group(group_name)
labels = config_pred.SAVING_OPTIONS.DATASET_LABELS

with open(args.config, "r") as config_file:
    raw_config_pred = json.load(config_file)

# 1. Inherit Physics parameters from the Spinup script
# for key, val in spin_meta.__dict__.items():
#     if isinstance(val, (list, dict)):
#         g_out.attrs[f"PHYSICS_{key}"] = json.dumps(val)
#     else:
#         g_out.attrs[f"PHYSICS_{key}"] = val

# for key, val in raw_config_pred.get("FILTER_OPTIONS", {}).items():
#     if isinstance(val, (list, dict)):
#         g_out.attrs[f"FILTER_{key}"] = json.dumps(val)
#     else:
#         g_out.attrs[f"FILTER_{key}"] = val

g_out.attrs["CREATION_DATE"] = time.strftime("%Y-%m-%d %H:%M:%S")

ds_m_pred = g_out.create_dataset(labels.PRIOR.UVH_FIELD_MEAN, shape=(num_frames, N_state), dtype='f4')
ds_L_pred = g_out.create_dataset(labels.PRIOR.UVH_FIELD_L, shape=(num_frames, N_state, LOW_RANK_K), dtype='f4')
ds_m_post = g_out.create_dataset(labels.POSTERIOR.UVH_FIELD_MEAN, shape=(num_frames, N_state), dtype='f4')
ds_L_post = g_out.create_dataset(labels.POSTERIOR.UVH_FIELD_L, shape=(num_frames, N_state, LOW_RANK_K), dtype='f4')
ds_m_smooth = g_out.create_dataset(labels.SMOOTHED.UVH_FIELD_MEAN, shape=(num_frames, N_state), dtype='f4')
ds_L_smooth = g_out.create_dataset(labels.SMOOTHED.UVH_FIELD_L, shape=(num_frames, N_state, LOW_RANK_K), dtype='f4')

g_out.create_dataset(labels.SPATIAL_COORDINATES_V, data=basis_v.doflocs.T)
g_out.create_dataset(labels.SPATIAL_COORDINATES_H, data=basis_h.doflocs.T)
g_out.create_dataset(labels.TEMPORAL_COORDINATES, data=time_steps)

# Observation tools
tree_h = KDTree(basis_h.doflocs.T)
drifter_paths = obs_data['obs_coords_observed'] # (T, N_drifters, 2)
h_obs = obs_data['h_field_observed']            # (T, N_drifters)
R_NOISE = config_pred.FILTER_OPTIONS.OBS_NOISE_STD**2

def get_H_matrix(obs_coords_t):
    # Maps (2*n_v + n_h) state to N_obs drifters
    _, indices = tree_h.query(obs_coords_t)
    n_obs = len(indices)
    row = np.arange(n_obs); col = indices + 2*n_v; data = np.ones(n_obs)
    return sp.coo_matrix((data, (row, col)), shape=(n_obs, N_state)).tocsr()

# Load IC from Spinup
curr_m = spin_data['uvh_spin_field'][-1]
curr_L = spin_data['uvh_spin_l'][-1]

# ==========================================
# 4. FILTER FORWARD LOOP (LR-ExKF)
# ==========================================
print("\n--- Starting Forward Filter Pass (LR-ExKF) ---")
pbar = tqdm(enumerate(time_steps), total=len(time_steps))

J_cond_is_new = True
L_Q_projected_cache = None

for i, t in pbar:
    u_n, v_n, h_n = curr_m[:n_v], curr_m[n_v:2*n_v], curr_m[2*n_v:]
    
    # 1. Prediction (Newton Solver)
    ramp = min(1.0, t / 2000.0) 
    u_target_val = np.max([0.1, u_ref_speed * ramp + wave_amp * ramp * (-np.cos(2 * np.pi * t / wave_period))])
    
    u_curr, v_curr, h_curr = u_n.copy(), v_n.copy(), h_n.copy()
    iun, ivn, ihn = basis_v.interpolate(u_n), basis_v.interpolate(v_n), basis_h.interpolate(h_n)

    J = None
    for iter in range(8):
        iu, iv, ih = basis_v.interpolate(u_curr), basis_v.interpolate(v_curr), basis_h.interpolate(h_curr)
        w_v = {'u': iu, 'v': iv, 'h': ih, 'zb': izb_v, 'un': iun, 'vn': ivn, 'hn': ihn, 'h_e': ihe_v, 'u_target': iu_prof_v * u_target_val}
        w_h = {'u': iu, 'v': iv, 'h': ih, 'zb': izb_h, 'un': iun, 'vn': ivn, 'hn': ihn, 'h_e': ihe_h, 'u_target': iu_prof_h * u_target_val}
        w_facet = {'h': facet_basis_h.interpolate(h_curr), 'zb': izb_facet, 'u_target': iu_prof_facet * u_target_val}
        w_facet_out = {'h': facet_basis_out.interpolate(h_curr), 'u': facet_basis_v_out.interpolate(u_curr), 'zb': izb_out}

        Ru = res_u.assemble(basis_v, **w_v); Rv = res_v.assemble(basis_v, **w_v); Rh = res_h.assemble(basis_h, **w_h)
        Rh += inflow_flux.assemble(facet_basis_h, **w_facet) + outflow_flather.assemble(facet_basis_out, **w_facet_out)
        res = np.concatenate([Ru, Rv, Rh])

        rebuild_J = (iter < 2) or (J is None)
        if rebuild_J:
            Juu = j_uu.assemble(basis_v, basis_v, **w_v); Juv = j_uv.assemble(basis_v, basis_v, **w_v); Juh = j_uh.assemble(basis_h, basis_v, **w_v)
            Jvu = j_vu.assemble(basis_v, basis_v, **w_v); Jvv = j_vv.assemble(basis_v, basis_v, **w_v); Jvh = j_vh.assemble(basis_h, basis_v, **w_v)
            Jhu = j_hu.assemble(basis_v, basis_h, **w_h); Jhv = j_hv.assemble(basis_v, basis_h, **w_h); Jhh = j_hh.assemble(basis_h, basis_h, **w_h)
            Jhh += j_inflow_flux.assemble(facet_basis_h, **w_facet) + j_outflow_flather.assemble(facet_basis_out, **w_facet_out)
            Jhu += j_outflow_flather_u.assemble(facet_basis_v_out, facet_basis_out, **w_facet_out)
            J = sp.bmat([[Juu, Juv, Juh], [Jvu, Jvv, Jvh], [Jhu, Jhv, Jhh]], format='csr')

        y_coords = basis_v.doflocs[1, inflow_v_idx]
        x_target = np.zeros(N_state)
        x_target[inflow_v_idx] = np.maximum(u_target_val * (4 * (y_coords / L_y) * (1 - y_coords / L_y)), 0)
        
        J_cond, res_cond, delta_cond, I = condense(J, -res, x=x_target - np.concatenate([u_curr, v_curr, h_curr]), D=total_dirichlet_indices)

        if rebuild_J:
            if HAS_PARDISO: pardiso_solver.factorize(J_cond)
            else: lu_solver = splu(J_cond)
            J_cond_is_new = True

        delta_interior = pardiso_solver.solve(J_cond, res_cond) if HAS_PARDISO else lu_solver.solve(res_cond)
        delta = delta_cond.copy(); delta[I] = delta_interior
        u_curr += delta[:n_v]; v_curr += delta[n_v:2*n_v]; h_curr += delta[2*n_v:]

        if np.linalg.norm(delta) < 1e-4: break
        
    pred_m = np.concatenate([u_curr, v_curr, h_curr])

    # 2. Covariance Prediction (Float32 Optimized)
    rhs_prior = (J_prev @ curr_L.astype(np.float64))[I, :]
    L_pred_1_interior = np.empty(rhs_prior.shape, dtype=np.float32)
    for c in range(0, rhs_prior.shape[1], 256):
        sol = pardiso_solver.solve(J_cond, rhs_prior[:, c:c+256]) if HAS_PARDISO else lu_solver.solve(rhs_prior[:, c:c+256])
        L_pred_1_interior[:, c:c+256] = sol.astype(np.float32)

    if J_cond_is_new or L_Q_projected_cache is None:
        rhs_noise = L_Q[I, :].astype(np.float64)
        L_Q_projected_cache = np.empty(rhs_noise.shape, dtype=np.float32)
        for c in range(0, rhs_noise.shape[1], 256):
            sol = pardiso_solver.solve(J_cond, rhs_noise[:, c:c+256]) if HAS_PARDISO else lu_solver.solve(rhs_noise[:, c:c+256])
            L_Q_projected_cache[:, c:c+256] = sol.astype(np.float32)
        J_cond_is_new = False 

    L_combined = np.zeros((N_state, LOW_RANK_K + L_Q.shape[1]), dtype=np.float32)
    L_combined[I, :LOW_RANK_K] = L_pred_1_interior
    L_combined[I, LOW_RANK_K:] = L_Q_projected_cache

    C = np.dot(L_combined.T, L_combined) 
    eigvals, eigvecs = np.linalg.eigh(C) 
    V_k = eigvecs[:, np.argsort(eigvals)[::-1]][:, :LOW_RANK_K].astype(np.float32)
    pred_L = np.dot(L_combined, V_k)

    ds_m_pred[i] = pred_m
    ds_L_pred[i] = pred_L

    # 3. Update Step
    if i in obs_time_map:
        idx = obs_time_map[i]
        coords_t = drifter_paths[idx]
        y_obs = h_obs[idx]
        
        H = get_H_matrix(coords_t)
        v_innov = y_obs - H @ pred_m
        
        HL = H @ pred_L
        S = HL @ HL.T + R_NOISE * np.eye(len(y_obs))
        S_inv_v = scilinalg.solve(S, v_innov, assume_a='pos')
        
        curr_m = pred_m + pred_L @ (HL.T @ S_inv_v)
        
        # Cholesky update for L
        M_inner = np.eye(LOW_RANK_K) - HL.T @ scilinalg.solve(S, HL, assume_a='pos')
        M_inner = (M_inner + M_inner.T) / 2
        Z = scilinalg.cholesky(M_inner, lower=False) # Z^T Z = M_inner
        curr_L = pred_L @ Z.T
    else:
        curr_m, curr_L = pred_m, pred_L

    ds_m_post[i] = curr_m
    ds_L_post[i] = curr_L

# ==========================================
# 5. SMOOTHER BACKWARD LOOP (LR-ExRTSS)
# ==========================================
if config_pred.FILTER_OPTIONS.RUN_SMOOTHER:
    print("\n--- Starting Backward Smoother Pass (LR-ExRTSS) ---")
    
    ds_m_smooth[-1] = ds_m_post[-1]
    ds_L_smooth[-1] = ds_L_post[-1]
    
    for i in tqdm(range(num_frames-2, -1, -1)):
        m_n = ds_m_post[i]
        L_n = ds_L_post[i]
        
        m_np1_pred = ds_m_pred[i+1]
        L_np1_pred = ds_L_pred[i+1]
        m_np1_smooth = ds_m_smooth[i+1]
        L_np1_smooth = ds_L_smooth[i+1]
        
        # 1. Rebuild J_{n+1} at m^-_{n+1}
        u_p, v_p, h_p = m_np1_pred[:n_v], m_np1_pred[n_v:2*n_v], m_np1_pred[2*n_v:]
        iu, iv, ih = basis_v.interpolate(u_p), basis_v.interpolate(v_p), basis_h.interpolate(h_p)
        iun, ivn, ihn = basis_v.interpolate(m_n[:n_v]), basis_v.interpolate(m_n[n_v:2*n_v]), basis_h.interpolate(m_n[2*n_v:])
        
        ramp = min(1.0, time_steps[i+1] / 2000.0) 
        u_target_val = np.max([0.1, u_ref_speed * ramp + wave_amp * ramp * (-np.cos(2 * np.pi * time_steps[i+1] / wave_period))])
        
        w_v = {'u': iu, 'v': iv, 'h': ih, 'zb': izb_v, 'un': iun, 'vn': ivn, 'hn': ihn, 'h_e': ihe_v, 'u_target': iu_prof_v * u_target_val}
        w_h = {'u': iu, 'v': iv, 'h': ih, 'zb': izb_h, 'un': iun, 'vn': ivn, 'hn': ihn, 'h_e': ihe_h, 'u_target': iu_prof_h * u_target_val}
        w_facet = {'h': facet_basis_h.interpolate(h_p), 'zb': izb_facet, 'u_target': iu_prof_facet * u_target_val}
        w_facet_out = {'h': facet_basis_out.interpolate(h_p), 'u': facet_basis_v_out.interpolate(u_p), 'zb': izb_out}
        
        Juu = j_uu.assemble(basis_v, basis_v, **w_v); Juv = j_uv.assemble(basis_v, basis_v, **w_v); Juh = j_uh.assemble(basis_h, basis_v, **w_v)
        Jvu = j_vu.assemble(basis_v, basis_v, **w_v); Jvv = j_vv.assemble(basis_v, basis_v, **w_v); Jvh = j_vh.assemble(basis_h, basis_v, **w_v)
        Jhu = j_hu.assemble(basis_v, basis_h, **w_h); Jhv = j_hv.assemble(basis_v, basis_h, **w_h); Jhh = j_hh.assemble(basis_h, basis_h, **w_h)
        Jhh += j_inflow_flux.assemble(facet_basis_h, **w_facet) + j_outflow_flather.assemble(facet_basis_out, **w_facet_out)
        Jhu += j_outflow_flather_u.assemble(facet_basis_v_out, facet_basis_out, **w_facet_out)
        
        J_np1 = sp.bmat([[Juu, Juv, Juh], [Jvu, Jvv, Jvh], [Jhu, Jhv, Jhh]], format='csr')
        
        # Condense J_{n+1} (we only need the matrix to factorize its transpose)
        condense_out = condense(J_np1, D=total_dirichlet_indices)
        J_np1_cond = condense_out[0]
        I = condense_out[-1]
        
        # 2. Adjoint Solve: Y = J_{n+1}^{-T} U \Sigma^{-2}
        # U, s, _ = scilinalg.svd(L_np1_pred, full_matrices=False)
        # rhs_adj = (U @ np.diag(1.0 / (s**2 + 1e-12))).astype(np.float64)
        
        # # We use SciPy's splu for the transpose factorization (Pardiso wrapper lacks transpose solve)
        # adjoint_solver = splu(J_np1_cond.T)
        # Y_interior = np.empty((len(I), LOW_RANK_K), dtype=np.float32)
        # for c in range(0, LOW_RANK_K, 256):
        #     Y_interior[:, c:c+256] = adjoint_solver.solve(rhs_adj[I, c:c+256]).astype(np.float32)

        U, s, _ = scilinalg.svd(L_np1_pred, full_matrices=False)
        rhs_adj = (U @ np.diag(1.0 / (s**2 + 1e-12))).astype(np.float64)
        
        Y_interior = np.empty((len(I), LOW_RANK_K), dtype=np.float32)
        
        if HAS_PARDISO:
            # Explicitly transpose and format for PyPardiso
            J_adj_csr = J_np1_cond.T.tocsr()
            pardiso_solver.factorize(J_adj_csr)
            for c in range(0, LOW_RANK_K, 256):
                Y_interior[:, c:c+256] = pardiso_solver.solve(J_adj_csr, rhs_adj[I, c:c+256]).astype(np.float32)
        else:
            # Fallback to SuperLU (which prefers CSC format)
            adjoint_solver = splu(J_np1_cond.T.tocsc()) 
            for c in range(0, LOW_RANK_K, 256):
                Y_interior[:, c:c+256] = adjoint_solver.solve(rhs_adj[I, c:c+256]).astype(np.float32)
            
        Y_full = np.zeros_like(rhs_adj, dtype=np.float32)
        Y_full[I, :] = Y_interior
        
        # 3. Apply J_n^T = -J_prev.T  (Note: J_prev is -1/dt * M. So -J_prev.T = 1/dt * M)
        Z_full = - (J_prev.T @ Y_full.astype(np.float64)).astype(np.float32)
        
        # 4. Form Gain B_n
        B_n = (L_n.T @ Z_full) @ U.T  # Shape: (K, K) @ (K, K) = (K, K)
        
        # 5. Update Smoothed Mean
        diff_mean = m_np1_smooth - m_np1_pred
        ds_m_smooth[i] = m_n + L_n @ (B_n @ diff_mean)
        
        # 6. Update Smoothed Covariance
        Q_s = B_n @ L_np1_smooth
        Q_p = B_n @ L_np1_pred
        
        M_inner = np.eye(LOW_RANK_K) + Q_s @ Q_s.T - Q_p @ Q_p.T
        Uz, Sz, _ = scilinalg.svd(M_inner)
        Z_n = Uz @ np.diag(np.sqrt(np.maximum(Sz, 0.0)))
        
        ds_L_smooth[i] = L_n @ Z_n

if config_pred.FILTER_OPTIONS.RUN_SMOOTHER:
    print("Cleaning up Prior datasets to save space...")
    del g_out[labels.PRIOR.UVH_FIELD_MEAN]
    del g_out[labels.PRIOR.UVH_FIELD_L]
    
f_h5.close()
print("Process Complete.")