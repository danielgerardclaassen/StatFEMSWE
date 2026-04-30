import json
import argparse
from datetime import datetime
import time
import h5py

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import griddata
from scipy.sparse.linalg import spsolve
from scipy.sparse.linalg import factorized
from scipy.linalg import eigh as scipy_eigh
from sklearn.utils.extmath import randomized_svd
# try:
#     from pypardiso import spsolve as fast_solve
#     HAS_PARDISO = True
# except ImportError:
#     print("pypardiso not found, falling back to scipy's spsolve. For large problems, consider installing pypardiso for better performance.")
#     fast_solve = spsolve
#     HAS_PARDISO = False
try:
    from pypardiso import PyPardisoSolver
    pardiso_solver = PyPardisoSolver()
    HAS_PARDISO = True
except ImportError:
    from scipy.sparse.linalg import splu
    HAS_PARDISO = False
from tqdm import tqdm
import matplotlib.pyplot as plt

import skfem as fem
from skfem.helpers import grad, dot
from skfem.utils import condense
import scienceplots

import src.swehelpers as swehelpers

plt.style.use('science')

# load config

parser = argparse.ArgumentParser(description="Run 2D KS equation PRED spinup")
parser.add_argument("--config", type=str, required=True, help="Path to the JSON config file")
args = parser.parse_args()

with open(args.config, "r") as f:
    config_spinup = json.load(f)

config_spinup = swehelpers.dict_to_sns(config_spinup)

# build directory

PROJECT_ROOT = swehelpers.get_project_root()

MESH_DIR = PROJECT_ROOT / "data" / "meshes"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
VALIDATION_DIR = PROJECT_ROOT / "figures" / "verification" / "spinup"
CONFIG_DIR = PROJECT_ROOT / "src" / "config"
H5_FILEPATH = PROJECT_ROOT / "data" / "results" / str(f"{config_spinup.PARENT_DATASET_OPTIONS.FILEPATH}.h5")

# load used mesh

mesh_name = f"{config_spinup.SAVING_OPTIONS.MESH_FILENAME}_{config_spinup.SAVING_OPTIONS.METADATA.TYPE}"
mesh_name += f"_{config_spinup.SAVING_OPTIONS.MESH_TAG}"

MESH_PATH = MESH_DIR / f"{mesh_name}.msh"
H5_PATH = RESULTS_DIR / f"{config_spinup.SAVING_OPTIONS.FILEPATH}.h5"
MESH_CONFIG_PATH = CONFIG_DIR / f"1mesh_config.json"
mesh_config = json.load(MESH_CONFIG_PATH.open())
mesh_config = swehelpers.dict_to_sns(mesh_config)

VALIDATING = bool(config_spinup.SAVING_OPTIONS.VALIDATE)
if VALIDATING:
    print(f"Cleaning validation directory: {VALIDATION_DIR}")
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    for file in VALIDATION_DIR.glob("*.png"):
        file.unlink()

# load observations data (we just need the first observation timestep)

obs_data, obs_metadata = swehelpers.load_h5_dataset(H5_FILEPATH, config_spinup.PARENT_DATASET_OPTIONS.GROUPNAME)

obs_metadata = swehelpers.dict_to_sns(obs_metadata)

sim_opts = config_spinup.SIMULATION_OPTIONS
t_start = sim_opts.T_START
dt = sim_opts.DT
t_end = obs_data['time_coords_observed'][0] - dt
time_steps = np.arange(t_start, t_end, dt)
num_frames = len(time_steps)
full_time_steps = np.arange(t_start, obs_data['time_coords_observed'][-1], dt)
num_time_points_full = len(full_time_steps)

mesh = fem.MeshTri.load(MESH_PATH)
basis_v = fem.Basis(mesh, fem.ElementTriP2(), intorder=4)
basis_h = fem.Basis(mesh, fem.ElementTriP1(), intorder=4)

n_v, n_h = basis_v.N, basis_h.N
print(f"basis_v.N:{n_v}, basis_h.N:{n_h} ")
print(f"len(basis_v.doflocs.T):{len(basis_v.doflocs.T)}, len(basis_h.doflocs.T):{len(basis_h.doflocs.T)} ")

g = sim_opts.G
H_ref = sim_opts.REFERENCE_FLUID_HEIGHT
n_manning = sim_opts.MANNING_FRICTION_COEFFICIENT
nu = sim_opts.NU
u_ref_speed = sim_opts.REFERENCE_HORIZONTAL_VELOCITY_AT_INLET
wave_amp = sim_opts.VELOCITY_MODULATOR
wave_period = sim_opts.VELOCITY_PERIOD
kick_period = sim_opts.KICK_PERIOD

L_x, L_y = swehelpers.get_mesh_extent(mesh)['x_max'], swehelpers.get_mesh_extent(mesh)['y_max']

# Facet basis for the inlet/outlet flux (Continuity boundary condition)
facet_basis_h = fem.FacetBasis(mesh, basis_h.elem, facets=mesh.boundaries['Inflow'], intorder=4)
facet_basis_out = fem.FacetBasis(mesh, basis_h.elem, facets=mesh.boundaries['Outflow'], intorder=4)
facet_basis_v_out = fem.FacetBasis(mesh, basis_v.elem, facets=mesh.boundaries['Outflow'], intorder=4)

# --- 2. BOUNDARY IDENTIFICATION ---
inflow_v_idx = basis_v.get_dofs(mesh.boundaries['Inflow']).all()
island_v_idx = basis_v.get_dofs(mesh.boundaries['Island']).all()
wall_v_idx   = basis_v.get_dofs(mesh.boundaries['Walls']).all() # Top and Bottom only

total_dirichlet_indices = np.unique(np.concatenate([
    inflow_v_idx, inflow_v_idx + n_v,     # Inlet: u=U, v=0
    island_v_idx, island_v_idx + n_v,     # Island: u=0, v=0 (No-slip)
    wall_v_idx + n_v                      # Walls: v=0 ONLY (Slip wall)
]))

# u_storage = np.zeros((num_frames, n_v))
# v_storage = np.zeros((num_frames, n_v))
# h_storage = np.zeros((num_frames, n_h))

zb_func = swehelpers.zb_func_flat_top_with_wake
zb_nodes = basis_h.project(zb_func)

# Pre-calculate static fields
izb_v = basis_v.interpolate(basis_v.project(zb_func))
izb_h = basis_h.interpolate(basis_h.project(zb_func))

h_e_func = lambda x: mesh.param()
ihe_v = basis_v.interpolate(basis_v.project(h_e_func))
ihe_h = basis_h.interpolate(basis_h.project(h_e_func))

def get_tau(u_val, v_val, dt, h_e_val):
    vel_mag = np.sqrt(u_val**2 + v_val**2) + 1e-6
    return 1.0 / np.sqrt((2/dt)**2 + (2*vel_mag/h_e_val)**2)

def get_phi_s(phi, w):
    tau = get_tau(w['u'].value, w['v'].value, dt, w['h_e'].value)
    return tau * (w['u'].value * grad(phi)[0] + w['v'].value * grad(phi)[1])

@fem.LinearForm
def inflow_flux(phi, w):
    depth = H_ref + w['h'].value - w['zb'].value
    depth_reg = np.maximum(depth, 0.1)
    return - (depth_reg * w['u_target'].value) * phi

@fem.BilinearForm
def j_inflow_flux(psi, phi, w):
    return - (w['u_target'].value) * phi * psi

@fem.LinearForm
def outflow_flather(phi, w):
    depth = H_ref + w['h'].value - w['zb'].value
    depth_reg = np.maximum(depth, 0.1)
    c = np.sqrt(g * H_ref)
    flux = depth_reg * w['u'].value + c * w['h'].value
    return flux * phi

@fem.BilinearForm
def j_outflow_flather(psi, phi, w):
    c = np.sqrt(g * H_ref)
    return (w['u'].value + c) * psi * phi

@fem.BilinearForm
def j_outflow_flather_u(psi, phi, w):
    depth = H_ref + w['h'].value - w['zb'].value
    depth_reg = np.maximum(depth, 0.1)
    return depth_reg * psi * phi

@fem.LinearForm
def res_u(phi, w):
    u, v, h, zb, un = w['u'], w['v'], w['h'], w['zb'], w['un']
    depth = H_ref + h.value - zb.value
    depth_reg = np.maximum(depth, 0.1)
    speed = np.sqrt(u.value**2 + v.value**2 + 1e-6)
    friction = (g * n_manning**2 * speed / depth_reg**(1.33)) * u.value
    strong_res = ((u.value - un.value)/dt + u.value*u.grad[0] + v.value*u.grad[1] + g*h.grad[0] + friction)
    res = phi * strong_res + nu * dot(u.grad, grad(phi))
    return res + strong_res * get_phi_s(phi, w)

@fem.LinearForm
def res_v(phi, w):
    u, v, h, zb, vn = w['u'], w['v'], w['h'], w['zb'], w['vn']
    depth = H_ref + h.value - zb.value
    depth_reg = np.maximum(depth, 0.1)
    speed = np.sqrt(u.value**2 + v.value**2 + 1e-6)
    friction = (g * n_manning**2 * speed / depth_reg**(1.33)) * v.value
    strong_res = ((v.value - vn.value)/dt + u.value*v.grad[0] + v.value*v.grad[1] + g*h.grad[1] + friction)
    res = phi * strong_res + nu * dot(v.grad, grad(phi))
    return res + strong_res * get_phi_s(phi, w)

@fem.LinearForm
def res_h(phi, w):
    u, v, h, zb, hn = w['u'], w['v'], w['h'], w['zb'], w['hn']
    depth = H_ref + h.value - zb.value
    depth_reg = np.maximum(depth, 0.1)
    res = (h.value - hn.value)/dt * phi - dot(depth_reg * np.array([u.value, v.value]), grad(phi))
    return res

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

# jacobian w.r.t backwards is just constant -1/DT * M
@fem.BilinearForm
def mass_form(psi, phi, w):
    return psi * phi

M_v = mass_form.assemble(basis_v)
M_h = mass_form.assemble(basis_h)

inv_dt = -1.0 / dt
sqrt_dt = np.sqrt(dt)

J_prev = sp.block_array([[inv_dt * M_v, None, None], [None, inv_dt * M_v, None], [None, None, inv_dt * M_h]])
J_prev = J_prev.tocsr() # Force CSR format for ultra-fast multiplication

zb_h_dofs = basis_h.project(zb_func)
u_prof_h_dofs = basis_h.project(lambda x: 4 * (x[1]/L_y) * (1 - x[1]/L_y))
u_prof_v_dofs = basis_v.project(lambda x: 4 * (x[1]/L_y) * (1 - x[1]/L_y))

# intialisation and hdf5 setup
gp_v_params = np.asarray(sim_opts.V_GP_PARAMS)
gp_h_params = np.asarray(sim_opts.H_GP_PARAMS)

L_v = swehelpers.build_L_for_islandSWE(basis_v.doflocs.T,
                                       [gp_v_params[0],gp_v_params[1]],
                                       int(gp_v_params[2]),
                                       L_x,
                                       L_y,
                                       basis_v.get_dofs(mesh.boundaries['Island']).all())

L_h = swehelpers.build_L_for_islandSWE(basis_h.doflocs.T,
                                       [gp_h_params[0],gp_h_params[1]],
                                       int(gp_h_params[2]),
                                       L_x,
                                       L_y,
                                       basis_h.get_dofs(mesh.boundaries['Island']).all())

# L_Q = np.vstack([sqrt_dt * M_v @ L_v, sqrt_dt * M_v @ L_v, sqrt_dt * M_h @ L_h]) # (2N_u + N_h, Rank)
zero_v = np.zeros((n_v, L_v.shape[1]))
zero_h = np.zeros((n_h, L_h.shape[1]))

L_Q = np.block([
    [sqrt_dt * M_v @ L_v, zero_v,             zero_v],
    [zero_v,             sqrt_dt * M_v @ L_v, zero_v],
    [zero_h,             zero_h,             sqrt_dt * M_h @ L_h]
])
print(f"L_Q.shape: {L_Q.shape}")


LOW_RANK_K = L_Q.shape[1]

# Fields for interpolation
u_n, v_n = basis_v.zeros(), basis_v.zeros()
h_n = basis_h.zeros()
u_curr, v_curr, h_curr = u_n.copy(), v_n.copy(), h_n.copy()

curr_L = L_Q.copy()
f_h5 = h5py.File(H5_FILEPATH, 'a')
group_name = str(f"{config_spinup.PARENT_DATASET_OPTIONS.GROUPNAME}_{config_spinup.SAVING_OPTIONS.GROUPNAME}")
if group_name in f_h5:
    del f_h5[group_name]

group = f_h5.create_group(group_name)
labels = config_spinup.SAVING_OPTIONS.DATASET_LABELS

with open(args.config, "r") as config_file:
    raw_config = json.load(config_file)

# 1. Save Simulation Options
for key, val in raw_config.get("SIMULATION_OPTIONS", {}).items():
    if isinstance(val, (list, dict)):
        group.attrs[key] = json.dumps(val) # Store lists/dicts as strings
    else:
        group.attrs[key] = val

for key, val in raw_config.get("SAVING_OPTIONS", {}).get("METADATA", {}).items():
    if isinstance(val, (list, dict)):
        group.attrs[key] = json.dumps(val)
    else:
        group.attrs[key] = val

group.attrs["CREATION_DATE"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

ds_m_spin = group.create_dataset(labels.SPIN.UVH_FIELD_MEAN, shape=(num_frames, 2*n_v + n_h), dtype='f4')
ds_L_spin = group.create_dataset(labels.SPIN.UVH_FIELD_L, shape=(num_frames, 2*n_v + n_h, LOW_RANK_K), dtype='f4')

group.create_dataset(labels.SPATIAL_COORDINATES_V, data=basis_v.doflocs.T)
group.create_dataset(labels.SPATIAL_COORDINATES_H, data=basis_h.doflocs.T)
group.create_dataset(labels.TEMPORAL_COORDINATES, data=time_steps)

# Master list of all constrained nodes
total_dirichlet_indices = np.unique(np.concatenate([
    inflow_v_idx, inflow_v_idx + n_v,
    island_v_idx, island_v_idx + n_v,
    wall_v_idx + n_v
]))
# Pre-calculate profile on the facet for w_facet
iu_prof_facet = facet_basis_h.interpolate(u_prof_h_dofs)
izb_facet     = facet_basis_h.interpolate(zb_h_dofs)
iu_prof_v     = basis_v.interpolate(u_prof_v_dofs)
iu_prof_h     = basis_h.interpolate(u_prof_h_dofs)

# and outfacet
izb_out = facet_basis_out.interpolate(zb_h_dofs)
celerity = np.sqrt(g * H_ref)

@fem.LinearForm
def integral_phi(phi, w):
    return phi

# This vector contains the area associated with each node
h_mass_vector = integral_phi.assemble(basis_h)

# --- 6. TIME LOOP ---
J = None 
last_iter_count = 0
step_idx = 0

L_Q_projected_cache = None
J_cond_is_new = True

pred_m = np.concatenate([u_curr, v_curr, h_curr])
pred_L = L_Q

ds_m_spin[0] = pred_m
ds_L_spin[0] = pred_L

print(f"pred_m.shape: {pred_m.shape}")

pbar = tqdm(np.arange(0, t_end, dt))
for i, t in enumerate(pbar):
    # 1. Targets for this time step
    # u_target_val = min(5.0, t/2000)  # Gradually ramp up current
    print('Step started')
    ramp = min(1.0, t / 2000.0) 
    
    u_base = u_ref_speed * ramp
    
    # Oscillating wave with amplitude 1.0 m/s and period of 7200s
    # u_wave = 1.0 * ramp * np.sin(2 * np.pi * t / wave_period)
    u_wave = wave_amp * ramp * (-np.cos(2 * np.pi * t / wave_period))
    
    u_target_val = np.max([0.1, u_base + u_wave])

    # 2. Kick the symmetry (A temporary cross-wind)
    v_kick = 0.1 * np.sin(np.pi * t / 2000) if t < kick_period else 0.0
    if v_kick != 0.0:
        v_n += v_kick * np.exp(-((basis_v.doflocs[0] - 8000)**2 + (basis_v.doflocs[1] - 7500)**2) / 2e6)

    # 2. Interpolate time-n fields (once per step)
    iun = basis_v.interpolate(u_n)
    ivn = basis_v.interpolate(v_n)
    ihn = basis_h.interpolate(h_n)

    if i > 1:
        u_curr = u_n + (u_n - ds_m_spin[i-1,:n_v])
        v_curr = v_n + (v_n - ds_m_spin[i-1,n_v:2*n_v])
        h_curr = h_n + (h_n - ds_m_spin[i-1,2*n_v:])
    else:
        u_curr, v_curr, h_curr = u_n.copy(), v_n.copy(), h_n.copy()
    
    for iter in range(8):
        print(f"iteration: {iter}")
        # 3. Interpolate current guess
        iu = basis_v.interpolate(u_curr)
        iv = basis_v.interpolate(v_curr)
        ih = basis_h.interpolate(h_curr)

        # Build Parameter Dictionaries (Passing u_target as a field)
        target_field_v = iu_prof_v * u_target_val
        target_field_h = iu_prof_h * u_target_val
        
        w_v = {'u': iu, 'v': iv, 'h': ih, 'zb': izb_v, 'un': iun, 'vn': ivn, 'hn': ihn, 'h_e': ihe_v, 'u_target': target_field_v}
        w_h = {'u': iu, 'v': iv, 'h': ih, 'zb': izb_h, 'un': iun, 'vn': ivn, 'hn': ihn, 'h_e': ihe_h, 'u_target': target_field_h}

        # Boundary dictionary (specifically for the facet basis)
        w_facet = {
            'h': facet_basis_h.interpolate(h_curr),
            'zb': izb_facet,
            'u_target': iu_prof_facet * u_target_val
        }
        
        w_facet_out = {
                'h': facet_basis_out.interpolate(h_curr),
                'u': facet_basis_v_out.interpolate(u_curr),  # <--- Add this!
                'zb': izb_out
            }

        # 4. Assemble Residuals
        Ru = res_u.assemble(basis_v, **w_v)
        Rv = res_v.assemble(basis_v, **w_v)
        Rh = res_h.assemble(basis_h, **w_h)
        # Add the 'Soft' boundary flux
        Rh += inflow_flux.assemble(facet_basis_h, **w_facet)
        Rh += outflow_flather.assemble(facet_basis_out, **w_facet_out)
        
        res = np.concatenate([Ru, Rv, Rh])

        rebuild_J = (iter == 0 or iter == 1) and (step_idx % 10 == 0 or last_iter_count > 4 or J is None)

        if rebuild_J:
            Juu = j_uu.assemble(basis_v, basis_v, **w_v)
            Juv = j_uv.assemble(basis_v, basis_v, **w_v)
            Juh = j_uh.assemble(basis_h, basis_v, **w_v)
            Jvu = j_vu.assemble(basis_v, basis_v, **w_v)
            Jvv = j_vv.assemble(basis_v, basis_v, **w_v)
            Jvh = j_vh.assemble(basis_h, basis_v, **w_v)
            Jhu = j_hu.assemble(basis_v, basis_h, **w_h)
            Jhv = j_hv.assemble(basis_v, basis_h, **w_h)
            Jhh = j_hh.assemble(basis_h, basis_h, **w_h)
            
            Jhh += j_inflow_flux.assemble(facet_basis_h, **w_facet)
            Jhh += j_outflow_flather.assemble(facet_basis_out, **w_facet_out)
            Jhu += j_outflow_flather_u.assemble(facet_basis_v_out, facet_basis_out, **w_facet_out)

            J = sp.bmat([[Juu, Juv, Juh], [Jvu, Jvv, Jvh], [Jhu, Jhv, Jhh]], format='csr')

        y_coords = basis_v.doflocs[1, inflow_v_idx]
        perturb = 1.0
        u_inflow_vec = u_target_val * (4 * (y_coords / L_y) * (1 - y_coords / L_y)) * perturb
        # u_inflow_vec = u_target_val * 4 * (y_coords / L_y) * (1 - y_coords / L_y)
        u_inflow_vec = np.maximum(u_inflow_vec, 0) # Safety clamp

        # Initialize an empty target vector for the whole block system
        x_target = np.zeros(2*n_v + n_h)
        
        # Populate the target values ONLY at the boundaries
        x_target[inflow_v_idx] = u_inflow_vec      # Inflow u
        x_target[inflow_v_idx + n_v] = 0.0         # Inflow v
        x_target[island_v_idx] = 0.0               # Island u (No-slip)
        x_target[island_v_idx + n_v] = 0.0         # Island v (No-slip)
        x_target[wall_v_idx + n_v] = 0.0           # Wall v (Slip condition)

        # The Newton solver needs delta_x, so the target delta is (Target - Current)
        x_curr = np.concatenate([u_curr, v_curr, h_curr])
        delta_target = x_target - x_curr
        # 7. Condense the system
        # This MUST happen every iteration because `res` and `delta_target` are new,
        # even if `J` is old.
        J_cond, res_cond, delta_cond, I = condense(J, -res, x=delta_target, D=total_dirichlet_indices)

        # 8. Factorize J (ONLY if it was just rebuilt)
        if rebuild_J:
            try:
                # If you instantiated pardiso_solver = PyPardisoSolver() at the top of your script
                pardiso_solver.factorize(J_cond)
            except NameError:
                # Fallback to scipy if PyPardiso isn't installed
                from scipy.sparse.linalg import splu
                lu_solver = splu(J_cond)
            J_cond_is_new = True


        # 9. Solve using the CACHED factorization (Super fast!)
        try:
            delta_interior = pardiso_solver.solve(J_cond, res_cond)
        except NameError:
            delta_interior = lu_solver.solve(res_cond)
        
        # 10. Reconstruct and Update
        delta = delta_cond.copy()          
        delta[I] = delta_interior          

        u_curr += delta[:n_v]
        v_curr += delta[n_v:2*n_v]
        h_curr += delta[2*n_v:]

        if np.linalg.norm(delta) < 1e-4:
            last_iter_count = iter + 1
            break
    
    print('iteration complete')
    step_idx += 1

    total_mass = h_mass_vector @ h_curr

    # Correct Froude Number Calculation (Must include bathymetry!)
    # We check it at the quadrature points using the interpolated values
    u_val = basis_v.interpolate(u_curr).value
    v_val = basis_v.interpolate(v_curr).value
    h_val = basis_h.interpolate(h_curr).value
    zb_val = basis_h.interpolate(zb_h_dofs).value

    vel_mag = np.sqrt(u_val**2 + v_val**2)
    # The true total depth:
    depth_total = np.maximum(H_ref + h_val - zb_val, 0.1)
    
    # Froude = U / sqrt(gD)
    fr_num = vel_mag / np.sqrt(g * depth_total)
    max_fr = np.max(fr_num)
    
    # CFL Calculation
    celerity = np.sqrt(g * depth_total)
    h_e_val = ihe_v.value 
    courant_nums = (vel_mag + celerity) * dt / h_e_val
    max_cfl = np.max(courant_nums)

    pbar.set_postfix({
        "Fr": f"{max_fr:.2f}",
        "CFL": f"{max_cfl:.1f}",
        "Mass": f"{total_mass:.2e}",
        "Iter": iter + 1
    })
    print('pbar metrics calculated')

    pred_m = np.concatenate([u_curr, v_curr, h_curr])
    ds_m_spin[i] = pred_m
    print('pred_m stored!')

    t_start_cov = time.time()
    rhs_prior = (J_prev @ pred_L)[I, :]
    L_pred_1_interior = np.empty_like(rhs_prior)

    CHUNK_SIZE = 256
    try:
        for c in range(0, rhs_prior.shape[1], CHUNK_SIZE):
            L_pred_1_interior[:, c:c+CHUNK_SIZE] = pardiso_solver.solve(J_cond, rhs_prior[:, c:c+CHUNK_SIZE])
    except NameError:
        L_pred_1_interior = lu_solver.solve(rhs_prior)

    # --- B. Project Process Noise (ONLY IF J CHANGED!) ---
    if J_cond_is_new or L_Q_projected_cache is None:
        print("  [Notice] J_cond changed. Re-solving Process Noise (L_Q)...")
        rhs_noise = L_Q[I, :]
        L_Q_projected_cache = np.empty_like(rhs_noise)
        try:
            for c in range(0, rhs_noise.shape[1], CHUNK_SIZE):
                L_Q_projected_cache[:, c:c+CHUNK_SIZE] = pardiso_solver.solve(J_cond, rhs_noise[:, c:c+CHUNK_SIZE])
        except NameError:
            L_Q_projected_cache = lu_solver.solve(rhs_noise)
            
        J_cond_is_new = False # Reset flag

    L_pred_2_interior = L_Q_projected_cache
    
    t_solve = time.time()
    print(f"  [Time] Sparse MatMul & Solves: {t_solve - t_start_cov:.2f}s")

    # --- C. Reconstruct Full Matrices ---
    L1_full = np.zeros((2*n_v + n_h, LOW_RANK_K))
    L2_full = np.zeros((2*n_v + n_h, LOW_RANK_K))

    L1_full[I, :] = L_pred_1_interior
    L2_full[I, :] = L_pred_2_interior
    
    L_combined = np.hstack([L1_full, L2_full]) # Shape: (N, 3072)
    print(f"L_combined.shape: {L_combined.shape}")
    # --- D. Truncate ---
    t_mat = time.time()
    # Using np.dot explicitly routes better to Intel MKL/OpenBLAS than the @ operator
    C = np.dot(L_combined.T, L_combined) 
    
    t_eig = time.time()
    
    # eigh is optimized for symmetric matrices
    eigvals, eigvecs = np.linalg.eigh(C)
    
    t_trunc = time.time()

    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx]
    V_k = eigvecs[:, :LOW_RANK_K]

    pred_L = np.dot(L_combined, V_k) 
    print(f"pred_L.shape: {pred_L.shape}")
    
    t_end_cov = time.time()
    
    print(f"  [Time] Dot Product (L.T @ L): {t_eig - t_mat:.2f}s")
    print(f"  [Time] Eigendecomposition: {t_trunc - t_eig:.2f}s")
    print(f"  [Time] Final Reconstruct: {t_end_cov - t_trunc:.2f}s")

    ds_L_spin[i] = pred_L
    print('  pred_L stored!')

    u_n, v_n, h_n = u_curr.copy(), v_curr.copy(), h_curr.copy()