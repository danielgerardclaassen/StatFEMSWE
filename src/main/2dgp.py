import json
import argparse
from datetime import datetime

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import griddata
from scipy.sparse.linalg import spsolve
from scipy.sparse.linalg import factorized
try:
    from pypardiso import spsolve as fast_solve
except ImportError:
    print("pypardiso not found, falling back to scipy's spsolve. For large problems, consider installing pypardiso for better performance.")
    fast_solve = spsolve
from tqdm import tqdm
import matplotlib.pyplot as plt

import skfem as fem
from skfem.helpers import grad, dot
from skfem.utils import condense
import scienceplots

import src.swehelpers as swehelpers

plt.style.use('science')

parser = argparse.ArgumentParser(description="Run 2D KS equation DGP")
parser.add_argument("--config", type=str, required=True, help="Path to the JSON config file")
args = parser.parse_args()

# Load Config
with open(args.config, "r") as f:
    config_dgp = json.load(f)

config_dgp = swehelpers.dict_to_sns(config_dgp)

PROJECT_ROOT = swehelpers.get_project_root()

MESH_DIR = PROJECT_ROOT / "data" / "meshes"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
VALIDATION_DIR = PROJECT_ROOT / "figures" / "verification" / "dgp"
CONFIG_DIR = PROJECT_ROOT / "src" / "config"

mesh_name = f"{config_dgp.SAVING_OPTIONS.MESH_FILENAME}_{config_dgp.SAVING_OPTIONS.METADATA.TYPE}"
mesh_name += f"_{config_dgp.SAVING_OPTIONS.MESH_TAG}"

MESH_PATH = MESH_DIR / f"{mesh_name}.msh"
H5_PATH = RESULTS_DIR / f"{config_dgp.SAVING_OPTIONS.FILEPATH}.h5"
MESH_CONFIG_PATH = CONFIG_DIR / f"1mesh_config.json"

VALIDATING = bool(config_dgp.SAVING_OPTIONS.VALIDATE)
if VALIDATING:
    print(f"Cleaning validation directory: {VALIDATION_DIR}")
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    for file in VALIDATION_DIR.glob("*.png"):
        file.unlink()

t_start = config_dgp.SIMULATION_OPTIONS.T_START
t_end = config_dgp.SIMULATION_OPTIONS.T_END
dt = config_dgp.SIMULATION_OPTIONS.DT
time_steps = np.arange(t_start, t_end, dt)
num_frames = len(time_steps)

mesh = fem.MeshTri.load(MESH_PATH)
basis_v = fem.Basis(mesh, fem.ElementTriP2(), intorder=4)
basis_h = fem.Basis(mesh, fem.ElementTriP1(), intorder=4)

n_v, n_h = basis_v.N, basis_h.N

g = config_dgp.SIMULATION_OPTIONS.G
H_ref = config_dgp.SIMULATION_OPTIONS.REFERENCE_FLUID_HEIGHT
n_manning = config_dgp.SIMULATION_OPTIONS.MANNING_FRICTION_COEFFICIENT
nu = config_dgp.SIMULATION_OPTIONS.NU
u_ref_speed = config_dgp.SIMULATION_OPTIONS.REFERENCE_HORIZONTAL_VELOCITY_AT_INLET
wave_amp = config_dgp.SIMULATION_OPTIONS.VELOCITY_MODULATOR
wave_period = config_dgp.SIMULATION_OPTIONS.VELOCITY_PERIOD
kick_period = config_dgp.SIMULATION_OPTIONS.KICK_PERIOD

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

u_storage = np.zeros((num_frames, n_v))
v_storage = np.zeros((num_frames, n_v))
h_storage = np.zeros((num_frames, n_h))

zb_func = swehelpers.zb_func_flat_top_with_wake
zb_nodes = basis_h.project(zb_func)

if VALIDATING:
    zb_func_x_offset = 8000
    zb_func_y_offset = 7500
    fig, ax = plt.subplots(figsize=(6, 4))
    # 2. Plot the Bathymetry Contours
    cnt = ax.tricontourf(mesh.p[0], mesh.p[1], mesh.t.T, zb_nodes, 
                        levels=20, cmap='terrain')
    # 3. Add a colorbar
    cbar = plt.colorbar(cnt, ax=ax)
    cbar.set_label("Seamount Height (m)")
    island = plt.Circle((zb_func_x_offset, zb_func_y_offset), 800, color='black', zorder=10)
    ax.add_patch(island)

    # 6. Formatting
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Mesh Refinement and Bathymetry (Seamount)")
    plt.axis('equal')

    plt.tight_layout()
    timestring = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    plt.savefig(VALIDATION_DIR / f"mesh_and_bathymetry_{timestring}.png", dpi=300)
    plt.close()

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

zb_h_dofs = basis_h.project(zb_func)
u_prof_h_dofs = basis_h.project(lambda x: 4 * (x[1]/L_y) * (1 - x[1]/L_y))
u_prof_v_dofs = basis_v.project(lambda x: 4 * (x[1]/L_y) * (1 - x[1]/L_y))

# Fields for interpolation
u_n, v_n = basis_v.zeros(), basis_v.zeros()
h_n = basis_h.zeros()
u_curr, v_curr, h_curr = u_n.copy(), v_n.copy(), h_n.copy()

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

pbar = tqdm(np.arange(0, t_end, dt))
for i, t in enumerate(pbar):
    # 1. Targets for this time step
    # u_target_val = min(5.0, t/2000)  # Gradually ramp up current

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
        # Linear extrapolation: x_{n+1} = x_n + (x_n - x_{n-1})
        u_curr = u_n + (u_n - u_storage[i-1,:])
        v_curr = v_n + (v_n - v_storage[i-1,:])
        h_curr = h_n + (h_n - h_storage[i-1,:])
    else:
        u_curr, v_curr, h_curr = u_n.copy(), v_n.copy(), h_n.copy()
    
    for iter in range(8):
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

        if (iter == 0 or iter == 1) and (step_idx % 10 == 0 or last_iter_count > 4 or J is None):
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

        # Unpack ALL 4 values from condense
        J_cond, res_cond, delta_cond, I = condense(J, -res, x=delta_target, D=total_dirichlet_indices)

        # 7. Solve and Update
        # Solve the smaller, perfectly conditioned system
        delta_interior = fast_solve(J_cond, res_cond)
        
        # Reconstruct the full delta vector
        delta = delta_cond.copy()          # delta_cond already contains the exact boundary updates
        delta[I] = delta_interior          # Insert the computed updates for the interior

        u_curr += delta[:n_v]
        v_curr += delta[n_v:2*n_v]
        h_curr += delta[2*n_v:]

        # if np.linalg.norm(delta) < 1e-6:
        if np.linalg.norm(delta) < 1e-4:
            last_iter_count = iter + 1
            break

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
    u_storage[i, :] = u_curr
    v_storage[i, :] = v_curr
    h_storage[i, :] = h_curr
    u_n, v_n, h_n = u_curr.copy(), v_curr.copy(), h_curr.copy()

if VALIDATING:
    # --- PRE-CALCULATE OUTSIDE THE LOOP ---
    @fem.BilinearForm
    def mass_form(psi, phi, w):
        return psi * phi

    # Assemble the Mass Matrix for the velocity basis
    M = mass_form.assemble(basis_v)
    # Factorize it once (this is the expensive part)
    solve_mass = factorized(M.tocsc()) 

    @fem.LinearForm
    def vorticity_rhs(phi, w):
        # curl = dv/dx - du/dy
        return (w['v'].grad[0] - w['u'].grad[1]) * phi

    # --- POST-PROCESSING LOOP ---
    vorticity_all = np.zeros((num_frames, n_v))

    print("Calculating Vorticity...")
    for i in tqdm(range(num_frames)):
        # Interpolate the saved u and v
        w = {'u': basis_v.interpolate(u_storage[i]), 
            'v': basis_v.interpolate(v_storage[i])}
        
        # Assemble the RHS (the "Load Vector")
        b = vorticity_rhs.assemble(basis_v, **w)
        
        # Solve using the pre-factorized matrix (Instant!)
        vorticity_all[i, :] = solve_mass(b)

    timestring = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")

    t_idx = num_frames - 3
    xv, yv = basis_v.doflocs
    u = u_storage[t_idx, :]
    v = v_storage[t_idx, :]
    speed = np.sqrt(u**2 + v**2)

    # 1. Create a regular grid for streamlines
    xi = np.linspace(0, L_x, 300)
    yi = np.linspace(0, L_y, 150)
    X, Y = np.meshgrid(xi, yi)

    # 2. Interpolate u and v onto the regular grid
    U_grid = griddata((xv, yv), u, (X, Y), method='cubic')
    V_grid = griddata((xv, yv), v, (X, Y), method='cubic')

    plt.figure(figsize=(12, 6))

    # Background: Speed
    cnt = plt.tripcolor(xv, yv, speed, shading='gouraud', cmap='viridis')
    plt.colorbar(cnt, label='Velocity Magnitude (m/s)')

    # Overlay: Streamlines
    plt.streamplot(X, Y, U_grid, V_grid, color='white', linewidth=0.5, density=2, arrowsize=0.8)

    # Overlay the Island (Hides any interpolation artifacts inside the island)
    island = plt.Circle((8000, 7500), 800, color='white', zorder=5)
    plt.gca().add_patch(island)

    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title(f"Velocity Magnitude and Streamlines (t = {t_idx * dt}s)")
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(VALIDATION_DIR / f"velocity_magnitude_{timestring}.png", dpi=300)
    plt.close()

    vort = vorticity_all[t_idx, :]
    xh, yh = basis_v.doflocs

    plt.figure(figsize=(12, 5))

    # Use tripcolor with 'gouraud' for smooth, non-pixelated colors
    v_max = np.max(np.abs(vort)) * 0.1  # Clip slightly to make colors pop
    cnt = plt.tripcolor(xh, yh, vort, shading='gouraud', cmap='RdBu_r', vmin=-v_max, vmax=v_max)
    plt.colorbar(cnt, label='Vorticity (1/s)')

    # Draw Island
    island = plt.Circle((8000, 7500), 800, color='gray', edgecolor='black', zorder=5)
    plt.gca().add_patch(island)

    plt.title(f"Von Kármán Vortices in Island Wake (t = {t_idx * dt}s)")
    plt.axis('equal')
    plt.savefig(VALIDATION_DIR / f"vorticity_{timestring}.png", dpi=300)
    plt.close()

    # 1. Get coordinates and data
    x, y = basis_h.doflocs
    # h_data = results[t_idx]
    h_data = h_storage[t_idx, :]

    plt.figure(figsize=(12, 6))

    # 2. Create the filled contours
    cnt = plt.tricontourf(x, y, h_data, cmap='BrBG', extend='both', levels=60)

    # 3. Add a colorbar
    cbar = plt.colorbar(cnt)
    cbar.set_label('Height Anomaly $h$ (meters)', rotation=270, labelpad=15)

    # 4. Overlay the Island (Physical hole in your mesh)
    island = plt.Circle((8000, 7500), 800, color='white', label='Island')
    plt.gca().add_patch(island)

    # 5. Styling
    plt.title(f"Water Surface Height at t = {t_idx * dt:.0f}s")
    plt.xlabel("Distance X (m)")
    plt.ylabel("Distance Y (m)")

    # Zoom into the interesting part of the domain (optional)
    plt.xlim(0, L_x)
    plt.ylim(0, L_y)

    plt.axis('equal') # Prevents the island from looking like an oval
    plt.tight_layout()
    plt.savefig(VALIDATION_DIR / f"height_anomaly_{timestring}.png", dpi=300)
    plt.close()

if bool(config_dgp.SAVING_OPTIONS.SAVING):
    # Combine metadata
    meta = config_dgp.SAVING_OPTIONS.METADATA.__dict__.copy()
    meta["PARAMETERS"] = config_dgp.SIMULATION_OPTIONS.__dict__.copy()

    mesh_config = json.load(MESH_CONFIG_PATH.open())
    mesh_config = swehelpers.dict_to_sns(mesh_config)

    meta["PARAMETERS"]["MESH"] = mesh_config.MESH_OPTS_DGP.__dict__.copy()

    labels = config_dgp.SAVING_OPTIONS.DATASET_LABELS
    data_to_save = {
        labels.U_FIELD: u_storage,
        labels.V_FIELD: v_storage,
        labels.H_FIELD: h_storage,
        labels.TEMPORAL_COORDINATES: time_steps,
        labels.SPATIAL_COORDINATES_V: basis_v.doflocs.T,
        labels.SPATIAL_COORDINATES_H: basis_h.doflocs.T
    }
    
    # Passing Path objects directly now
    swehelpers.save_to_h5(
        filepath=H5_PATH,
        groupname=config_dgp.SAVING_OPTIONS.GROUPNAME,
        data_dict=data_to_save,
        metadata=meta,
        overwrite=bool(config_dgp.SAVING_OPTIONS.OVERWRITE)
    )