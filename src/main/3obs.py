import h5py
import json
import argparse
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use('science')

import src.swehelpers as swehelpers

parser = argparse.ArgumentParser(description="Make observations of 2D KS Equation")
parser.add_argument("--config", type=str, required=True, help="Path to the JSON config file")
args = parser.parse_args()

with open(args.config, "r") as f:
    config_obs = json.load(f)

config_obs = swehelpers.dict_to_sns(config_obs)
PROJECT_ROOT = swehelpers.get_project_root()

H5_FILEPATH = PROJECT_ROOT / "data" / "results" / str(f"{config_obs.PARENT_DATASET_OPTIONS.FILEPATH}.h5")
VALIDATION_DIR = PROJECT_ROOT / "figures" / "verification" / "obs"

VALIDATING = bool(config_obs.SAVING_OPTIONS.VALIDATE)
if VALIDATING:
    print(f"Cleaning validation directory: {VALIDATION_DIR}")
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    for file in VALIDATION_DIR.glob("*.png"):
        file.unlink()

dgp_data, dgp_metadata = swehelpers.load_h5_dataset(H5_FILEPATH, config_obs.PARENT_DATASET_OPTIONS.GROUPNAME)
dgp_metadata = swehelpers.dict_to_sns(dgp_metadata)

OBS_META = dgp_metadata
OBS_META.TYPE = "OBS"
OBS_META.NOTES = f"{dgp_metadata.NOTES} | Observed with {config_obs.OBSERVATION_OPTIONS.DRIFTERS_NUM} drifters"
OBS_META.PARAMETERS.__dict__.update(config_obs.OBSERVATION_OPTIONS.__dict__)

obs_op = config_obs.OBSERVATION_OPTIONS

random_seed = obs_op.RANDOM_SEED
N_drifters = obs_op.DRIFTERS_NUM
T_start = obs_op.T_START
T_end = obs_op.T_END
noise_param = obs_op.NOISE_STD
dt = dgp_metadata.PARAMETERS.DT
v_scale = obs_op.V_SCALE
u_storage = dgp_data["u_field"]
v_storage = dgp_data["v_field"]
h_storage = dgp_data["h_field"]
v_coords = dgp_data["node_coords_v"]
h_coords = dgp_data["node_coords_h"]
t_coords = dgp_data["time_coords"]
bbox_x0, bbox_x1, bbox_y0, bbox_y1 = obs_op.OBS_BOX
island_center = np.array([dgp_metadata.PARAMETERS.MESH.ISLAND.CENTER_X, dgp_metadata.PARAMETERS.MESH.ISLAND.CENTER_Y])
island_radius = dgp_metadata.PARAMETERS.MESH.ISLAND.RADIUS
island_buffer = obs_op.BUFFER

starts = swehelpers.generate_starts(N_drifters,
                                    center = island_center,
                                    radius = island_radius,
                                    buffer = island_buffer,
                                    random_seed = random_seed)

# ASSUMES DGP DATASET STARTS AT T=0
observations = swehelpers.simulate_all_drifters(
    start_positions = starts,
    t_start = T_start,
    t_end = T_end,
    native_dt = dt,
    u_storage = u_storage,
    v_storage = v_storage,
    h_storage = h_storage,
    v_coords = v_coords,
    h_coords = h_coords,
    bounding_box_x0 = bbox_x0,
    bounding_box_x1 = bbox_x1,
    bounding_box_y0 = bbox_y0,
    bounding_box_y1 = bbox_y1,
    v_scale = v_scale,
    noise_scale = noise_param
)
times = observations['times']
paths = observations['paths'] 
h_observations = observations['h_observations']

if VALIDATING:
    # print(h_coords)
    fig, axes = plt.subplots(2,1,figsize=(8,9))
    axes[0].scatter(h_coords[:,0], h_coords[:,1], c='gray', s=1, alpha=0.1)
    for drift_num in range(N_drifters):
        axes[0].scatter(paths[0, drift_num, 0], paths[0, drift_num, 1], c='green', label='Start' if drift_num == 0 else None) # Start
        axes[0].plot(paths[:, drift_num, 0], paths[:, drift_num, 1], label=f'Drifter {drift_num+1}')
    axes[0].legend()
    axes[0].set_xlim(bbox_x0,bbox_x1)
    axes[0].set_ylim(bbox_y0,bbox_y1)
    axes[0].set_title("Drifter Trajectory in Vortex Wake")
    # axes[0].set_aspect('equal')

    for drift_num in range(N_drifters):
        axes[1].plot(h_observations[:,drift_num], label=f'Drifter {drift_num+1}')
    axes[1].set_title(f"Observed Fluid Height, noise = {noise_param}")
    axes[1].legend()
    plt.tight_layout()
    timestring = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    plt.savefig(VALIDATION_DIR / f"drifter_paths_and_obs_{timestring}.png", dpi=300)
    plt.close()


if bool(config_obs.SAVING_OPTIONS.SAVING):
    # 1. Define what we are actually saving (the results of simulate_all_drifters)
    # Use the labels defined in your OBS config
    labels = config_obs.SAVING_OPTIONS.DATASET_LABELS
    
    data_to_save = {
        labels.SPATIAL_COORDINATES: paths,            # The (N, T, 2) drifter paths
        labels.TEMPORAL_COORDINATES: times,            # The temporal coordinates of observations
        labels.FIELD: h_observations,  # The observed fluid height along paths
        "starts": starts                     # Good to save the initial positions too
    }
    
    # 2. Set the save path
    # We usually save OBS into the same H5 file as the DGP, but in a different group
    SAVE_PATH = PROJECT_ROOT / "data" / "results" / f"{config_obs.PARENT_DATASET_OPTIONS.FILEPATH}.h5"
    
    # 3. Call the helper
    swehelpers.save_to_h5(
        filepath=SAVE_PATH,
        groupname= f"{config_obs.PARENT_DATASET_OPTIONS.GROUPNAME}_{config_obs.SAVING_OPTIONS.GROUPNAME}",
        data_dict=data_to_save,
        metadata=OBS_META, # Using our inherited metadata object
        overwrite=bool(config_obs.SAVING_OPTIONS.OVERWRITE)
    )