# Use bash for all commands
SHELL := /bin/bash

# Define the environment name (change if needed)
CONDA_ENV_NAME := swe-statfem

swe_mesh = src.main.1mesh
swe_mesh_config = src/config/1mesh_config.json

swe_dgp = src.main.2dgp
swe_dgp_config = src/config/2dgp_config.json

swe_obs = src.main.3obs
swe_obs_config = src/config/3obs_config.json

.PHONY: swe_mesh
swe_mesh:
	@echo "--- Running 2D SWE mesh generation ---"
	conda run --no-capture-output -n $(CONDA_ENV_NAME) python -m $(swe_mesh) --config $(swe_mesh_config)

.PHONY: swe_obs
swe_obs:
	@echo "--- Running 2D SWE observations ---"
	conda run --no-capture-output -n $(CONDA_ENV_NAME) python -m $(swe_obs) --config $(swe_obs_config)

.PHONY: swe_dgp
swe_dgp:
	@echo "--- Running 2D SWE DGP ---"
	conda run --no-capture-output -n $(CONDA_ENV_NAME) python -m $(swe_dgp) --config $(swe_dgp_config)

