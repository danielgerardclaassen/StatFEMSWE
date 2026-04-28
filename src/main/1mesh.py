import json
import argparse

import src.swehelpers as swehelpers

parser = argparse.ArgumentParser(description="Build meshes for DGP and PRED")
parser.add_argument("--config", type=str, required=True, help="Path to the JSON config file")
args = parser.parse_args()

with open(args.config, "r") as f:
    config = json.load(f)

PROJECT_ROOT = swehelpers.get_project_root()

config = swehelpers.dict_to_sns(config)

print('Building meshes...')

swehelpers.create_2DSWE_cylinder_meshes(config)

print("Done!")