from pathlib import Path

import yaml

from envs._GLOBAL_CONFIGS import CONFIGS_PATH


def load_camera_configs():
    with (Path(CONFIGS_PATH) / "_camera_config.yml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def get_camera_config(camera_type):
    configs = load_camera_configs()
    if camera_type not in configs:
        raise KeyError(f"camera {camera_type} is not defined")
    return configs[camera_type]
