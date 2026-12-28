import logging
import os
from typing import Any

import yaml
from platformdirs import PlatformDirs

APIURL_KEY = 'default_api_url'
APIKEY_KEY = 'api_key'

ENV_VARS = {
    APIKEY_KEY: 'DATAMINT_API_KEY',
    APIURL_KEY: 'DATAMINT_API_URL'
}

DEFAULT_VALUES = {
    APIURL_KEY: 'https://api.datamint.io'
}

DEFAULT_DEPLOY_MODEL_ALIAS = 'latest'
DEFAULT_UPLOAD_WORKLIST_NAME = 'Imported annotations'

_LOGGER = logging.getLogger(__name__)

DIRS = PlatformDirs(appname='datamintapi')
CONFIG_FILE = os.path.join(DIRS.user_config_dir, 'datamintapi.yaml')
try:
    DATAMINT_DATA_DIR = os.path.join(os.path.expanduser("~"), '.datamint')
except Exception as e:
    _LOGGER.error(f"Could not determine home directory: {e}")
    DATAMINT_DATA_DIR = None


def get_env_var_name(key: str) -> str:
    return ENV_VARS[key]


def read_config() -> dict[str, Any]:
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r') as configfile:
            config = yaml.safe_load(configfile) or {}
        if not isinstance(config, dict):
            raise ValueError(f"Invalid configuration format in {CONFIG_FILE}. Expected a mapping.")
        config.update({k: v for k, v in DEFAULT_VALUES.items() if k not in config})
        return config
    return DEFAULT_VALUES.copy()


def set_value(key: str,
              value):
    set_values({key: value})


def set_values(values: dict[str, Any]):
    config = read_config()
    config.update(values)
    config_dir = os.path.dirname(CONFIG_FILE) or DIRS.user_config_dir
    if not os.path.exists(config_dir):
        os.makedirs(config_dir, mode=0o700, exist_ok=True)
    fd = os.open(CONFIG_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        configfile = os.fdopen(fd, 'w')
    except BaseException:
        os.close(fd)
        raise
    with configfile:
        yaml.dump(config, configfile)
    if os.name == 'posix':
        os.chmod(CONFIG_FILE, 0o600)
    _LOGGER.debug(f"Configuration saved to {CONFIG_FILE}.")


def get_value(key: str,
              include_envvars: bool = True):
    if include_envvars and key in ENV_VARS:
        env_var = os.getenv(ENV_VARS[key])
        if env_var is not None:
            return env_var

    config = read_config()
    return config.get(key)


def clear_all_configurations():
    if os.path.exists(CONFIG_FILE):
        os.remove(CONFIG_FILE)
