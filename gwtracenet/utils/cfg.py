import importlib.util
from pathlib import Path
import sys
from typing import Union

from addict import Dict


class ConfigDict(Dict):
    def __missing__(self, name):
        raise KeyError(name)

    def __getattr__(self, name):
        try:
            value = super().__getattr__(name)
        except KeyError:
            ex = AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")
        else:
            return value
        raise ex


def py2dict(file_path: Union[str, Path]) -> dict:
    """Load a Python config file by path without colliding with installed packages."""
    file_path = Path(file_path).resolve()

    if file_path.suffix != ".py":
        raise TypeError(f"Only .py files can be parsed, but got {file_path.name} instead.")
    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")

    config_dir = str(file_path.parent)
    module_name = f"_gwtracenet_cfg_{file_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load config from {file_path}")

    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, config_dir)
    try:
        spec.loader.exec_module(mod)
    finally:
        if sys.path and sys.path[0] == config_dir:
            sys.path.pop(0)
    return {name: value for name, value in mod.__dict__.items() if not name.startswith("__")}


def py2cfg(file_path: Union[str, Path]) -> ConfigDict:
    return ConfigDict(py2dict(file_path))
