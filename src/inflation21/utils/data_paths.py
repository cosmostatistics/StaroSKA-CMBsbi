"""
Centralized module for managing data file paths.

This module provides a single source of truth for all data file paths used throughout the package.
This avoids hardcoding paths throughout the codebase and makes it easier to relocate data files.

Usage:
    from inflation21.utils.data_paths import get_data_path

    bounds_file = get_data_path("sim_bounds")
    cls_file = get_data_path("cls_stat")
"""

import os
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# Define the base calcfiles directory relative to this module
_CALCFILES_BASE = Path(__file__).parent.parent / "simulate" / "calcfiles"

# Define all known data files
_DATA_FILES = {
    "sim_bounds": "sim_bounds.npz",
    "cls_stat": "cls_stat.npz",
    "ps_min_max": "ps_min_max.npz",
    "plik_lite_files": "plik_lite_files.npz",
}

# Define noise mock directories
_MOCK_DIRS = {
    "opt_mocks": "opt_mocks",
    "mod_mocks": "mod_mocks",
}


def get_calcfiles_base() -> Path:
    """
    Get the base calcfiles directory.

    Returns:
        Path: The calcfiles base directory path
    """
    return _CALCFILES_BASE


def set_calcfiles_base(base_path: str) -> None:
    """
    Override the default calcfiles base directory.

    Args:
        base_path: New path to calcfiles directory
    """
    global _CALCFILES_BASE
    _CALCFILES_BASE = Path(base_path)
    logger.info(f"Calcfiles base path set to: {_CALCFILES_BASE}")


def get_data_path(data_key: str, custom_base: Optional[str] = None) -> str:
    """
    Get the full path to a data file.

    Args:
        data_key: Key identifying the data file (e.g., "sim_bounds", "cls_stat")
        custom_base: Optional custom base directory. If not provided, uses default.

    Returns:
        str: Full path to the data file

    Raises:
        ValueError: If data_key is not recognized
    """
    if data_key not in _DATA_FILES:
        raise ValueError(
            f"Unknown data key: {data_key}. Available keys: {list(_DATA_FILES.keys())}"
        )

    base = Path(custom_base) if custom_base else _CALCFILES_BASE
    file_path = base / _DATA_FILES[data_key]

    return str(file_path)


def get_mock_dir(mock_type: str, custom_base: Optional[str] = None) -> str:
    """
    Get the full path to a mock noise directory.

    Args:
        mock_type: Type of mock (e.g., "opt_mocks", "mod_mocks")
        custom_base: Optional custom base directory. If not provided, uses default.

    Returns:
        str: Full path to the mock directory

    Raises:
        ValueError: If mock_type is not recognized
    """
    if mock_type not in _MOCK_DIRS:
        raise ValueError(
            f"Unknown mock type: {mock_type}. Available types: {list(_MOCK_DIRS.keys())}"
        )

    base = Path(custom_base) if custom_base else _CALCFILES_BASE
    mock_path = base / _MOCK_DIRS[mock_type]

    return str(mock_path)


def get_noise_file_pattern(noise_level: str = "opt", custom_base: Optional[str] = None) -> str:
    """
    Get the file pattern for SKA noise mocks.

    Args:
        noise_level: Noise level ("opt" for optimistic, "mod" for moderate)
        custom_base: Optional custom base directory

    Returns:
        str: File pattern for glob matching

    Raises:
        ValueError: If noise_level is not recognized
    """
    if noise_level not in ["opt", "mod"]:
        raise ValueError(f"Unknown noise level: {noise_level}. Use 'opt' or 'mod'")

    mock_type_map = {"opt": "opt_mocks", "mod": "mod_mocks"}
    mock_type = mock_type_map[noise_level]
    mock_dir = get_mock_dir(mock_type, custom_base)

    # Pattern for SKA noise files
    pattern = os.path.join(
        mock_dir, f"SKA1_Lowtrack_6.0hr_{noise_level}_0.*_LargeHII_Pk_Ts1_Tb9_nf0.52_v2.npz"
    )

    return pattern


def validate_data_files(custom_base: Optional[str] = None) -> dict:
    """
    Check which data files exist and which are missing.

    Args:
        custom_base: Optional custom base directory

    Returns:
        dict: Dictionary with 'exists' and 'missing' lists

    Example:
        validation = validate_data_files()
        if validation['missing']:
            print(f"Missing files: {validation['missing']}")
    """
    base = Path(custom_base) if custom_base else _CALCFILES_BASE

    exists = []
    missing = []

    for key, filename in _DATA_FILES.items():
        file_path = base / filename
        if file_path.exists():
            exists.append(key)
        else:
            missing.append(key)

    return {"exists": exists, "missing": missing}
