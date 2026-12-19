"""
User "app defaults" for face parameters.

VisoMaster's factory defaults are registered by the parameter widgets at
startup in main_window.default_parameters. This module lets the user save
their own face-parameter defaults, stored in
<app folder>/presets/app_defaults/app_defaults.json (inside the app folder,
never on C:, %APPDATA% or the user home; presets/ is the same app-folder
directory the existing presets use, and the subfolder keeps the file out of the
Presets list).

When saved app defaults exist they are overlaid onto
main_window.default_parameters in place, and onto each face-parameter
widget's default_value (used by the per-setting "Reset to default value"
buttons). Every place that starts a new face or resets a face from
default_parameters therefore uses the user's defaults. With no saved app
defaults nothing changes.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping

APP_DEFAULTS_DIRNAME = "app_defaults"
APP_DEFAULTS_FILENAME = "app_defaults.json"
APP_DEFAULTS_FORMAT_VERSION = 1

_EXCLUDED_KEYS = ("InputFolder", "OutputFolder")


def get_app_defaults_path(project_root_path: Path | str) -> Path:
    """Return <app folder>/presets/app_defaults/app_defaults.json."""
    return (
        Path(project_root_path) / "presets" / APP_DEFAULTS_DIRNAME / APP_DEFAULTS_FILENAME
    )


def load_app_defaults(file_path: Path | str) -> Dict[str, Any]:
    """Load saved app defaults; {} when missing or unreadable."""
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    params = data.get("parameters") if isinstance(data, dict) else None
    if not isinstance(params, dict):
        return {}
    return {k: v for k, v in params.items() if k not in _EXCLUDED_KEYS}


def save_app_defaults(file_path: Path | str, parameters: Mapping[str, Any]) -> bool:
    payload = {
        "version": APP_DEFAULTS_FORMAT_VERSION,
        "parameters": {k: v for k, v in dict(parameters).items() if k not in _EXCLUDED_KEYS},
    }
    target = Path(file_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".app_defaults_", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.remove(tmp_name)
            except OSError:
                pass
            raise
    except OSError as exc:
        print(f"[WARN] Could not save app defaults: {exc}")
        return False
    return True


def clear_app_defaults(file_path: Path | str) -> bool:
    """Remove the saved app defaults file (factory defaults are used again)."""
    try:
        Path(file_path).unlink()
    except FileNotFoundError:
        return True
    except OSError as exc:
        print(f"[WARN] Could not remove app defaults: {exc}")
        return False
    return True


def _mapping_data(value: Any) -> Dict[str, Any]:
    data = getattr(value, "data", value)
    return data if isinstance(data, dict) else {}


def remember_factory_defaults(main_window: Any) -> Dict[str, Any]:
    """Snapshot the factory defaults once, before any app defaults are applied."""
    factory = getattr(main_window, "_factory_default_parameters", None)
    if isinstance(factory, dict):
        return factory
    factory = copy.deepcopy(_mapping_data(getattr(main_window, "default_parameters", {})))
    widget_defaults: Dict[str, Any] = {}
    for name, widget in (getattr(main_window, "parameter_widgets", None) or {}).items():
        if hasattr(widget, "default_value"):
            widget_defaults[name] = widget.default_value
    main_window._factory_default_parameters = factory
    main_window._factory_widget_default_values = widget_defaults
    return factory


def _apply_widget_default_values(main_window: Any, values: Mapping[str, Any]) -> None:
    widgets = getattr(main_window, "parameter_widgets", None) or {}
    for name, value in values.items():
        widget = widgets.get(name)
        if widget is None or not hasattr(widget, "default_value"):
            continue
        if callable(getattr(widget, "default_value", None)):
            continue
        widget.default_value = value


def apply_app_defaults(main_window: Any, app_defaults: Mapping[str, Any]) -> None:
    """Overlay saved app defaults onto default_parameters and widget defaults."""
    factory = remember_factory_defaults(main_window)
    target = _mapping_data(getattr(main_window, "default_parameters", None))
    for key, value in app_defaults.items():
        if key in factory:
            target[key] = copy.deepcopy(value)
    _apply_widget_default_values(
        main_window, {k: v for k, v in app_defaults.items() if k in factory}
    )


def restore_factory_defaults_in_memory(main_window: Any) -> None:
    factory = remember_factory_defaults(main_window)
    target = _mapping_data(getattr(main_window, "default_parameters", None))
    for key, value in factory.items():
        target[key] = copy.deepcopy(value)
    widget_defaults = getattr(main_window, "_factory_widget_default_values", {}) or {}
    widgets = getattr(main_window, "parameter_widgets", None) or {}
    for name, value in widget_defaults.items():
        widget = widgets.get(name)
        if widget is not None and hasattr(widget, "default_value"):
            widget.default_value = value


def load_and_apply_saved_app_defaults(main_window: Any) -> bool:
    """Startup: remember factory defaults, then apply saved app defaults if any."""
    remember_factory_defaults(main_window)
    root = getattr(main_window, "project_root_path", None)
    if not root:
        return False
    saved = load_app_defaults(get_app_defaults_path(root))
    if not saved:
        return False
    apply_app_defaults(main_window, saved)
    # The widgets were built with factory values; show the app defaults while
    # no target face is selected yet.
    current = getattr(main_window, "current_widget_parameters", None)
    current_data = _mapping_data(current) if current is not None else None
    if isinstance(current_data, dict) and not getattr(main_window, "parameters", None):
        defaults = _mapping_data(main_window.default_parameters)
        current_data.update(copy.deepcopy(defaults))
        try:
            from app.ui.widgets.actions import common_actions

            common_actions.set_widgets_values_using_face_id_parameters(main_window, None)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[WARN] Could not show app defaults at startup: {exc}")
    print(f"[INFO] Loaded saved app defaults ({len(saved)} settings).")
    return True
