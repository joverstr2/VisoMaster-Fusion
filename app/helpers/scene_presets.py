"""
Scene preset buttons: built-in defaults and portable storage.

Six scene buttons live on the existing Presets tab and reuse the existing
Presets storage conventions: data is written inside the VisoMaster Fusion app
folder (project_root_path), in presets/scene_buttons/scene_buttons.json.
presets/ is the same app-folder directory the existing presets/*.json files
use; the scene_buttons subfolder keeps the file out of the Presets list
(which lists presets/*.json). Nothing is written to C:, %APPDATA% or the
user home.

Each button stores a full face-parameter snapshot, the same flat
{parameter_name: value} structure that presets/<name>.json uses, so the
values load exactly like an existing preset.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

SCENE_BUTTONS_DIRNAME = "scene_buttons"
SCENE_BUTTONS_FILENAME = "scene_buttons.json"
SCENE_BUTTONS_FORMAT_VERSION = 1

# (scene_id, button label). Exactly these six scenes.
SCENE_BUTTONS: Tuple[Tuple[str, str], ...] = (
    ("facing_forward", "Facing forward"),
    ("side_profile", "Side profile / sideways head turns"),
    ("mouth_covered", "Oral or mouth covered"),
    ("hair_or_hands", "Hair or hands across the face"),
    ("fast_motion_blur", "Fast motion or blur"),
    ("close_up", "Close-up"),
)
SCENE_IDS: Tuple[str, ...] = tuple(scene_id for scene_id, _ in SCENE_BUTTONS)
SCENE_LABELS: Dict[str, str] = dict(SCENE_BUTTONS)

# Scene-specific overrides applied on top of VisoMaster's own default face
# parameters. Every key is a real face parameter defined in the layout data.
SCENE_OVERRIDES: Dict[str, Dict[str, Any]] = {
    # Neutral starting point: VisoMaster's standard defaults.
    "facing_forward": {},
    # Fade the far side of a turned head to hide profile distortions.
    "side_profile": {
        "ProfileAngleMaskEnableToggle": True,
    },
    # Let covering objects show, and bring back more of the original mouth.
    "mouth_covered": {
        "OccluderEnableToggle": True,
        "RestoreMouthEnableToggle": True,
        "RestoreMouthBlendAmountSlider": 20,
    },
    # Occlusion masks plus hair protection so hair/hands stay in front.
    "hair_or_hands": {
        "OccluderEnableToggle": True,
        "DFLXSegEnableToggle": True,
        "HairMattingEnableToggle": True,
        "FaceParserEnableToggle": True,
        "HairParserSlider": 5,
    },
    # Restore detail lost to motion blur.
    "fast_motion_blur": {
        "FaceRestorerEnableToggle": True,
        "FaceRestorerBlendSlider": 80,
    },
    # Large faces: higher swapper resolution and a moderate restore.
    "close_up": {
        "SwapperResSelection": "256",
        "FaceRestorerEnableToggle": True,
        "FaceRestorerBlendSlider": 70,
    },
}

_LAYOUT_FILES = (
    "swapper_layout_data.py",
    "common_layout_data.py",
    "face_editor_layout_data.py",
    "denoiser_layout_data.py",
)


def get_scene_buttons_path(project_root_path: Path | str) -> Path:
    """Return <app folder>/presets/scene_buttons/scene_buttons.json."""
    return (
        Path(project_root_path)
        / "presets"
        / SCENE_BUTTONS_DIRNAME
        / SCENE_BUTTONS_FILENAME
    )


def _coerce_default(name: str, value: Any) -> Any:
    """Match the runtime types layout_actions registers for defaults."""
    if isinstance(value, bool):
        return value
    if name.endswith("DecimalSlider"):
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    if name.endswith("Slider"):
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    return value


def load_layout_face_defaults(
    widgets_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Read VisoMaster's default face parameters from the layout data files.

    Parsed with ast so no UI modules are imported. Returns {} if the files
    cannot be read.
    """
    base = (
        Path(widgets_dir)
        if widgets_dir
        else Path(__file__).resolve().parent.parent / "ui" / "widgets"
    )
    defaults: Dict[str, Any] = {}

    def walk(node: ast.AST) -> None:
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and isinstance(value, ast.Dict)
                ):
                    for sub_key, sub_value in zip(value.keys, value.values):
                        if (
                            isinstance(sub_key, ast.Constant)
                            and sub_key.value == "default"
                        ):
                            try:
                                raw = ast.literal_eval(sub_value)
                            except (ValueError, SyntaxError):
                                continue
                            defaults.setdefault(
                                key.value, _coerce_default(key.value, raw)
                            )
                walk(value)
        elif isinstance(node, (ast.List, ast.Tuple)):
            for item in node.elts:
                walk(item)

    for filename in _LAYOUT_FILES:
        try:
            tree = ast.parse((base / filename).read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        for stmt in tree.body:
            if (
                isinstance(stmt, (ast.Assign, ast.AnnAssign))
                and stmt.value is not None
            ):
                walk(stmt.value)
    return defaults


def builtin_scene_defaults(
    base_defaults: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return {scene_id: full parameter snapshot} for the built-in defaults."""
    base = dict(base_defaults) if base_defaults else load_layout_face_defaults()
    result: Dict[str, Dict[str, Any]] = {}
    for scene_id in SCENE_IDS:
        params = copy.deepcopy(base)
        params.update(copy.deepcopy(SCENE_OVERRIDES.get(scene_id, {})))
        result[scene_id] = params
    return result


def _read_file(file_path: Path | str) -> Dict[str, Any]:
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_section(data: Mapping[str, Any], section: str) -> Dict[str, Dict[str, Any]]:
    entries = data.get(section) if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        return {}
    result: Dict[str, Dict[str, Any]] = {}
    for scene_id, entry in entries.items():
        if scene_id not in SCENE_IDS or not isinstance(entry, dict):
            continue
        params = entry.get("parameters", entry)
        if isinstance(params, dict):
            result[scene_id] = dict(params)
    return result


def _write_buttons(
    file_path: Path | str,
    saved: Mapping[str, Mapping[str, Any]],
    my_defaults: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> bool:
    # Keep the personal "my default" snapshots unless new ones are given.
    if my_defaults is None:
        my_defaults = load_scene_my_defaults(file_path)
    payload: Dict[str, Any] = {
        "version": SCENE_BUTTONS_FORMAT_VERSION,
        "buttons": {
            sid: {"label": SCENE_LABELS[sid], "parameters": dict(saved[sid])}
            for sid in SCENE_IDS
            if sid in saved
        },
    }
    if my_defaults:
        payload["my_defaults"] = {
            sid: {"label": SCENE_LABELS[sid], "parameters": dict(my_defaults[sid])}
            for sid in SCENE_IDS
            if sid in my_defaults
        }
    target = Path(file_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".scene_buttons_", suffix=".tmp", dir=str(target.parent)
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
        print(f"[WARN] Could not save scene button settings: {exc}")
        return False
    return True


def load_saved_scene_buttons(file_path: Path | str) -> Dict[str, Dict[str, Any]]:
    """Load user-saved button snapshots {scene_id: parameters}; never raises."""
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    buttons = data.get("buttons") if isinstance(data, dict) else None
    if not isinstance(buttons, dict):
        return {}
    saved: Dict[str, Dict[str, Any]] = {}
    for scene_id, entry in buttons.items():
        if scene_id not in SCENE_IDS or not isinstance(entry, dict):
            continue
        params = entry.get("parameters", entry)
        if isinstance(params, dict):
            saved[scene_id] = dict(params)
    return saved


def save_scene_button(
    file_path: Path | str, scene_id: str, parameters: Mapping[str, Any]
) -> bool:
    """Persist parameters for one button (other buttons preserved)."""
    if scene_id not in SCENE_IDS:
        return False
    saved = load_saved_scene_buttons(file_path)
    cleaned = dict(parameters)
    cleaned.pop("InputFolder", None)
    cleaned.pop("OutputFolder", None)
    saved[scene_id] = cleaned
    return _write_buttons(file_path, saved)


def load_scene_my_defaults(file_path: Path | str) -> Dict[str, Dict[str, Any]]:
    """Load personal "my default" snapshots {scene_id: parameters}; never raises."""
    return _read_section(_read_file(file_path), "my_defaults")


def has_scene_my_default(file_path: Path | str, scene_id: str) -> bool:
    return scene_id in load_scene_my_defaults(file_path)


def _clean(parameters: Mapping[str, Any]) -> Dict[str, Any]:
    cleaned = dict(parameters)
    cleaned.pop("InputFolder", None)
    cleaned.pop("OutputFolder", None)
    return cleaned


def set_scene_my_default(
    file_path: Path | str, scene_id: str, parameters: Mapping[str, Any]
) -> bool:
    """Store parameters as the button's personal default ("Set as my default")."""
    if scene_id not in SCENE_IDS:
        return False
    my_defaults = load_scene_my_defaults(file_path)
    my_defaults[scene_id] = _clean(parameters)
    return _write_buttons(file_path, load_saved_scene_buttons(file_path), my_defaults)


def reset_scene_button(file_path: Path | str, scene_id: str) -> bool:
    """Reset a button: back to its personal default if one was set, else built-in.

    With a personal default, the button's settings become that default. Without
    one, the saved tweaks are forgotten so the built-in defaults are used.
    """
    if scene_id not in SCENE_IDS:
        return False
    saved = load_saved_scene_buttons(file_path)
    my_defaults = load_scene_my_defaults(file_path)
    if scene_id in my_defaults:
        saved[scene_id] = _clean(my_defaults[scene_id])
        return _write_buttons(file_path, saved, my_defaults)
    if scene_id not in saved:
        return True
    saved.pop(scene_id, None)
    return _write_buttons(file_path, saved, my_defaults)


def restore_scene_builtin_defaults(file_path: Path | str, scene_id: str) -> bool:
    """Forget a button's saved tweaks and its personal default (built-in again)."""
    if scene_id not in SCENE_IDS:
        return False
    saved = load_saved_scene_buttons(file_path)
    my_defaults = load_scene_my_defaults(file_path)
    saved.pop(scene_id, None)
    my_defaults.pop(scene_id, None)
    return _write_buttons(file_path, saved, my_defaults)


def resolve_scene_parameters(
    file_path: Path | str,
    scene_id: str,
    base_defaults: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return the button's current settings.

    Order: saved snapshot, else personal "my default", else built-in defaults.
    """
    saved = load_saved_scene_buttons(file_path)
    if scene_id in saved:
        return copy.deepcopy(saved[scene_id])
    my_defaults = load_scene_my_defaults(file_path)
    if scene_id in my_defaults:
        return copy.deepcopy(my_defaults[scene_id])
    return builtin_scene_defaults(base_defaults).get(scene_id, {})


def scene_ids_and_labels() -> List[Tuple[str, str]]:
    return list(SCENE_BUTTONS)
