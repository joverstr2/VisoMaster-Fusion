"""
Scene preset buttons on the existing Presets tab.

- Left-click a scene button: apply that button's settings (saved tweaks, or the
  built-in scene defaults) to the currently selected target face, the same way
  an existing preset is applied.
- Right-click a scene button: "Save current settings here" (explicit save of
  the selected face's current settings to that button) or "Reset to built-in
  defaults".
- "Save current settings to last scene button": explicit save to the button
  that was clicked last.

Slider / setting changes never write to a button; only the explicit save does.
Button data lives in <app folder>/presets/scene_buttons/scene_buttons.json.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Dict, Optional

from PySide6 import QtCore, QtWidgets

from app.helpers import scene_presets
from app.helpers.miscellaneous import ParametersDict, copy_mapping_data
from app.ui.widgets.actions import common_actions as common_widget_actions

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


def get_scene_buttons_file(main_window: "MainWindow"):
    root = getattr(main_window, "project_root_path", None)
    if not root:
        return None
    return scene_presets.get_scene_buttons_path(root)


def _base_defaults(main_window: "MainWindow") -> Dict[str, Any]:
    defaults = getattr(main_window, "default_parameters", None)
    try:
        data = copy_mapping_data(defaults) if defaults else {}
    except Exception:
        data = {}
    return dict(data) if data else scene_presets.load_layout_face_defaults()


def _selected_face_id(main_window: "MainWindow"):
    face_id = getattr(main_window, "selected_target_face_id", None)
    parameters = getattr(main_window, "parameters", None)
    if not face_id or not isinstance(parameters, dict) or face_id not in parameters:
        return None
    return face_id


def _status(main_window: "MainWindow", title: str, message: str, warning=False) -> None:
    print(f"[INFO] {title}: {message}")
    try:
        common_widget_actions.create_and_show_toast_message(
            main_window, title, message, style_type="warning" if warning else "information"
        )
    except Exception:
        pass
    try:
        bar = main_window.statusBar()
        if bar is not None:
            bar.showMessage(f"{title}: {message}", 4000)
    except Exception:
        pass


def _refresh_button_tooltips(main_window: "MainWindow") -> None:
    buttons = getattr(main_window, "scene_preset_buttons", None) or {}
    file_path = get_scene_buttons_file(main_window)
    saved = scene_presets.load_saved_scene_buttons(file_path) if file_path else {}
    for scene_id, button in buttons.items():
        state = "your saved settings" if scene_id in saved else "built-in defaults"
        button.setToolTip(
            f"Click: apply '{scene_presets.SCENE_LABELS[scene_id]}' ({state}) to the selected face.\n"
            "Right-click: Save current settings here / Reset to built-in defaults."
        )


def apply_scene_button(main_window: "MainWindow", scene_id: str) -> bool:
    """Apply a scene button's settings to the currently selected face."""
    if scene_id not in scene_presets.SCENE_IDS:
        return False
    label = scene_presets.SCENE_LABELS[scene_id]
    face_id = _selected_face_id(main_window)
    if face_id is None:
        _status(
            main_window,
            "No Face Selected",
            f"Select a target face before using the '{label}' scene button.",
            warning=True,
        )
        return False

    file_path = get_scene_buttons_file(main_window)
    scene_params = scene_presets.resolve_scene_parameters(
        file_path or "", scene_id, _base_defaults(main_window)
    )
    if not scene_params:
        _status(main_window, "Scene Button", f"No settings found for '{label}'.", warning=True)
        return False

    current_params = main_window.parameters[face_id]
    new_params = dict(scene_params)
    # Same as existing presets: keep the input/output folder paths.
    for folder_key in ("InputFolder", "OutputFolder"):
        try:
            folder = current_params.get(folder_key)
        except Exception:
            folder = None
        if folder:
            new_params[folder_key] = folder

    main_window.parameters[face_id] = ParametersDict(
        new_params, main_window.default_parameters.data
    )
    common_widget_actions.set_widgets_values_using_face_id_parameters(main_window, face_id)
    common_widget_actions.refresh_frame(main_window)

    main_window.scene_preset_last_applied = scene_id
    _update_save_button(main_window)
    _status(main_window, "Scene Applied", f"Applied '{label}' to the selected face.")
    return True


def save_current_settings_to_scene_button(
    main_window: "MainWindow", scene_id: Optional[str] = None
) -> bool:
    """Explicitly save the selected face's current settings to a scene button."""
    if scene_id is None:
        scene_id = getattr(main_window, "scene_preset_last_applied", None)
    if not scene_id or scene_id not in scene_presets.SCENE_IDS:
        _status(
            main_window,
            "No Scene Button",
            "Click a scene button first, or right-click a scene button and choose 'Save current settings here'.",
            warning=True,
        )
        return False
    label = scene_presets.SCENE_LABELS[scene_id]
    face_id = _selected_face_id(main_window)
    if face_id is None:
        _status(
            main_window,
            "No Face Selected",
            f"Select a target face before saving settings to '{label}'.",
            warning=True,
        )
        return False
    file_path = get_scene_buttons_file(main_window)
    if file_path is None:
        return False
    params = copy_mapping_data(main_window.parameters[face_id])
    if not scene_presets.save_scene_button(file_path, scene_id, params):
        _status(main_window, "Scene Button", f"Could not save settings to '{label}'.", warning=True)
        return False
    main_window.scene_preset_last_applied = scene_id
    _update_save_button(main_window)
    _refresh_button_tooltips(main_window)
    _status(main_window, "Scene Button Saved", f"Saved current settings to '{label}'.")
    return True


def reset_scene_button_to_defaults(main_window: "MainWindow", scene_id: str) -> bool:
    """Forget a button's saved tweaks (built-in defaults are used again)."""
    if scene_id not in scene_presets.SCENE_IDS:
        return False
    file_path = get_scene_buttons_file(main_window)
    if file_path is None:
        return False
    ok = scene_presets.reset_scene_button(file_path, scene_id)
    _refresh_button_tooltips(main_window)
    label = scene_presets.SCENE_LABELS[scene_id]
    if ok:
        _status(main_window, "Scene Button Reset", f"'{label}' uses its built-in defaults again.")
    return ok


def _update_save_button(main_window: "MainWindow") -> None:
    button = getattr(main_window, "scenePresetSaveButton", None)
    if button is None:
        return
    scene_id = getattr(main_window, "scene_preset_last_applied", None)
    if scene_id in scene_presets.SCENE_LABELS:
        button.setText(
            f"Save current settings to '{scene_presets.SCENE_LABELS[scene_id]}'"
        )
        button.setEnabled(True)
    else:
        button.setText("Save current settings to last scene button")
        button.setEnabled(False)


def _show_scene_button_menu(main_window: "MainWindow", scene_id: str, button, point) -> None:
    menu = QtWidgets.QMenu(button)
    save_action = menu.addAction("Save current settings here")
    reset_action = menu.addAction("Reset to built-in defaults")
    chosen = menu.exec(button.mapToGlobal(point))
    if chosen == save_action:
        save_current_settings_to_scene_button(main_window, scene_id)
    elif chosen == reset_action:
        reset_scene_button_to_defaults(main_window, scene_id)


def setup_scene_preset_buttons(main_window: "MainWindow") -> QtWidgets.QWidget:
    """Add the six scene buttons to the existing Presets tab."""
    container = QtWidgets.QWidget(main_window.preset_tab)
    container.setObjectName("scenePresetButtonsWidget")
    layout = QtWidgets.QVBoxLayout(container)
    layout.setContentsMargins(0, 6, 0, 6)
    layout.setSpacing(4)

    title = QtWidgets.QLabel("Scene Buttons", container)
    title.setToolTip(
        "Click a scene to apply it to the selected face. Right-click a scene to save your current settings to it."
    )
    layout.addWidget(title)

    grid = QtWidgets.QGridLayout()
    grid.setSpacing(4)
    buttons: Dict[str, QtWidgets.QPushButton] = {}
    for index, (scene_id, label) in enumerate(scene_presets.SCENE_BUTTONS):
        button = QtWidgets.QPushButton(label, container)
        button.setObjectName(f"scenePresetButton_{scene_id}")
        button.clicked.connect(partial(apply_scene_button, main_window, scene_id))
        button.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        button.customContextMenuRequested.connect(
            partial(_show_scene_button_menu, main_window, scene_id, button)
        )
        grid.addWidget(button, index // 2, index % 2)
        buttons[scene_id] = button
    layout.addLayout(grid)

    save_button = QtWidgets.QPushButton("Save current settings to last scene button", container)
    save_button.setObjectName("scenePresetSaveButton")
    save_button.setToolTip(
        "Save the selected face's current settings to the scene button you clicked last. Slider changes are never saved automatically."
    )
    save_button.clicked.connect(
        partial(save_current_settings_to_scene_button, main_window, None)
    )
    layout.addWidget(save_button)

    main_window.scene_preset_buttons = buttons
    main_window.scenePresetSaveButton = save_button
    main_window.scene_preset_last_applied = None
    main_window.scenePresetButtonsWidget = container
    _update_save_button(main_window)
    _refresh_button_tooltips(main_window)

    # Place the scene buttons above the existing presets list.
    main_window.presetsWidgetsLayout_1.insertWidget(1, container)
    return container
