"""Unit tests for the six scene preset buttons on the Presets tab."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PySide6 import QtWidgets

from app.helpers import scene_presets
from app.helpers.miscellaneous import ParametersDict
from app.ui.widgets.actions import scene_preset_actions as spa

EXPECTED_LABELS = [
    "Facing forward",
    "Side profile / sideways head turns",
    "Oral or mouth covered",
    "Hair or hands across the face",
    "Fast motion or blur",
    "Close-up",
]


@pytest.fixture
def qt_app():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_main_window(qt_app, tmp_path, with_face=True):
    mw = SimpleNamespace()
    mw.project_root_path = tmp_path
    mw.preset_tab = QtWidgets.QWidget()
    mw.presetsWidgetsLayout_1 = QtWidgets.QVBoxLayout(mw.preset_tab)
    mw.presetsWidgetsLayout_1.addWidget(QtWidgets.QLabel("Presets"))
    defaults = scene_presets.load_layout_face_defaults()
    mw.default_parameters = ParametersDict(dict(defaults), defaults)
    face_params = dict(defaults)
    face_params["BorderTopSlider"] = 33
    mw.parameters = {"face-1": ParametersDict(face_params, defaults)} if with_face else {}
    mw.selected_target_face_id = "face-1" if with_face else None
    spa.setup_scene_preset_buttons(mw)
    return mw


@pytest.fixture
def patched_ui():
    with patch.object(
        spa.common_widget_actions, "set_widgets_values_using_face_id_parameters"
    ) as set_widgets, patch.object(
        spa.common_widget_actions, "refresh_frame"
    ) as refresh, patch.object(
        spa.common_widget_actions, "create_and_show_toast_message"
    ) as toast:
        yield SimpleNamespace(set_widgets=set_widgets, refresh=refresh, toast=toast)


def test_six_scene_buttons_present_and_excluded_scenes_absent(qt_app, tmp_path):
    mw = _make_main_window(qt_app, tmp_path)
    labels = [b.text() for b in mw.scene_preset_buttons.values()]
    assert labels == EXPECTED_LABELS
    assert len(mw.scene_preset_buttons) == 6
    all_text = " ".join(
        w.text().lower() for w in mw.preset_tab.findChildren(QtWidgets.QPushButton)
    )
    for excluded in ("small", "distant", "low light", "low-light"):
        assert excluded not in all_text
    # Added to the existing Presets tab layout, above the presets list area.
    assert mw.presetsWidgetsLayout_1.indexOf(mw.scenePresetButtonsWidget) == 1


def test_each_button_has_builtin_defaults_with_real_parameter_keys():
    base = scene_presets.load_layout_face_defaults()
    defaults = scene_presets.builtin_scene_defaults()
    assert set(defaults) == set(scene_presets.SCENE_IDS)
    for scene_id, params in defaults.items():
        assert params, scene_id
        assert set(params) <= set(base), scene_id
    assert defaults["side_profile"]["ProfileAngleMaskEnableToggle"] is True
    assert defaults["mouth_covered"]["RestoreMouthEnableToggle"] is True
    assert defaults["hair_or_hands"]["HairMattingEnableToggle"] is True
    assert defaults["fast_motion_blur"]["FaceRestorerEnableToggle"] is True
    assert defaults["close_up"]["SwapperResSelection"] == "256"
    assert defaults["facing_forward"] == base


def test_click_applies_button_settings_to_selected_face(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    mw.scene_preset_buttons["side_profile"].click()
    face = mw.parameters["face-1"]
    assert face["ProfileAngleMaskEnableToggle"] is True
    # Applying uses the button snapshot, like an existing preset.
    assert face["BorderTopSlider"] == 10
    patched_ui.set_widgets.assert_called_with(mw, "face-1")
    assert mw.scene_preset_last_applied == "side_profile"
    assert mw.scenePresetSaveButton.isEnabled()


def test_explicit_save_writes_current_settings_and_persists_in_app_folder(
    qt_app, tmp_path, patched_ui
):
    mw = _make_main_window(qt_app, tmp_path)
    spa.apply_scene_button(mw, "close_up")
    mw.parameters["face-1"]["FaceRestorerBlendSlider"] = 42
    mw.scenePresetSaveButton.click()

    store = scene_presets.get_scene_buttons_path(tmp_path)
    assert store == tmp_path / "presets" / "scene_buttons" / "scene_buttons.json"
    assert store.is_file()
    saved = scene_presets.load_saved_scene_buttons(store)
    assert saved["close_up"]["FaceRestorerBlendSlider"] == 42

    # Next click on that button applies the saved tweaks.
    mw.parameters["face-1"]["FaceRestorerBlendSlider"] = 100
    mw.scene_preset_buttons["close_up"].click()
    assert mw.parameters["face-1"]["FaceRestorerBlendSlider"] == 42

    # Reset returns to built-in defaults.
    assert spa.reset_scene_button_to_defaults(mw, "close_up")
    mw.scene_preset_buttons["close_up"].click()
    assert mw.parameters["face-1"]["FaceRestorerBlendSlider"] == 70


def test_right_click_save_targets_that_button(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    mw.parameters["face-1"]["BorderTopSlider"] = 21
    assert spa.save_current_settings_to_scene_button(mw, "hair_or_hands")
    saved = scene_presets.load_saved_scene_buttons(
        scene_presets.get_scene_buttons_path(tmp_path)
    )
    assert list(saved) == ["hair_or_hands"]
    assert saved["hair_or_hands"]["BorderTopSlider"] == 21


def test_slider_changes_alone_do_not_overwrite_button(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    spa.apply_scene_button(mw, "mouth_covered")
    spa.save_current_settings_to_scene_button(mw, "mouth_covered")
    store = scene_presets.get_scene_buttons_path(tmp_path)
    before = store.read_bytes()

    # Simulate slider moves on the selected face.
    mw.parameters["face-1"]["RestoreMouthBlendAmountSlider"] = 90
    mw.parameters["face-1"]["BorderTopSlider"] = 5
    QtWidgets.QApplication.processEvents()

    assert store.read_bytes() == before
    assert scene_presets.load_saved_scene_buttons(store)["mouth_covered"][
        "RestoreMouthBlendAmountSlider"
    ] == 20


def test_no_selected_face_is_harmless(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path, with_face=False)
    mw.scene_preset_buttons["facing_forward"].click()
    assert mw.parameters == {}
    assert not spa.save_current_settings_to_scene_button(mw, "facing_forward")
    assert not scene_presets.get_scene_buttons_path(tmp_path).exists()
    patched_ui.set_widgets.assert_not_called()


def test_storage_path_is_inside_app_folder(tmp_path):
    path = scene_presets.get_scene_buttons_path(tmp_path / "VisoMaster-Fusion")
    assert path.is_relative_to(tmp_path / "VisoMaster-Fusion")
    assert "AppData" not in str(path)
