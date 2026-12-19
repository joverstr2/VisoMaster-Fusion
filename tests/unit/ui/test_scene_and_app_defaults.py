"""Tests for scene-button personal defaults and app defaults."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PySide6 import QtWidgets

from app.helpers import app_defaults, scene_presets
from app.helpers.miscellaneous import ParametersDict
from app.ui.widgets.actions import common_actions, scene_preset_actions as spa


@pytest.fixture
def qt_app():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


class _FakeSlider:
    def __init__(self, default_value):
        self.default_value = default_value


def _make_main_window(qt_app, tmp_path):
    mw = SimpleNamespace()
    mw.project_root_path = tmp_path
    mw.preset_tab = QtWidgets.QWidget()
    mw.presetsWidgetsLayout_1 = QtWidgets.QVBoxLayout(mw.preset_tab)
    mw.presetsWidgetsLayout_1.addWidget(QtWidgets.QLabel("Presets"))
    defaults = scene_presets.load_layout_face_defaults()
    mw.default_parameters = ParametersDict(dict(defaults), defaults)
    mw.parameter_widgets = {
        "BorderTopSlider": _FakeSlider(defaults["BorderTopSlider"]),
        "FaceRestorerBlendSlider": _FakeSlider(defaults["FaceRestorerBlendSlider"]),
    }
    mw.current_widget_parameters = ParametersDict(
        dict(defaults), mw.default_parameters
    )
    mw.parameters = {"face-1": ParametersDict(dict(defaults), mw.default_parameters)}
    mw.target_faces = {"face-1": object()}
    mw.selected_target_face_id = "face-1"
    spa.setup_scene_preset_buttons(mw)
    return mw


@pytest.fixture
def patched_ui():
    with patch.object(
        spa.common_widget_actions, "set_widgets_values_using_face_id_parameters"
    ), patch.object(spa.common_widget_actions, "refresh_frame"), patch.object(
        spa.common_widget_actions, "create_and_show_toast_message"
    ):
        yield


def _scene_store(tmp_path):
    return scene_presets.get_scene_buttons_path(tmp_path)


# --- Scene button personal default -----------------------------------------


def test_set_as_my_default_saves_button_current_settings(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    # Save tweaks onto the button, then make them the personal default.
    mw.parameters["face-1"]["BorderTopSlider"] = 27
    spa.save_current_settings_to_scene_button(mw, "side_profile")
    assert spa.set_scene_button_as_my_default(mw, "side_profile")
    store = _scene_store(tmp_path)
    assert store == tmp_path / "presets" / "scene_buttons" / "scene_buttons.json"
    my_defaults = scene_presets.load_scene_my_defaults(store)
    assert my_defaults["side_profile"]["BorderTopSlider"] == 27
    assert scene_presets.has_scene_my_default(store, "side_profile")
    assert not scene_presets.has_scene_my_default(store, "close_up")


def test_reset_uses_my_default_when_set(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    mw.parameters["face-1"]["BorderTopSlider"] = 27
    spa.save_current_settings_to_scene_button(mw, "side_profile")
    spa.set_scene_button_as_my_default(mw, "side_profile")

    # Later tweaks saved to the button...
    mw.parameters["face-1"]["BorderTopSlider"] = 44
    spa.save_current_settings_to_scene_button(mw, "side_profile")
    mw.scene_preset_buttons["side_profile"].click()
    assert mw.parameters["face-1"]["BorderTopSlider"] == 44

    # ...and Reset goes back to "my default", not the built-in defaults.
    assert spa.reset_scene_button_to_defaults(mw, "side_profile")
    mw.scene_preset_buttons["side_profile"].click()
    assert mw.parameters["face-1"]["BorderTopSlider"] == 27


def test_reset_without_my_default_still_uses_builtin(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    mw.parameters["face-1"]["FaceRestorerBlendSlider"] = 12
    spa.save_current_settings_to_scene_button(mw, "close_up")
    spa.reset_scene_button_to_defaults(mw, "close_up")
    mw.scene_preset_buttons["close_up"].click()
    assert mw.parameters["face-1"]["FaceRestorerBlendSlider"] == 70


def test_restore_builtin_defaults_clears_my_default(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    mw.parameters["face-1"]["FaceRestorerBlendSlider"] = 33
    spa.save_current_settings_to_scene_button(mw, "close_up")
    spa.set_scene_button_as_my_default(mw, "close_up")
    assert spa.restore_scene_button_builtin_defaults(mw, "close_up")
    store = _scene_store(tmp_path)
    assert not scene_presets.has_scene_my_default(store, "close_up")
    mw.scene_preset_buttons["close_up"].click()
    assert mw.parameters["face-1"]["FaceRestorerBlendSlider"] == 70
    # Reset afterwards also stays on built-in.
    spa.reset_scene_button_to_defaults(mw, "close_up")
    mw.scene_preset_buttons["close_up"].click()
    assert mw.parameters["face-1"]["FaceRestorerBlendSlider"] == 70


def test_saving_button_keeps_my_defaults(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    spa.set_scene_button_as_my_default(mw, "close_up")
    spa.save_current_settings_to_scene_button(mw, "facing_forward")
    assert scene_presets.has_scene_my_default(_scene_store(tmp_path), "close_up")


def test_slider_changes_do_not_change_my_default(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    spa.set_scene_button_as_my_default(mw, "close_up")
    before = _scene_store(tmp_path).read_bytes()
    mw.parameters["face-1"]["FaceRestorerBlendSlider"] = 5
    QtWidgets.QApplication.processEvents()
    assert _scene_store(tmp_path).read_bytes() == before


# --- App defaults ------------------------------------------------------------


def test_app_defaults_saved_in_app_folder(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    mw.parameters["face-1"]["BorderTopSlider"] = 41
    mw.saveAppDefaultsButton.click()
    path = app_defaults.get_app_defaults_path(tmp_path)
    assert path == tmp_path / "presets" / "app_defaults" / "app_defaults.json"
    assert path.is_file()
    assert app_defaults.load_app_defaults(path)["BorderTopSlider"] == 41
    assert mw.default_parameters["BorderTopSlider"] == 41
    assert mw.parameter_widgets["BorderTopSlider"].default_value == 41


def test_new_face_and_reset_use_app_defaults(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    mw.parameters["face-1"]["BorderTopSlider"] = 41
    spa.save_current_settings_as_app_defaults(mw)

    # Reset Selected Face Parameters
    with patch.object(common_actions, "set_widgets_values_using_face_id_parameters"), patch.object(
        common_actions, "refresh_frame"
    ):
        mw.parameters["face-1"]["BorderTopSlider"] = 3
        try:
            common_actions.reset_selected_face_parameters(mw, "face-1")
        except Exception:
            pass
    assert mw.parameters["face-1"]["BorderTopSlider"] == 41

    # A new face with nothing selected starts from the app defaults.
    mw.selected_target_face_id = None
    mw.current_widget_parameters = ParametersDict({}, mw.default_parameters)
    common_actions.create_parameter_dict_for_face_id(mw, "face-2")
    assert mw.parameters["face-2"]["BorderTopSlider"] == 41


def test_factory_restore_brings_back_factory_defaults(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    factory_border = mw._factory_default_parameters["BorderTopSlider"]
    mw.parameters["face-1"]["BorderTopSlider"] = 41
    spa.save_current_settings_as_app_defaults(mw)
    mw.restoreFactoryDefaultsButton.click()
    assert not app_defaults.get_app_defaults_path(tmp_path).exists()
    assert mw.default_parameters["BorderTopSlider"] == factory_border
    assert mw.parameter_widgets["BorderTopSlider"].default_value == factory_border


def test_startup_loads_saved_app_defaults_and_no_file_changes_nothing(qt_app, tmp_path, patched_ui):
    mw = _make_main_window(qt_app, tmp_path)
    factory_border = mw._factory_default_parameters["BorderTopSlider"]
    # No saved app defaults: factory behaviour unchanged.
    assert mw.default_parameters["BorderTopSlider"] == factory_border

    mw.parameters["face-1"]["BorderTopSlider"] = 41
    spa.save_current_settings_as_app_defaults(mw)

    # Simulate a restart.
    mw2 = _make_main_window(qt_app, tmp_path)
    assert mw2.default_parameters["BorderTopSlider"] == 41
    assert mw2._factory_default_parameters["BorderTopSlider"] == factory_border
    # Built-in scene defaults stay based on factory defaults.
    assert spa._base_defaults(mw2)["BorderTopSlider"] == factory_border
