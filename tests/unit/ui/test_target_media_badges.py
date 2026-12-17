"""Unit tests for target media card HD/SD + 'Swp' badges and video-only filtering."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from app.helpers.miscellaneous import MediaMetadata
from app.helpers import processed_videos
from app.processors.video_processor import VideoProcessor
from app.ui.widgets import widget_components
from app.ui.widgets.actions import list_view_actions


@pytest.fixture
def qt_app():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_main_window(tmp_path):
    mw = SimpleNamespace()
    mw.project_root_path = tmp_path
    mw.target_videos = {}
    mw.targetVideosList = QtWidgets.QListWidget()
    return mw


def test_video_card_shows_compact_hd_sd_and_swp_badges_without_overlap(qt_app, tmp_path):
    mw = _make_main_window(tmp_path)
    card = widget_components.TargetMediaCardButton(
        str(tmp_path / "clip.mp4"), "video", "vid-1", main_window=mw
    )
    card.setFixedSize(QtCore.QSize(85, 85))
    card.apply_quality_badge(MediaMetadata(width=1920, height=1080))
    card.set_processed_badge(True)

    assert not card.quality_badge.isHidden()
    assert card.quality_badge.text() == "HD"
    assert not card.processed_badge.isHidden()
    assert card.processed_badge.text() == "Swp"

    # Compact sizing: strictly smaller than the old 8pt badge (30x15)
    assert card.quality_badge.width() < 28
    assert card.quality_badge.height() <= 13
    assert card.processed_badge.height() <= 13

    # Top-left Swp and top-right HD must not overlap on an 85px card
    swp_rect = card.processed_badge.geometry()
    hd_rect = card.quality_badge.geometry()
    assert not swp_rect.intersects(hd_rect)
    assert swp_rect.right() < hd_rect.left()

    # SD badge also renders compactly
    card.apply_quality_badge(MediaMetadata(width=464, height=688))
    assert card.quality_badge.text() == "SD"
    assert card.quality_badge.width() < 28


def test_image_and_webcam_cards_never_show_hd_sd_or_swp_badges(qt_app, tmp_path):
    mw = _make_main_window(tmp_path)

    img_card = widget_components.TargetMediaCardButton(
        str(tmp_path / "photo.png"), "image", "img-1", main_window=mw
    )
    img_card.setFixedSize(QtCore.QSize(85, 85))
    img_card.apply_quality_badge(MediaMetadata(width=1920, height=1080))
    img_card.set_quality_badge("HD")
    img_card.set_processed_badge(True)

    assert img_card.quality_badge.isHidden()
    assert img_card.processed_badge.isHidden()

    cam_card = widget_components.TargetMediaCardButton(
        "Webcam 0", "webcam", "cam-1", is_webcam=True, webcam_index=0, main_window=mw
    )
    cam_card.setFixedSize(QtCore.QSize(85, 85))
    cam_card.apply_quality_badge(MediaMetadata(width=1280, height=720))
    cam_card.set_processed_badge(True)

    assert cam_card.quality_badge.isHidden()
    assert cam_card.processed_badge.isHidden()


def test_add_thumbnail_and_live_mark_unmark_sync(qt_app, tmp_path):
    mw = _make_main_window(tmp_path)
    video_path = str(tmp_path / "already_done.mp4")
    image_path = str(tmp_path / "still.png")
    store = processed_videos.get_processed_videos_path(tmp_path)
    processed_videos.mark_video_processed(store, video_path)

    thumb = QtGui.QImage(64, 64, QtGui.QImage.Format.Format_RGB32)
    thumb.fill(QtGui.QColor("gray"))

    list_view_actions.add_media_thumbnail_button(
        mw,
        widget_components.TargetMediaCardButton,
        mw.targetVideosList,
        mw.target_videos,
        thumb,
        media_path=video_path,
        file_type="video",
        media_id="vid-done",
        metadata=MediaMetadata(width=1280, height=720),
    )
    list_view_actions.add_media_thumbnail_button(
        mw,
        widget_components.TargetMediaCardButton,
        mw.targetVideosList,
        mw.target_videos,
        thumb,
        media_path=image_path,
        file_type="image",
        media_id="img-1",
        metadata=MediaMetadata(width=1920, height=1080),
    )

    vid_card = mw.target_videos["vid-done"]
    img_card = mw.target_videos["img-1"]

    assert not vid_card.quality_badge.isHidden()
    assert not vid_card.processed_badge.isHidden()
    assert vid_card.processed_badge.text() == "Swp"
    assert img_card.quality_badge.isHidden()
    assert img_card.processed_badge.isHidden()

    # Live unmark + re-mark updates card immediately without reload
    assert list_view_actions.unmark_target_video_processed(mw, video_path) is True
    assert vid_card.processed_badge.isHidden()

    assert list_view_actions.mark_target_video_processed(mw, video_path) is True
    assert not vid_card.processed_badge.isHidden()
    assert vid_card.processed_badge.text() == "Swp"


def test_video_processor_clean_completion_hook_marks_and_updates_card(qt_app, tmp_path):
    mw = _make_main_window(tmp_path)
    src_video = str(tmp_path / "target.mp4")
    card = widget_components.TargetMediaCardButton(
        src_video, "video", "vid-target", main_window=mw
    )
    mw.target_videos["vid-target"] = card
    assert card.processed_badge.isHidden()

    vp = VideoProcessor.__new__(VideoProcessor)
    vp.main_window = mw
    vp.media_path = src_video
    vp.file_type = "video"

    # Empty or missing output must NOT mark processed
    empty_out = tmp_path / "empty.mp4"
    empty_out.write_bytes(b"")
    assert vp._mark_target_video_processed_if_clean(str(empty_out)) is False
    assert card.processed_badge.isHidden()

    # Incomplete output (read-error abort) must NOT mark processed
    good_out = tmp_path / "output.mp4"
    good_out.write_bytes(b"fake-mp4-data")
    assert vp._mark_target_video_processed_if_clean(str(good_out), is_incomplete=True) is False
    assert card.processed_badge.isHidden()

    # Clean completion marks processed, persists to app folder, and updates card immediately
    assert vp._mark_target_video_processed_if_clean(str(good_out), is_incomplete=False) is True
    assert not card.processed_badge.isHidden()
    assert card.processed_badge.text() == "Swp"
    store = processed_videos.get_processed_videos_path(tmp_path)
    assert store.is_file()
    assert processed_videos.is_video_processed(store, src_video) is True


def test_context_menu_processed_toggle_only_on_videos(qt_app, tmp_path):
    mw = _make_main_window(tmp_path)
    vid_card = widget_components.TargetMediaCardButton(
        str(tmp_path / "clip.mp4"), "video", "v1", main_window=mw
    )
    vid_card.create_context_menu()
    assert vid_card.toggle_processed_action is not None
    assert "Swp" in vid_card.toggle_processed_action.text()

    vid_card.set_processed_badge(True)
    vid_card.create_context_menu()
    assert vid_card.toggle_processed_action is not None
    assert "Clear" in vid_card.toggle_processed_action.text()

    img_card = widget_components.TargetMediaCardButton(
        str(tmp_path / "pic.png"), "image", "i1", main_window=mw
    )
    img_card.create_context_menu()
    assert img_card.toggle_processed_action is None
