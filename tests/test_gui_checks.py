import hashlib
import sys

import pytest


def test_ui_compiler_writes_utf8(tmp_path):
    pytest.importorskip('PyQt6')
    from scripts import build_ui

    output = tmp_path / 'generated.py'
    build_ui.compile_ui(build_ui.UI_DIR / 'multi_setup.ui', output)
    assert output.read_bytes().decode('utf-8').startswith(
        '# DO NOT EDIT \u2014 generated from multi_setup.ui')


def test_ui_check_compares_text_across_line_endings(tmp_path, monkeypatch):
    pytest.importorskip('PyQt6')
    from scripts import build_ui

    ui_dir = tmp_path / 'ui'
    generated_dir = tmp_path / 'generated'
    ui_dir.mkdir()
    generated_dir.mkdir()
    (ui_dir / 'example.ui').write_text('source', encoding='utf-8')
    generated = generated_dir / 'ui_example.py'
    generated.write_bytes('# \u2014\nvalue = 1\n'.encode('utf-8').replace(b'\n', b'\r\n'))
    monkeypatch.setattr(build_ui, 'UI_DIR', ui_dir)
    monkeypatch.setattr(build_ui, 'GENERATED_DIR', generated_dir)
    monkeypatch.setattr(
        build_ui, 'compile_ui',
        lambda source, output: output.write_bytes('# \u2014\nvalue = 1\n'.encode('utf-8')))
    monkeypatch.setattr(sys, 'argv', ['build_ui.py', '--check'])

    assert build_ui.main() == 0
    generated.write_text('different', encoding='utf-8')
    assert build_ui.main() == 1


def test_screenshot_hash_is_portable_and_tracks_desktop_sources(tmp_path):
    pytest.importorskip('PyQt6')
    from scripts.generate_gui_screenshots import _source_hash

    upper = tmp_path / 'Z.py'
    lower = tmp_path / 'a.py'
    jupyter = tmp_path / 'JupyterGUI.py'
    upper.write_bytes(b'upper\r\n')
    lower.write_bytes(b'lower\n')
    jupyter.write_bytes(b'not a desktop screenshot')
    expected = hashlib.sha256(b'Z.pyupper\na.pylower\n').hexdigest()
    assert _source_hash(tmp_path) == expected

    upper.write_bytes(b'upper\n')
    jupyter.write_bytes(b'changed notebook frontend')
    assert _source_hash(tmp_path) == expected
    lower.write_bytes(b'changed\n')
    assert _source_hash(tmp_path) != expected
