# Testing

[한국어](TESTING.ko.md) · [Usage](README.md)

Run from `character-kit/`.

```sh
python -m pip install numpy
python -m unittest discover -s character_kit/tests -q
```

For actual Blender integration, run each of the following scripts with an installed Blender 5.3.1 using:

```sh
blender --background --factory-startup --python-exit-code 1 --python character_kit/tests/blender_wizard_smoke.py
```

Repeat for `blender_smoke.py`, `blender_face_smoke.py`, `blender_volume_smoke.py`, `blender_smoothing_smoke.py`, `blender_release_smoke.py`, and `blender_failure_smoke.py`. On Windows, the included `character_kit/RUN_BLENDER_TESTS.bat` runs these seven checks.

`blender_gui_smoke.py` needs a graphical Blender session; model-dependent smoke scripts need separately obtained compatible test assets (not bundled). Tests do not establish artistic quality, complete collision avoidance, or compatibility with every system.

Generated logs, test models and binaries are not tracked.
