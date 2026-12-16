# Testing

[한국어](TESTING.ko.md) · [Usage](README.md) · [Local v0.5.1 RC report](TEST_REPORT.txt)

Run from `character-kit/`.

```sh
python -m pip install numpy
python -m unittest discover -s character_kit/tests -q
```

Run the 22 self-contained integration and solver scripts using Blender 5.3.1:

```sh
for name in wizard_smoke smoothing_smoke smoke face_smoke volume_smoke release_smoke failure_smoke maintenance_smoke edit_recovery_smoke clean_copy_keys_smoke weight_seam_smoke a_pose_smoke performance_smoke eye_pivot_smoke body_chain_042_smoke final_solver_smoke solver_kernel_smoke dense_solver_smoke auto_detail_smoke contour_detail_smoke detail_link_smoke adaptive_engine_smoke; do
  blender --background --factory-startup --python-exit-code 1 --python "character_kit/tests/blender_$name.py" || exit 1
done
```

Windows: run `character_kit/RUN_BLENDER_TESTS.bat` from the repository source. The lightweight install ZIP intentionally excludes tests and the runner.

The native UI test `blender_gui_smoke.py` requires a graphical session or Xvfb. The additional model-dependent tests and benchmark scripts require separately supplied compatible comparison models or fixture data; see their docstrings. These assets are not bundled, and those model-dependent benchmarks are not part of the self-contained CI run.

The local v0.5.1 RC report records 294 standalone checks and native solver checks. Earlier integration and model benchmarks are historical, not proof of current integration. See Actions for the actual results on the current public commit. Solver timing is not viewport FPS; Windows manual interaction, every user model, and collision-free artistic quality are not guaranteed.

Generated logs, model assets, fixture binaries, and install ZIPs are not tracked.

The v0.2.9 eye-center regression is `blender_eye_pivot_smoke.py`, included in the automated workflow and Windows batch. The same test can be run with a separately obtained Face fixture loaded.
