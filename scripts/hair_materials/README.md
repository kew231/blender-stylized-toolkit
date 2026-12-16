# Hair material tools

[한국어](README.ko.md)

[VTuber_Hair_MToon.py](VTuber_Hair_MToon.py) is an experimental VRM MToon material helper for existing hair meshes. It does not generate hair geometry or use an AI model.

Requirements: Blender 5.x target and a compatible [VRM Add-on for Blender](https://vrm-addon-for-blender.info/). Back up the project before running.

- In Object Mode, select the intended hair meshes and run with `MODE = 'SETUP'`. Existing face assignments are preserved by default. Unassigned meshes receive the base material; set `REPLACE_EXISTING_ON_FIRST_SETUP = True` only to deliberately replace assignments on first setup.
- In Edit Mode, select faces and run with `RED_SELECTED`, `HIGHLIGHT_SELECTED` or `BASE_SELECTED` to assign the corresponding material.
- Adjust HEX color constants to customize the look. Subsequent setup runs preserve face assignments when toolkit slots already exist.

Blender/VRM runtime and export compatibility remain unverified. This utility is intended as a convenience helper, not a replacement for manual material setup.

[Back to toolkit](../../README.md)
