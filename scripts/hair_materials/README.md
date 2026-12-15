# Hair material tools / 머리카락 재질 도구

[VTuber_Hair_MToon.py](VTuber_Hair_MToon.py) is an experimental VRM MToon material helper for existing hair meshes. It does not generate hair geometry or use an AI model.

Requirements: Blender 5.x target and a compatible [VRM Add-on for Blender](https://vrm-addon-for-blender.info/). Back up the project before running.

- In Object Mode, select the intended hair meshes and run with `MODE = 'SETUP'`. Existing face assignments are preserved by default. Unassigned meshes receive the base material; set `REPLACE_EXISTING_ON_FIRST_SETUP = True` only to deliberately replace assignments on first setup.
- In Edit Mode, select faces and run with `RED_SELECTED`, `HIGHLIGHT_SELECTED` or `BASE_SELECTED` to assign the corresponding material.
- Adjust HEX color constants to customize the look. Subsequent setup runs preserve face assignments when toolkit slots already exist.

Blender/VRM runtime and export compatibility remain unverified. This utility is intended as a convenience helper, not a replacement for manual material setup.

기존 머리카락 메시에 재질을 설정하는 실험적 편의 도구입니다. 머리카락 모델링 자체를 자동으로 수행하지 않습니다. 복사본에서 먼저 테스트하세요.

[Back to toolkit](../../README.md)
