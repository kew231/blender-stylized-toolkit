# 검증 방법

[English](TESTING.md) · [사용법](README.ko.md)

`character-kit/` 폴더에서 실행합니다.

```sh
python -m pip install numpy
python -m unittest discover -s character_kit/tests -q
```

실제 Blender 통합 검증은 설치된 Blender 5.3.1로 실행합니다.

```sh
blender --background --factory-startup --python-exit-code 1 --python character_kit/tests/blender_wizard_smoke.py
```

`blender_smoke.py`, `blender_face_smoke.py`, `blender_volume_smoke.py`, `blender_smoothing_smoke.py`, `blender_release_smoke.py`, `blender_failure_smoke.py`도 같은 방식으로 실행합니다. Windows에서는 저장소 소스에 포함된 `character_kit/RUN_BLENDER_TESTS.bat`로 일곱 검사를 실행할 수 있습니다.

`blender_gui_smoke.py`는 그래픽 Blender 세션이 필요합니다. 모델 기반 검사는 별도로 확보한 호환 테스트 에셋이 필요합니다(미포함). 시각 품질, 모든 충돌 방지 및 모든 시스템과의 호환성을 보장하지 않습니다.

생성 로그, 테스트 모델, 실행 바이너리는 Git으로 관리하지 않습니다.
