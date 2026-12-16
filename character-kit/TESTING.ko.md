# 검증 방법

[English](TESTING.md) · [사용법](README.ko.md) · [v0.2.8 로컬 검증 기록](TEST_REPORT.txt)

`character-kit/` 폴더에서 실행합니다.

```sh
python -m pip install numpy
python -m unittest discover -s character_kit/tests -q
```

Blender 5.3.1의 독립 통합 검사 13개를 실행합니다.

```sh
for name in wizard_smoke smoothing_smoke smoke face_smoke volume_smoke release_smoke failure_smoke maintenance_smoke edit_recovery_smoke clean_copy_keys_smoke weight_seam_smoke a_pose_smoke performance_smoke; do
  blender --background --factory-startup --python-exit-code 1 --python "character_kit/tests/blender_$name.py" || exit 1
done
```

Windows에서는 저장소 소스의 `character_kit/RUN_BLENDER_TESTS.bat`를 실행합니다. 경량 설치 ZIP에는 테스트와 BAT를 포함하지 않습니다.

`blender_gui_smoke.py`는 그래픽 환경 또는 Xvfb가 필요합니다. 추가 모델 기반 검사와 벤치마크에는 별도로 확보한 호환 비교 모델이나 fixture 데이터가 필요합니다. 각 스크립트의 안내를 참고하세요. 에셋은 포함하지 않으며 이 모델 기반 벤치마크는 독립 CI 검사에 포함하지 않습니다.

이전 로컬 검증 기록은 Python 검사 241개, 통합 검사 13개, GUI 그리기 상태 15개 및 팔 변형 576개를 기록합니다. 현재 공개 커밋의 검증 결과는 Actions에서 확인하세요. 계산 시간은 화면 FPS가 아니며, Windows 수동 조작·모든 사용자 모델·완전한 관통 방지를 보장하지 않습니다.

생성 로그, 모델 에셋, fixture 바이너리, 설치 ZIP은 Git에 포함하지 않습니다.

v0.2.9 눈 중심 회귀 검사는 `blender_eye_pivot_smoke.py`이며 CI와 Windows 배치에 포함됩니다. 별도 Face 테스트 모델을 열어 동일 검사를 실행할 수 있습니다.
