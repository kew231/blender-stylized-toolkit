# 머리카락 재질 도구

[English](README.md) · [도구 모음](../../README.ko.md)

[VTuber_Hair_MToon.py](VTuber_Hair_MToon.py)는 기존 머리카락 메시에 VRM MToon 재질을 설정하는 실험적 도구입니다. 머리카락 형상을 생성하거나 AI 모델을 사용하지 않습니다.

요구 환경: Blender 5.x와 호환되는 [VRM Add-on for Blender](https://vrm-addon-for-blender.info/). 실행 전 작업 파일을 백업하세요.

- Object Mode에서 대상 머리카락 메시를 선택하고 `MODE = 'SETUP'`으로 실행합니다. 기존 면 재질 배정은 기본적으로 보호하며 미배정 메시에는 기본 재질을 할당합니다. 처음 설정할 때 의도적으로 기존 배정을 교체하려면 `REPLACE_EXISTING_ON_FIRST_SETUP = True`로 지정합니다.
- Edit Mode에서 면을 선택하고 `RED_SELECTED`, `HIGHLIGHT_SELECTED`, `BASE_SELECTED` 중 하나를 실행해 색을 배정합니다.
- HEX 색상 상수를 수정해 원하는 색을 설정할 수 있습니다. 도구의 재질 슬롯이 이미 존재하면 재실행 시 기존 면 배정을 유지합니다.

Blender/VRM 실제 내보내기 호환성은 별도 검증이 필요합니다. 수동 재질 설정을 완전히 대체하지 않습니다.
