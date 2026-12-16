# Blender Stylized Toolkit

블렌더에서 만화풍 캐릭터 제작의 반복 작업을 줄이는 로컬 파이썬 도구 모음입니다.

**개발 상태: 실험적 개발판.** 전문 모델링 작업을 대체하거나 모든 결과의 품질을 보장하는 완성품이 아닙니다. 실제 작업 파일의 복사본에서 먼저 시험해 주세요.

[English](README.md) · [변경 기록](CHANGELOG.md) · [개인정보 및 보안](SECURITY.md)

## 공개 도구

| 도구 | 주요 기능 | 사용 안내 |
| --- | --- | --- |
| 부츠 생성기 | 상세·기본 신발 메시, 실루엣 및 밑창·끈·패널, 기본 UV | [Footwear](scripts/footwear/README.md) |
| 머리카락 메시 | 선택한 가이드 엣지에서 테이퍼 스트립 생성, 뒤면 및 UV | [Hair geometry](scripts/hair_geometry/README.md) |
| MToon 머리카락 재질 | VRM 재질 설정과 선택 면 색상 배정 | [Hair materials](scripts/hair_materials/README.md) |

## 사용 방법

블렌더 Scripting 작업 공간에서 해당 파이썬 파일을 열고 각 폴더의 안내대로 실행합니다. 상세 부츠 생성기는 호환 버전에서 레거시 애드온으로 설치할 수도 있습니다. 머리카락 메시 생성은 Edit Mode의 선택 가이드가 필요하고, 재질 도구는 호환되는 [VRM Add-on for Blender](https://vrm-addon-for-blender.info/)가 필요합니다.

기존 한국어 UI를 유지하며 외부 생성형 AI 모델이나 API는 포함하지 않습니다.

## 검증 및 결과 확인

- 저장소 루트에서 `python -m unittest discover -s tests -v` 실행 (Python 3.10 이상 권장).
- [Blender 실기동 CI](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml)는 Blender 5.3.1에서 메시를 검증합니다.
- 성공한 실행의 `blender-runtime-results` 산출물을 받으면 예제 메시, 정면·측면·상단 이미지 및 오프라인 토폴로지 뷰어를 확인할 수 있습니다.
- 자동 검증은 시각적 완성도, 모든 Blender 버전 또는 VRM 내보내기를 보장하지 않습니다.

## 저장소 구성

```text
scripts/footwear/       부츠 생성기
scripts/hair_geometry/  머리카락 메시
scripts/hair_materials/ 머리카락 재질
tests/                  회귀 테스트
viewer/                 오프라인 미리보기
tools/                  공개 전 개인정보 검사
.github/workflows/      자동 검증
```

## 기여 및 라이선스

오류 제보 시 Blender 버전과 재현 방법을 알려 주세요. 비공개 프로젝트·원본 에셋·인증정보는 올리지 마세요. 커밋 전 `python tools/privacy_check.py --local-details` 실행을 권장합니다.

라이선스: GPL-3.0-or-later ([LICENSE](LICENSE)). 외부 Blender 및 VRM 소프트웨어에는 각각의 라이선스가 적용됩니다.
