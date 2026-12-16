# Blender Stylized Toolkit

블렌더 캐릭터 제작의 반복 작업을 줄이는 실험적 로컬 도구 모음입니다. 외부 AI 모델이나 유료 API를 사용하지 않습니다.

[English](README.md) · [변경 기록](CHANGELOG.ko.md) · [보안 및 개인정보](.github/SECURITY.ko.md)

## 도구

| 도구 | 주요 기능 | 사용법 |
| --- | --- | --- |
| Character Kit 0.5.1 RC | 자동 세밀점, 팔·목·하체 연결 웨이트, 정밀 변형, 국소 왜곡 보정, 표면 회전축·체적·자기교차 제약 | [한글 안내](character-kit/README.ko.md) |
| Footwear 2.5 | 부츠 형상 및 기본 UV 생성 | [신발 도구](scripts/footwear/README.ko.md) |
| Hair Strip 1.4 | 가이드 엣지 기반 머리카락 메시 | [머리카락 형상](scripts/hair_geometry/README.ko.md) |
| Hair MToon | VRM 머리카락 재질 보조 | [머리카락 재질](scripts/hair_materials/README.ko.md) |

## 설치 및 실행

Character Kit은 저장소 루트에서 `python character-kit/build_zip.py`를 실행한 후 생성된 ZIP을 Blender 환경설정에서 설치합니다. N 키를 눌러 Character Kit 탭을 엽니다. [자동 빌드](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/character-kit.yml)의 성공한 실행에서도 설치 파일을 받을 수 있습니다.

나머지 도구는 각 폴더의 실행 안내를 참고하세요. MToon 도구에는 호환되는 VRM 애드온이 필요합니다. 실행 전 작업 파일을 백업하세요.

## 저장소 구조

각 도구에는 영문(README.md)과 한글(README.ko.md) 안내가 있습니다. 실행 소스는 하나로 관리하며, Blender 내부 UI는 기존 언어를 유지합니다.

```text
character-kit/      캐릭터 애드온 및 독립 테스트
scripts/            신발·머리카락 도구
tests/              기존 도구 자동 검사
viewer/             오프라인 메시 뷰어
tools/              소스 개인정보 검사
.github/workflows/  자동 검증
```

## 검증 및 제한

[기존 테스트](tests/README.ko.md) · [오프라인 뷰어](viewer/README.ko.md) · [개인정보 보호 도구](tools/README.ko.md)

[Character Kit 검증 안내](character-kit/TESTING.ko.md) · [v0.5.1 RC 로컬 검증 기록](character-kit/TEST_REPORT.txt) · [기존 도구 및 모델 뷰어](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml)

Blender 5.3.1을 주요 검증 대상으로 합니다. 실험적 도구이므로 모든 모델과 운영체제에서의 동작, 완성된 시각 품질, 관통 방지까지 보장하지 않습니다.

라이선스: GPL-3.0-or-later. 개인 프로젝트, 원본 캐릭터 자료, 인증정보 및 생성 바이너리는 저장소에 포함하지 않습니다.
