# Blender Stylized Toolkit

블렌더 캐릭터 제작 과정의 반복 작업을 줄이기 위한 소규모 파이썬 편의 도구 모음입니다.

> **개발 상태: 실험적 개발판 / 테스트 진행 중.** 완성된 상용 프로그램이나 전문 모델링 작업을 대체하는 시스템이 아닙니다. 기능이 미완성일 수 있고 오류가 발생할 수 있습니다. 생성된 메시와 재질은 수동 보정이 필요할 수 있으니 실제 작업에 적용하기 전 복사본에서 확인해 주세요.

[English README](README.md)

## 폴더별 구성

- [scripts/footwear/](scripts/footwear/): 신발·부츠 메시 생성 도구
- [scripts/hair_geometry/](scripts/hair_geometry/): 가이드 엣지 기반 머리카락 쿼드 메시 생성
- [scripts/hair_materials/](scripts/hair_materials/): 머리카락 VRM MToon 재질 보조 도구
- [tests/](tests/): 독립 파이썬 자동 테스트

현재 구현된 기능만 포함합니다. AI 모델은 포함하지 않습니다.

## 구현된 도구

- `scripts/footwear/ReferenceBoot_v2_Generate.py`: 신발 크기·밀도·앞코/발목 폭·밑창 높이·끈 너비 및 패턴·패널을 조절하는 부츠 생성기. 텍스트 편집기에서 실행하면 기본 한 켤레가 생성됩니다. 지원되는 블렌더 환경에서는 레거시 애드온 설치도 가능합니다.
- `scripts/footwear/ReferenceBoot_Plain_Generate.py`: 장식 없는 부츠 외피·밑창 생성 스크립트. 파일 하단의 상수로 설정을 변경합니다.
- `scripts/hair_geometry/Stylized_Hair_Strip.py`: 편집 모드에서 선택한 열린 엣지 체인으로 길이/가로 분할, 뿌리/끝 너비, 둥글기, 뒤면 유무를 조절하는 머리카락 메시를 생성합니다. 원본 가이드는 유지합니다. 가이드 곡률과 테이퍼를 조절하고, 닫힌 메시의 앞/뒤/옆 UV를 분리합니다. 텍셀 밀도 보정은 필요할 수 있습니다.
- `scripts/hair_materials/VTuber_Hair_MToon.py`: VRM 애드온을 활성화한 뒤 머리카락 메시의 MToon 재질을 설정하고 선택 면에 색을 할당합니다. 머리카락 메시를 생성하는 도구는 아닙니다.

**실행 전 작업 파일을 백업하세요.** MToon 초기 설정은 기존 재질을 기본적으로 보호하고, 재질이 없는 메시에는 기본 머리카락 재질을 할당합니다. 처음 실행할 때 기존 배정을 의도적으로 바꾸려면 `REPLACE_EXISTING_ON_FIRST_SETUP = True`로 설정하세요. 재실행 시에는 면 배정을 유지합니다. Blender 5.3 실기동은 [GitHub Actions](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml)에서 확인할 수 있습니다. VRM 내보내기와 시각 품질은 별도 검증이 필요합니다. 부츠 형상은 UV·리깅·후처리가 필요할 수 있습니다.

테스트: 저장소 루트에서 `python -m unittest discover -s tests -v` 실행. 파이썬 구문, 메시 인덱스, 입력 검증 및 모의 객체 기반 재질 로직 테스트용이며 블렌더 실기동을 대체하지 않습니다.

라이선스: GPL-3.0-or-later. 원본 캐릭터 이미지·게임 프로젝트·영상·개인 정보는 포함하지 않습니다. 자세한 사항은 영어 README를 참조하세요.

## 실제 모델 뷰어

[Actions](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml)의 성공한 실행에서 `blender-runtime-results` ZIP을 받아 압축을 풀고 `index.html`을 브라우저로 엽니다. 별도 서버나 인터넷 연결은 필요하지 않습니다. 실제 .blend의 엣지와 면을 기반으로 솔리드/와이어/X-ray, 회전, 확대, 정면/측면/상단 확인, PNG 저장을 지원합니다. PNG와 GLB, 원본 .blend도 함께 출력합니다. 생성 파일은 7일 동안 보관됩니다. PNG는 실제 메시를 사용한 단순 직교 투영이며 AI 생성 이미지가 아닙니다.

## 형상 품질 개선판

부츠 2.4는 앞코를 낮고 길게, 발목·뒤꿈치를 슬림하게 조정하고 밑창과 끈의 돌출을 줄였습니다. 장식 없는 기본 부츠에도 동일 외형을 적용합니다. 머리카락 1.3은 날카로운 능선형 단면(Blade), 더 좁은 끝 폭, 점진적 테이퍼를 기본으로 합니다. Round 단면을 선택할 수도 있습니다. Actions 산출물에 `boots-angles.png`, `hair-angles.png` 정면·측면·상단 미리보기와 `boots-fitted.blend` 조정 예제가 추가됩니다. 실제 작업용 최종 조형은 별도 확인이 필요합니다.

## 개인정보 및 보안

공개 저장소이므로 개인 프로젝트·원본 에셋·인증정보를 커밋하지 마세요. 커밋 전 `python tools/privacy_check.py --local-details` 실행을 권장합니다. CI는 탐지한 값이나 파일명을 공개 로그에 출력하지 않습니다. 자세한 범위와 제한은 [SECURITY.md](SECURITY.md)를 확인하세요.

## UV 및 안정성 개선

부츠 2.5는 상세/기본 생성기에 `BootUV` 기본 UV 아틀라스를 생성합니다. 외피·밑창·끈 및 패널은 분리된 UV 영역을 사용하며 좌우 신발은 동일한 레이아웃을 공유합니다. 실제 텍스처 제작 시 밀도와 왜곡을 확인하세요. 머리카락 1.4는 잘못된 방향 벡터와 역방향 가이드 입력을 거부하고 중복 메시 계산을 줄입니다.
