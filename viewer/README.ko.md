# 오프라인 메시 뷰어

[English](README.md) · [도구 모음](../README.ko.md)

[Blender 실행 검증](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml)의 성공한 실행에서 `blender-runtime-results`를 내려받고 압축을 푼 뒤 생성된 `index.html`을 브라우저에서 엽니다. 이 폴더의 원본 HTML은 메시 데이터를 삽입하기 전의 템플릿입니다.

실제 부츠·머리카락 메시를 솔리드, 와이어, X-ray 모드로 확인하며 정면·측면·상단·사선, 확대, 회전, PNG 저장을 지원합니다. 메시 JSON, 원본 .blend, 삼각형 교환용 GLB 및 정적 미리보기가 함께 제공됩니다. 오프라인에서 작동하며 현재 UI는 한글입니다. 재질·조명 품질을 검증하는 렌더는 아닙니다. 원본 토폴로지는 .blend와 JSON에서 확인하세요.

개발자는 Blender에서 `tests/blender_runtime.py`를 먼저 실행한 후 `viewer/export_preview.py`를 실행하면 됩니다. 결과는 Git에서 제외되는 `ci-results/`에 저장됩니다.
