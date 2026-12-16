# 기존 도구 검증

[English](README.md) · [도구 모음](../README.ko.md)

저장소 루트에서 실행:

```sh
python -m unittest discover -s tests -v
```

부츠·머리카락 형상, 머리카락 재질 로직, 소스 개인정보 보호 검사에 대한 회귀 테스트입니다. `blender_runtime.py`는 실제 Blender 검증을 별도로 제공합니다. [형상 검증 CI](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml)를 참고하세요.

Character Kit은 [독립 검증 안내](../character-kit/TESTING.ko.md)를 제공합니다. 수치 및 실행 검증은 시각 품질이나 VRM 내보내기 검증과 다릅니다.
