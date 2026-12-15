# Tests / 테스트

From the repository root, run:

```sh
python -m unittest discover -s tests -v
```

`test_geometry.py` checks Python syntax, geometry indices and boot parameters. `test_hair_materials.py` checks color conversion and material assignment logic with mocked Blender objects.

These tests do not launch Blender, verify rendered output, or validate VRM export. They are limited standalone regression checks.

블렌더 실기동 테스트가 아닌 독립 파이썬 검증입니다.
