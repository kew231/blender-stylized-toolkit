# Tests / 테스트

Run from the repository root:

```sh
python -m unittest discover -s tests -v
```

The original tool suite covers footwear and hair geometry, hair material logic, and the source privacy guard. `blender_runtime.py` provides separate actual Blender runtime checks. See [geometry CI](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml).

Character Kit has its own [test suite and instructions](../character-kit/TESTING.md).

실제 Blender 검증과 순수 파이썬 회귀 테스트는 구분됩니다.
