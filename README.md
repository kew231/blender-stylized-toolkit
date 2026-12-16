# Blender Stylized Toolkit

Small, local Python tools for stylized character production in Blender.

**Status: experimental.** These tools reduce repetitive modeling tasks, but generated geometry and materials may require manual correction. Test on a copy of your project first.

[한국어 안내](README.ko.md) · [Changes](CHANGELOG.md) · [Privacy and security](SECURITY.md)

## Tools

| Tool | Purpose | Guide |
| --- | --- | --- |
| Boot generator (detailed and plain) | Editable boot meshes, fit, sole, laces, panels and starter UVs | [Footwear](scripts/footwear/README.md) |
| Hair strip generator | Tapered strips from open edge guides, optional closed back and UVs | [Hair geometry](scripts/hair_geometry/README.md) |
| MToon hair materials | Set up VRM hair colors and assign materials to selected faces | [Hair materials](scripts/hair_materials/README.md) |

## Getting started

Open the relevant Python script in Blender's Scripting workspace and follow its guide. The detailed boot generator also supports legacy add-on installation in compatible Blender versions. Hair geometry uses selected guide edges in Edit Mode. The MToon material tool requires a compatible [VRM Add-on for Blender](https://vrm-addon-for-blender.info/).

Original Korean UI labels are retained. No external AI service or model is bundled.

## Verification

- Run `python -m unittest discover -s tests -v` from the repository root (Python 3.10+).
- [Blender runtime CI](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml) runs headless Blender 5.3.1 geometry checks. Successful runs include downloadable sample meshes, orthographic previews and an offline topology viewer.
- Results are numerical/runtime checks, not certification of visual quality, VRM export, or compatibility with every Blender release.

## Project layout

```text
scripts/footwear/       Boot modeling tools
scripts/hair_geometry/  Hair strip modeling
scripts/hair_materials/ Hair materials
tests/                  Regression tests for the tools
viewer/                 Offline mesh preview
tools/                  Source-only privacy checks
.github/workflows/      Automated verification
```

## Contributing and licensing

Bug reports and improvements are welcome; include the Blender version and reproduction steps. Use non-confidential sample geometry only. Run `python tools/privacy_check.py --local-details` before committing. Do not commit game assets, personal information, original character art or credentials.

GPL-3.0-or-later; see [LICENSE](LICENSE). External Blender and VRM software retain their own licenses.
