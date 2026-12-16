# Blender Stylized Toolkit

Experimental, local-first Blender tools for stylized character production. No AI model, online API, or private project assets are required.

[한국어 안내](README.ko.md) · [Changelog](CHANGELOG.md) · [Security and privacy](.github/SECURITY.md)

## Tools

| Tool | Purpose | Guide |
| --- | --- | --- |
| Character Kit 0.5.1 RC | Guided landmarks, continuous limb/neck weights, automatic detail pivots, adaptive morphs, local strain repair, optional surface-frame, volume and collision constraints | [Character Kit](character-kit/README.md) |
| Footwear 2.5 | Adjustable stylized boot geometry and starter UVs | [Footwear](scripts/footwear/README.md) |
| Hair Strip 1.4 | Editable hair geometry from guide edges | [Hair geometry](scripts/hair_geometry/README.md) |
| Hair MToon | Assign and configure VRM hair materials | [Hair materials](scripts/hair_materials/README.md) |

## Get started

- Character Kit: run `python character-kit/build_zip.py` from the repository root, then install the generated ZIP in Blender via Preferences > Add-ons > Install from Disk. The sidebar is named Character Kit. [Download CI build](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/character-kit.yml) when a successful run is available.
- Footwear and hair: follow each tool's guide. Back up your project before executing scripts.
- MToon requires a compatible VRM Add-on for Blender. Existing material assignments are preserved by default.

## Repository

Each tool has English (`README.md`) and Korean (`README.ko.md`) documentation. These guides share the same maintained source code; Blender UI labels may still be in the original language.

```text
character-kit/      Character Kit add-on, guides, build script and tests
scripts/            Footwear, hair geometry and hair material tools
tests/              Regression checks for the original tools
viewer/             Offline geometry preview
tools/              Source privacy checks
.github/workflows/  Automated verification
```

## Verification

[Tests](tests/README.md) · [Offline viewer](viewer/README.md) · [Privacy tools](tools/README.md)

Run `python -m unittest discover -s tests -v` for the original tools. Character Kit requires NumPy for standalone tests; see [its testing guide](character-kit/TESTING.md) and [local v0.5.1 RC verification report](character-kit/TEST_REPORT.txt).

[Character Kit CI](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/character-kit.yml) · [Geometry CI and sample viewer](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml)

The tools are experimental. Blender 5.3.1 is the primary runtime target; individual scripts may support earlier versions. Numerical tests are not a guarantee of artistic quality, collision-free geometry, or compatibility with every Blender release. Test copies before production use.

## License

GPL-3.0-or-later; see [LICENSE](LICENSE). Original art, personal assets, credentials and generated binaries are excluded from the tracked source. Independent project, not an official Blender or OpenAI product.
