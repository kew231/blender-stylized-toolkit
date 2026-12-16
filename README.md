# Blender Stylized Toolkit

A small collection of experimental Python convenience tools for stylized character production in Blender, developed during an independent game/VTuber workflow.

> **Development status: experimental / ongoing testing.** These are lightweight workflow helpers intended to reduce repetitive manual work, not a complete character creation system or a polished commercial product. Features may be incomplete or contain bugs. Generated meshes and materials may require manual correction. Test on a copy of your project before relying on them in production.

[한국어 안내](README.ko.md)

## Repository layout

```text
scripts/
  footwear/        # Procedural boot mesh tools
  hair_geometry/   # Editable hair strips from selected guide edges
  hair_materials/  # VRM MToon hair material helpers
tests/            # Standalone Python checks
```

Each tool folder contains a short usage guide. Only implemented tools are listed; no AI model is included.

## Tools

| Script | Purpose | Requirements |
| --- | --- | --- |
| [ReferenceBoot_v2_Generate.py](scripts/footwear/ReferenceBoot_v2_Generate.py) | Generate editable stylized boots with adjustable dimensions, mesh density, toe/cuff fit, sole height, lace patterns and panels | Blender 3.6+ target; CI uses 5.3 |
| [ReferenceBoot_Plain_Generate.py](scripts/footwear/ReferenceBoot_Plain_Generate.py) | Generate simple boot upper and sole meshes without decorative details | Blender with Python scripting |
| [Stylized_Hair_Strip.py](scripts/hair_geometry/Stylized_Hair_Strip.py) | Create tapered quad hair strips from selected open edge guides, with UVs and optional closed back | Blender 3.6+ target |
| [VTuber_Hair_MToon.py](scripts/hair_materials/VTuber_Hair_MToon.py) | Configure base, accent and highlight hair materials, and assign them to selected faces | Blender 5.x target and compatible VRM Add-on for Blender |

## Usage

1. Save a backup of your Blender project, particularly before applying the hair material script.
2. Download the desired Python script. Open it in Blender's Scripting workspace / Text Editor.
3. Boot scripts: run in Object Mode; the generated meshes appear at the 3D cursor. For the plain script, change the constants near the end to adjust dimensions and density. For the v2 script, running directly generates a default pair. Alternatively install the v2 Python file as a legacy add-on (where supported) to access its sidebar panel and parameter dialog. The original panel is labeled `원화 부츠`.
4. Hair geometry: see [guide](scripts/hair_geometry/README.md). Use a selected open edge chain in Edit Mode; the tool preserves the guide and creates a new mesh.
5. Hair materials: install and enable a compatible [VRM Add-on for Blender](https://vrm-addon-for-blender.info/). Select only the intended hair mesh objects in Object Mode, set `MODE = 'SETUP'`, and run. To assign colors, select faces in Edit Mode and run with `MODE = 'RED_SELECTED'`, `'HIGHLIGHT_SELECTED'`, or `'BASE_SELECTED'`. Customize the HEX color constants as desired.

## Limitations

- Original Korean UI labels are retained. These are scripts and a legacy add-on, not a packaged Blender Extensions distribution.
- Hair setup preserves existing face material assignments by default, including on the first run. On an unassigned mesh, it automatically assigns the base material. Set `REPLACE_EXISTING_ON_FIRST_SETUP = True` only if you intentionally want to replace existing assignments on first setup; subsequent runs preserve assignments. Use a copy of your mesh or project. Shared/linked meshes are rejected by the script. It does not create hair geometry.
- Boot meshes may need cleanup, fitting, UV mapping and rigging before use in a game. Open cuff/shell boundaries are expected; the models are not certified for 3D printing.
- [Blender runtime CI](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml) runs standalone tests and headless Blender mesh checks and saves sample .blend files. Visual quality, VRM export and compatibility with every Blender release are not established. Hair strips require manual guide placement; closed-strip UV islands are separated but may need texel-density adjustment.
- No original character art, game project assets, videos, models or credentials are included. Boot scripts retain their existing geometric template coordinates.

## Local checks

Run `python -m unittest discover -s tests -v` from the repository root. Python 3.10+ recommended; no extra packages are required for these checks.

## Contributions

Bug reports and improvements are welcome. Include your Blender version, steps to reproduce the issue, and a small non-confidential example if possible. Do not submit private assets or third-party content without permission.

## License

GPL-3.0-or-later (see LICENSE). Existing source attribution is retained. External Blender/VRM software is not bundled and remains subject to its own license.

## Shape-quality revision

Boot v2.4 and Hair v1.3 prioritize a slim silhouette, restrained seams, close-fitting laces and sharper hair tips. The plain boot uses the same last as the detailed boot. CI artifacts include default and fitted boot samples and multi-angle PNGs (`boots-angles.png`, `hair-angles.png`) in addition to the topology viewer. Geometry tests are not a substitute for artistic review.

## Security and privacy

See [SECURITY.md](SECURITY.md) for the source-only privacy policy, local index checks, safe CI artifacts, and account email guidance.
