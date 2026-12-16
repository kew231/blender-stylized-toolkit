# Character Kit | Morph Rig v0.2.0

An experimental, local-first Blender add-on for reusing custom stylized character base meshes. It does not generate models from AI or require an online API.

[한국어 사용법](README.ko.md)

## Features
- Guided landmark registration, central and paired controls, regional visibility and weight painting.
- Hierarchical attachment sockets and surface-bound parts; independent eye and body-volume controls.
- Local displacement smoothing, optional smooth shading and non-destructive subdivision preview.
- Shape key capture, reusable master/character libraries and independent mesh output.

## Install
From this directory run `python build_zip.py`; install the generated ZIP through Blender Preferences > Add-ons > Install from Disk, then enable Character Kit. Open the sidebar with N. Select a single mesh in Object Mode and register a duplicate. Existing projects should be backed up first.

The verified target is Blender 5.3.1 on Linux. Windows manual UI interaction, all extreme deformations, multi-object master registration and clothing collision are not guaranteed. Recommendations are geometry-based; anatomy landmarks may need adjustment. Keep base topology fixed after registration.

## Development
Source lives in `character_kit/`. Pure Python tests require NumPy. Run `python -m unittest discover -s character_kit/tests -q`. See [TESTING.md](TESTING.md) for full add-on integration commands.

## License and privacy
This folder is intended for the existing toolkit's GPL-3.0-or-later source distribution. See the repository root LICENSE. No private character models, original artwork, project assets, credentials, generated logs or Blender binaries are included. Independent experimental project; not an official Blender or OpenAI product.
