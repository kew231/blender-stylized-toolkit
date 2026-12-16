# Offline mesh viewer

[한국어](README.ko.md) · [Toolkit](../README.md)

Download `blender-runtime-results` from a successful [Blender runtime workflow](https://github.com/kew231/blender-stylized-toolkit/actions/workflows/blender-runtime.yml), extract the archive and open the generated `index.html` in a browser. The source template here requires the generated mesh data; it is not the populated viewer.

The viewer displays actual boot and hair meshes with solid, wire and X-ray views, front/side/top/angled views, zoom, rotation and PNG capture. The archive also contains mesh JSON, source .blend files, triangulated GLB and static previews. It operates offline and currently has Korean UI labels. The previews are not material or lighting quality renders. The original topology is available in the .blend and JSON.

For developers, run `tests/blender_runtime.py` in Blender before running `viewer/export_preview.py` with Blender. Outputs go to the ignored `ci-results/` directory.
