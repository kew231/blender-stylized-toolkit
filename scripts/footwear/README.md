# Footwear tools

[한국어](README.ko.md)

Experimental workflow helpers for generating editable stylized boot meshes. These are not finished footwear assets; check fit, topology and UVs manually.

| Script | Use |
| --- | --- |
| [ReferenceBoot_v2_Generate.py](ReferenceBoot_v2_Generate.py) | Adjustable boot mesh with optional laces, eyelets, seams and panels. Run directly or install as a legacy add-on where supported. |
| [ReferenceBoot_Plain_Generate.py](ReferenceBoot_Plain_Generate.py) | Basic boot upper and sole without decorative details. Edit the settings near the end of the script. |

Open the desired script in Blender's Text Editor, save a backup of your project, enter Object Mode, position the 3D cursor and run the script. Headless Blender runtime status is available under GitHub Actions. Visual quality still requires inspection.

[Back to toolkit](../../README.md)

The detailed add-on's original sidebar label is Korean: **원화 부츠**.

## v2.4 shape update

Both generators now use the same low, elongated vamp, narrower waist/heel, slightly asymmetric forefoot, thinner outsole and toe spring. The detailed generator adds lower-profile fitted laces and restrained leather seams. The plain generator shares the shape but omits decorations. Use `boots-angles.png` for front, side and top inspection; `boots-fitted.blend` preserves the adjustable-fit sample. These are editable template meshes, not production-certified footwear.

## v2.5 starter UV atlas

Both generators produce `BootUV`. The upper unwraps at the rear, sole caps occupy separate planar islands, and details have individual tiles. Left/right UV layouts intentionally overlap across the two objects so a pair can share a texture. Chart packing is basic: review distortion and texel density before shipping.
