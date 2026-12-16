# Stylized Hair Strip

[한국어](README.ko.md) · [Toolkit](../../README.md)

Install the Python file as a legacy add-on where supported, or run it once in Blender's Text Editor to register the sidebar. In Edit Mode, select one connected open chain of edges (no branches or loops). Use **Hair Strip > Create Hair Strip**. The source guide is preserved; a new editable mesh is created in Object Mode.

- Root: active endpoint if selected last, otherwise lowest vertex index; Reverse swaps ends.
- Set longitudinal and width subdivisions independently, root/tip width, roundness and front reference axis. Use zero thickness to omit the rear; positive thickness closes the strip.
- The guide is sampled by arc length, with exact root/tip center positions in the front surface when the width subdivision count is even. Guide corners can be rounded with Guide smoothness (0 keeps the polyline); Taper profile adjusts how quickly the strand narrows. No automatic scalp fitting, collision detection, or multi-strand styling.
- HairUV maps the front strip over 0–1. Closed strips pack front, rear and perimeter into separate UV islands; texel density may still need manual adjustment.
- Widths are source-local units; apply scale on a copy before creating a guide if needed. Extreme bends may self-intersect. MToon material assignment is a separate optional tool.

Version 1.2: Taper profile controls how late the strip narrows; Twist rotates cross-sections gradually around the transported frame. Reduce narrow tip loops is optional for even width subdivisions; it introduces transition triangles while retaining a continuous mesh and the centre endpoints. Odd width subdivisions remain uniform. Existing Python calls default to uniform rows; the UI defaults to adaptive. Extreme guide curves may still self-intersect.

Version 1.3: the default Blade cross section has a defined ridge and flatter shoulders, a narrower 1 mm tip (local units), earlier taper and 16 length segments. Select Round for the former parabolic cross section; set tip width to .003, taper to 1.35 and roundness to .35 for the previous profile dimensions. The center endpoints and optional open back are preserved. Inspect front, side and top in `hair-angles.png`.

Version 1.4 rejects non-finite reference directions and collapsed or reversing guides, and reuses validated geometry in the operator. The panel uses English labels.
