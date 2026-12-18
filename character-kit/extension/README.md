# Character Kit 0.13.0 — Blender Extensions submission candidate

**Not submitted or approved.** This development branch is separate from the public v0.12.2 legacy add-on release.

## Proposed listing

**Name:** Character Kit  
**Tagline:** Layered character shaping and local surface deformation  
**Category:** Modeling, Mesh  
**Maintainer:** kew231  
**License:** GPL-3.0-or-later  
**Initial platform:** Linux x64. Minimum Blender 4.3.2; other platforms not yet verified.

Character Kit is a local tool for shaping stylized character meshes. Register an independent working copy, use surface Move, Inflate, Scale and Twist strokes, and organize changes as editable layers. Inspect influence contours and symmetry, compare before/after, save compatible presets and bake an independent mesh. Landmark, weight and part attachment tools from Character Kit are included. No login, online service, external AI, payments or API key is required.

## Install and use

1. Download the candidate ZIP from the successful CI run's artifact. Do not extract the inner extension ZIP. Disable/uninstall the **legacy** Character Kit first; both use the same operator identifiers and cannot run concurrently.
2. In Blender Preferences > Add-ons > Install from Disk, choose `character_kit-0.13.0.zip`. Enable it.
3. In Object Mode select a local neutral base mesh, press N and choose Character Kit > Setup > Duplicate and Register.
4. Select Morph > Surface Controls; choose Move, Inflate, Scale or Twist. Adjust radius, X Symmetry and Influence Contours. Drag on the surface; wheel changes radius, Shift fine-tunes, X/Y/Z locks an axis, and Esc cancels.
5. Use the layer list to edit, toggle, reorder or remove strokes; Show Before temporarily hides the Freeform stack. Return to Editing before further edits.
6. Open Library / Output > Validate Data > Bake Independent Mesh. Inspect mesh, UVs, skinning, intersections and animation before export.
7. For landmark and parts workflows see the [legacy guide](../README.md); use the current English labels or Korean interface.

**Language:** Blender Preferences > Interface > Translation > Language: English or Korean. Interface translation must be enabled. Operator/RNA names and main panel labels are translated through the built-in translation system and a runtime display catalog. Some deep diagnostics, custom/generated object names and legacy saved labels are retained in their original language; this is not a claim of fully translated every string.

## Known limitations

- Tested on controlled procedural geometry, not every production asset. Preserve vertex ordering; topology changes may require re-registration. Use a neutral pose; automatic bone refitting is not implemented.
- Extreme edits, high densities, irregular or overlapping meshes can fail guards or require manual repair. No universal collision, animation or visual quality guarantee.
- Save copies before editing. Keep external copies of presets and kits: Blender may remove the extension-private default library directory when uninstalling. Choose an external path in Settings to preserve the library across uninstall; existing legacy library paths can be selected manually.
- Windows/macOS are intentionally excluded until tested. Do not infer support for all newer Blender versions or old saved kits.
- No add-on assets, external wheels, model files, network or telemetry. NumPy is provided by Blender itself.

## Maintainer / moderation checklist

- [Terms of service](https://extensions.blender.org/terms-of-service/) and [manifest instructions](https://docs.blender.org/manual/en/5.3/advanced/extensions/getting_started.html) reviewed; initial scope is free GPL-3.0-or-later with no embedded binary assets, branding claims or external dependencies. Root GPL license is included in ZIP. Generated demo fixtures are separate from package.
- Only declared permission: **files** (local kit/preset/part library and generated temporary landmark previews). User directory via `bpy.utils.extension_path_user`, not extension source directory. No network, clipboard, camera or microphone permissions.
- Build with `python character-kit/extension/stage.py` then Blender's `extension build --source-dir character-kit/extension-stage/character_kit --output-dir character-kit/extension-dist`. Validate using Blender's `extension validate` and `python character-kit/extension/audit.py <zip>`. Source-only audit is heuristic, not legal certification.
- CI verifies actual namespaced install, locale change, disable/enable, all four modes, UV/weight preservation on fixture, rollback, save/reopen, character-density cases, native viewport interaction, nonblank demo render; only report passing runs as evidence.
- Submission materials: actual CPU-rendered synthetic before/after demo in CI artifacts; viewport screenshots are optional and discarded if blank. Use images only after checking their content; no Blender branding or private assets. Left = original, right = edited. Confirm maintainer identity, name availability, rights/attribution, and current platform requirements before upload.
- No upload to Blender Extensions without explicit maintainer approval.
