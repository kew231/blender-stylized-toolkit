# Changelog

## Unreleased

- Organize existing scripts into footwear and hair-material folders; preserve the original tool filenames and implementation.
- Add per-folder usage notes and clarify experimental status in both root READMEs.
- Update test paths and recursive syntax checking to match the new layout.

- Validate boot mesh density and lace-row count before generating geometry.
- Remove unused geometry helpers from the plain boot script.
- Avoid building unused combined mesh buffers when generating separate objects; use a material-index lookup table.
- Preserve existing face material assignments when rerunning hair material setup, and avoid redundant color conversion and slot lookups.
- Expand geometry tests to 144 detailed-boot configurations and add invalid-input and mocked hair-material regression checks.
- Clarify setup behavior and validation limitations in both READMEs.

Blender runtime and VRM export remain untested; the checks run in standalone Python.
