# Character Kit 0.12.2 Freeform

[한국어](README.ko.md) · [Latest release](https://github.com/kew231/blender-stylized-toolkit/releases/latest) · [Test evidence](https://github.com/kew231/blender-stylized-toolkit/actions/runs/50226846296)

A local Blender add-on for editing stylized character shapes while keeping reusable mesh data. This is the first public release of the Freeform series (0.x); it is not a claim of production readiness for every model.

## Download and install

1. Download [Character_Kit_0.12.2_Freeform.zip](releases/Character_Kit_0.12.2_Freeform.zip?raw=true). Do not unzip it.
2. Save a backup of your .blend file. In Blender, open Edit → Preferences → Add-ons → Install from Disk and select the ZIP; enable Character Kit if necessary. Remove older copies before upgrading.
3. Open a 3D Viewport, press N and select Character Kit.

**Verified runtime:** Blender 5.3.1 on Linux (CI). The add-on declares Blender 4.2 as its minimum, but other versions, Windows and macOS are not verified for this release. No API key or online AI service is needed.

## Quick start: surface sculpting

1. In Object Mode select a local, non-empty base mesh in neutral pose. Click **복제하여 등록 (Duplicate and register)** to make a working copy. The source is not the working master.
2. Open **변형 (Morph)**. In Surface Controls choose a mode, radius (percent of mesh bounding-box diagonal), symmetry and influence guides.
3. Click the tool button and drag on the surface. Use the mouse wheel to change radius, Shift for fine motion, X/Y/Z to toggle axis locking, and Esc to cancel a stroke. Non-move modes use horizontal dragging; select a twist axis when needed.
4. Edit, disable, reorder or remove individual layers. Click **변형 전 보기 (Before comparison)** to temporarily hide the Freeform stack; return to editing before continuing.
5. For exact numbers, expand **정밀 설정 · 수치 입력 (Precision / numeric input)** and use the selected-vertex option. Save a preset for repeated work on compatible registered geometry.
6. Under **보관/출력 (Library / output)** validate the data; create an independent mesh with **독립 메시 생성 (Bake independent mesh)**. Inspect topology, weights, UVs and rig behavior before exporting.

| Korean UI | English reference |
| --- | --- |
| 등록 / 복제하여 등록 | Setup / Duplicate and register |
| 변형 / 표면 조절 | Morph / Surface controls |
| 이동 / 잡아 이동 | Move / Drag surface |
| 볼륨 / 밀기 · 당기기 | Inflate / Push-pull |
| 크기 / 크기 조절 | Scale / Resize |
| 비틀기 | Twist |
| X 대칭 / 영향선 | X symmetry / Influence contours |
| 레이어 / 변형 전 보기 | Layers / Before comparison |
| 파츠 / 보관/출력 | Parts / Library and output |
| 데이터 검사 / 독립 메시 생성 | Validate / Bake independent mesh |

The actual add-on UI remains Korean in 0.12.2. This English reference is provided for users of other Blender languages; full UI localization is not included.

## Other workflows

- Landmark registration wizard: choose the relevant body or face profile and position the landmarks before confirming. Morph handles can use continuous weights, mirror movement and influence painting. Use small incremental changes.
- Parts: attach reusable components or eye sockets, and save/load local assets. Verify fit and orientation manually.
- Shape keys: only a single enabled relative Basis-based key, without a vertex group or reserved CK_ name, can be converted to a Freeform layer. Keep its source key at zero after conversion.
- The special face preset / arm-length controls are shown only for the matching reference geometry. Not all features are available on every mesh.

## Verification and limitations

[Exact source CI run](https://github.com/kew231/blender-stylized-toolkit/actions/runs/50226846296) passed packaged integration, native viewport drag/cancel, three synthetic character cases (4,474; 4,474; 71,458 vertices), nine existing-feature smoke scripts and privacy check. The synthetic cases reported zero measured symmetry error, no detected contacts and no distortion violations under their tested strokes. Median preview-kernel times were approximately 0.45, 0.45 and 5.65 ms; these are CI microbenchmarks, not end-to-end FPS or hardware guarantees.

- Mesh topology must stay compatible; changing vertex order/topology or source shape keys may require re-registering or rebuilding layers. Linked meshes require a local copy; absolute shape keys and reserved CK_PROTECT/CK_PREVIEW names are unsupported.
- Register in a neutral pose. Armature modifiers can be retained, but automatic bone refitting is not implemented. Recheck skinning and animation after deformation.
- Extreme proportions, dense/irregular meshes, close surfaces, asymmetry, separate parts and collision checks can produce unexpected results or slow updates. Collision and visual quality are not guaranteed. Start with small strokes, inspect intersections and keep backups.
- Tests use controlled fixtures, not all third-party meshes or production pipelines. Compatibility with later Blender versions, existing 0.x saved kits and arbitrary rigs is not guaranteed.
- This add-on changes geometry, not an automatic rigging, retopology or full character generation solution.

## Build and report issues

From repository root: `python character-kit/build_zip.py`. SHA-256 of the verified ZIP: `81ad8cfcfdc747de0b9d597e6e57cd9bd1b4e70cafd44f97d9934fcfab778f69`.

[Report an issue](https://github.com/kew231/blender-stylized-toolkit/issues/new) with Blender/OS versions, steps, expected/actual behavior and a minimal non-private reproduction. Do not include personal character files or credentials. [Historical notes](history/README.md) · [Testing history](history/TESTING.md).

GPL-3.0-or-later; see [LICENSE](../LICENSE). Independent community project, not an official Blender or OpenAI product.
