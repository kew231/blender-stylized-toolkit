# Character Kit v0.2.9 — further evaluation optimization

## v0.2.9 — eye center confirmation fix

The ORBIT (eye center) landmark keeps the exact position of the preview when confirmed, even with surface snapping enabled. Surface vertices are still chosen for weight generation, not for relocating the pivot. Other surface landmarks keep their existing snap setting. To repair an existing misplaced pivot, reset morphs, then use Adjust Pivot to 3D Cursor and regenerate its weights if needed, or delete that eye-center pair and register it again. Existing pivots are not automatically moved.


[한국어](README.ko.md) · [Testing](TESTING.md) · [Toolkit](../README.md)

## v0.2.8
- Batch active-pivot comparisons and skip neutral transforms.
- Reuse unchanged-coordinate round trips during local smoothing.
- Evaluate quality candidates only on affected edge endpoints, then construct the selected full result. Keep all guard thresholds and candidate ordering.
- Prefer the last valid master when selecting its pivots, avoiding a full scene scan.
- Limit both deformation and geometry cache collections to one entry when a master with at least 50,000 vertices is present, including transitions back to a smaller master.
- Idle polling intervals: Eco 180 ms, Normal 100 ms, Fast 50 ms. These are not viewport FPS or guaranteed latency.
- All 108 single/multiple-pivot comparison outputs matched exactly; all recorded metrics of 576 arm-pose cases matched the preceding version.
- One paired benchmark showed faster evaluation, but no improvement in batch weight regeneration time or peak process RSS. See TEST_REPORT.txt for measured conditions and limitations.
- No re-registration or weight regeneration is necessary when updating from 0.2.7. Back up project files before updating.

## v0.2.7
- Reuse validated invariant mesh geometry, boundary connectivity, adjacency and mirror maps. Basis/topology hash verification is retained.
- Keep at most two deformation cache entries and two geometry-reference cache entries. Shared references can persist while in use.
- Read Blender's stored weights as float32 without reducing their stored precision; preserve required calculation precision.
- Restrict local smoothing and edge tests to active or changed regions; batch coherent seam synchronization. No quality guards are disabled.
- Morph > 성능·메모리 (Performance/Memory): Eco (up to 8 updates/sec), Normal (up to 15), Fast (up to 30). Actual rate depends on solve time and Blender's main-thread scheduling; these are caps, not FPS guarantees.
- 연산 캐시 비우기 (Release calculation cache) pauses live evaluation and releases internal caches. It never deletes meshes, weights, or saved files. Refresh or enable live evaluation to rebuild.
- Reuse the centerline GPU batch. Deformation remains CPU/NumPy based.
- Retain compressed library saves and version history. Do not delete user project data automatically.
- The lightweight installation ZIP contains runtime modules, English/Korean guides and the report. The separate development/test ZIP includes the test suite and Windows runner, but no private assets or Blender binaries.
- Existing 0.2.6 masters are compatible; no re-registration or weight regeneration is required for this update. Back up work before updating.

## Measured performance
Blender 5.3.1 Linux, 11,327 vertices, 62 handles. All 84 identical evaluation outputs matched exactly. Median across seven per-region medians: 121.37 to 12.08 ms. This is solver/evaluation latency, not viewport FPS. All 576 arm-pose benchmark metrics match the final 0.2.6 benchmark records. See TEST_REPORT.txt. Windows/manual user-model performance has not been measured.

## v0.2.5 — Arm-chain weights and boundary continuity

- Match unique reversed boundary edges by spatial proximity, including sharp creases and bucket-crossing coordinate tolerances. Ambiguous overlays and near-opposite normals remain separate. No welding.
- **Arm-chain weights** are enabled by default for adaptive registration. Confident extended T/A poses use a sampled lateral arm axis for shoulder, elbow, wrist and hand suggestions. Distal regions follow fully; proximal transitions distribute length edits along the adjacent segment. Small near-skin distal attachments (e.g. nails) can follow without welding.
- Existing masters: back up the blend file, reset deformation and set ordinary shape keys to zero, select a control in Morph, expand additional pivots/weights, run **팔 기준점·전체 웨이트 보정** (repair arm pivots/weights) and then **자동 웨이트 일괄 보정** (rebuild automatic weights). Repair moves AUTO arm pivots and regenerates their masks. Marked MANUAL/PATCH groups stay untouched; direct Blender weight changes may not be detected.
- Low-confidence lowered/bent poses and unusual models require manual landmarks/patches. Existing hierarchy is not automatically changed; this is not automatic skeletal rigging. See TEST_REPORT.txt for Blender benchmark methodology, metrics and limits.


Install the ZIP through Blender Edit > Preferences > Add-ons > Install from Disk. Disable/remove the previous version and restart before updating. Open N > Character Kit. Back up your .blend and library. Primary verified runtime: Blender 5.3.1 Linux.

## Master editing and recovery
End registration, reset morph handles to neutral and zero ordinary active shape keys. Expand Master Edit/Recovery (마스터 편집·복구). Start Basis editing (마스터 Basis 편집 시작), edit the mesh, then apply edited Basis (수정한 Basis를 새 기준으로 적용). A separate point-domain coordinate snapshot preserves the previous neutral coordinates. With unchanged connectivity, existing weights are retained and rest pivots are relocated using weighted local Basis displacement. For direct edits without a verified snapshot, existing pivot positions are retained and need manual review. An empty master with no controls, parts or sockets may accept topology changes. Changed connectivity with existing controls, or changed Basis with attached parts/sockets, requires a clean copy or manual disconnection/re-registration. No unsafe automatic topology remapping is attempted. A changed reference receives a new template ID to prevent use of stale presets.

Clean Basis copy (수정된 Basis 일반 메시로 복제) preserves ordinary UVs, materials, groups and shape keys, strips Character Kit-specific data and redundant Basis-only shape keys, and keeps the original master and attached parts untouched. It uses Basis, not a directly edited CK_PREVIEW key. If ordinary keys reference reserved CK keys, the operation refuses until those references are resolved.

## Wizard
A bright cyan viewport centerline, adjustable before first registration, remains visible in setup and wizard views. Confirmed points stay visible and temporarily unselectable. The active point is larger. 39 offline illustrated landmarks remain available. Expand point management to remove the latest confirmed point or an individual registered point (paired points are removed together); dependency checks protect referenced groups. Stop keeps confirmed points. Cancel removes newly created points in the current session only; it does not undo deliberate deletion of older points. Use Blender Undo for that. Stale previews cannot be reused after a failed recommendation.

## Weight controls
Adaptive head-relative face radii, region-specific defaults, bounded edge-length-aware minimum support and smooth midline separation improve automatic masks. High-coverage mirrored mapping is retained; a nearby opposite surface can be independently weighted for asymmetric automatic registration. Exact geometry and topology still matter. New masters default to DIRECT active-control mixing; old settings are retained until explicitly changed.

Expand Additional Pivots/Weights (추가 피벗·웨이트) in Morph:
- Regenerate the selected group's weights with chosen radius/hardness; optional mirrored partner follows the mirror-paint setting.
- Batch rebuild recorded AUTO groups; recorded MANUAL and PATCH groups are protected by default. Older unclassified groups can be explicitly included, but may contain hand-painted work. Direct edits outside the add-on may not be recorded. Back up first.
- Create an extra pivot between two selected nearby controls, projected onto the surface.
- Create a named pivot from selected master vertices, with boundary feathering.
- Move a selected rest pivot to the 3D cursor without morphing; adjust its weight region separately if needed.

These are geometric helpers, not anatomical recognition, full collision solving or skeleton retargeting. Review old shape keys, clothing and rig after editing. Runtime verification is not a guarantee for every mesh. Windows manual interaction and RTX performance were not measured. See Korean guide for exact Korean labels.


## 0.2.4 automatic-weight refinement
Adaptive automatic weights now traverse conservatively matched boundary edges without welding the actual mesh or changing UVs. Broader falloff and smoother near-midline transitions reduce concentrated deformation. Compatible seam displacements are synchronized after regularization; manually distinct raw displacements and protection masks are respected. For existing masters, reset to neutral and use Rebuild Automatic Weights after backing up. The automatic radius is an adaptive estimate, not a hard cutoff. Ambiguous touching or unmatched boundaries are not connected. See TEST_REPORT.txt for measured comparisons and limitations.

## v0.2.6 — Steep A-pose arm support
Trace a 3D arm centerline and use cumulative arc-length coordinates, with connected distal masks and broader transitions. The repair operator offers a keep-pivots option. Four valid confirmed landmarks per side can serve as a conservative fallback when silhouette detection fails. Existing AUTO masks only are rebuilt; recorded manual and patch masks remain. Tested on Blender 5.3.1 Linux with 576 single-control movement cases and 6 mirrored elbow cases on two comparison meshes in generated poses. User mesh and arbitrary pose coverage remain unverified. The benchmark scripts require separately supplied fixture NPZ data; fixtures are not included.
