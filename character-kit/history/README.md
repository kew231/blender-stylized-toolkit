A separate clearance-aware field blends pelvis and thighs over a broad region, smoothly limits only inward movement, and compares the transition residual p95 as well as global roughness. It cannot replace a verified candidate unless all acceptance gates pass.

# v0.11.1 RC — verified candidate comparison
Keep the second-iteration field as a compatibility reference. Independently validate continuous and polished alternatives, rejecting active channel regression. Prefer lower normalized displacement roughness at equal strength. Eight sampled key weights and a final full BVH audit; bounded contact search for dense geometry. Report measured section widths and selected method. Not continuous collision certification or anatomical accuracy.

Third iteration: continuous knee/elbow radial profiles, softened proximal leg support and bounded displacement-field polishing rather than smoothing the original mesh. Head/feet/hands/protected points are pinned during polish. Added high-density compound body tests.

Second iteration: conservative inward leg-clearance cap, monotone Hermite axial mapping, sampled-path endpoint repair, and independent verified channel-family backoff. Actual retained factors are reported in Performance. Width and length may be reduced independently.

# v0.11.0 RC — coordinated large body morph
Separate neutral-only standard shape key. Shoulder/chest/waist/hip widths, torso depth and limb radii up to ±50%; segment lengths up to ±40%. Confirmed upright T/A-pose landmarks and ARM_CHAIN masks required. Limb sections carry their local radial shape and the arm follows shoulder displacement. Independent safety backoff is explicitly reported; requested extremes are not guaranteed. Four sampled key weights are audited, not continuous collision detection. Does not retarget skeleton or clothing.

For dense lids, choose socket anchors distributed on surrounding orbital skin, not immediately adjacent subdivided rim vertices. Tight fixed-anchor spacing can prevent safe deformation. Failed safety attempts report diagnostic reasons.

# v0.10.0 RC — eye and body details
Eye detail: explicitly register each eye socket and selected eyelid rim in Parts. The new shape-key operator changes aperture, width and cant angle per eye or both, preserving radial gap to the registered globe surface (sphere fallback only if previously selected). Geodesic support is limited to local connected skin and socket anchors/manual masks are fixed. Body detail: independent torso width/depth profiles and radial upper-arm, forearm, thigh and calf shaping use confirmed landmarks and chain weights. Standard relative keys are created at value 0. Safety backoff is explicit; values are not guaranteed on arbitrary topology. Combine keys cautiously; independent validation does not guarantee a mixed shape. New detail scopes: EYES, TORSO, LIMBS. No skeletal retarget or automatic muscle recognition.

Third iteration: broad side-of-face / upper-skull / lower-face silhouette Shape Key and bounded triangle-axis contact separation for body length. These are explicit neutral-only, non-destructive shape keys, not a continuous collision guarantee or automatic skeletal retarget.

Second iteration: real first-hit eye-surface radial gap is the default for explicit rim registration; choose sphere proxy if the selected directions cannot be resolved on the surface. Not a continuous collision certificate. Local BVH partitions are checked against the full audit in multi-asset regression. Longitudinal shape keys use bounded local strain/contact repair and require a final full audit.

# v0.9.0 RC — proportions, face profiles, explicit eyelid rim compensation
Body length is exported as a standard relative Shape Key at value 0; confirmed upright ankle/knee/pelvis/neck/shoulder landmarks and two ARM_CHAIN shoulders are required. This is not a new skeletal rig; ordinary shape key and part tracking limitations apply. Face profiles combine eligible numeric actions transactionally. Eye rim compensation is opt-in, neutral registration of 6–256 selected rim points separate from socket anchors; bounded sphere-relative gap restoration, not true collision detection. Modifier/shape-key eyes are refused. Manual weights, protection, socket anchors and neutral geometry are retained. Correction is skipped with active ordinary shape keys or physical-volume mode. Repeated BVH queries cache two coordinate-identical results.

Bust support: set the head-region fraction to exclude neck/shoulders before registering a head-only mesh (default 1.0 preserves legacy). Facial quality mode enables regional contact recovery and polishes after contact repair; it does not alter manual weights.

# v0.8.0 RC — multi-model quality refinement
Optional Advanced Morph > Face boundary polish. Restricted to facial-only AUTO controls; pins strong influence, manual masks, stationary points and protection. Accepts bounded displacement smoothing only when roughness improves, strain limits pass, and no new BVH candidates arise relative to the input. Head-only numeric movement now uses an explicit head-scale reference. See multi-model CI for results; not a guarantee of anatomical correctness.

# v0.7.0 RC — numeric shape controls
23 registered-landmark actions; absolute relative-to-rest axis adjustments, not cumulative. Face moves use estimated face span; body moves use model height. Optional torso X/Y reciprocal scaling preserves core width×depth product, not physical volume. Quintic structural transitions. No weight writes. Confirm front direction. Apply-on-confirm dialog, not live dragging.

# v0.6.0 RC — structure scale
Opt-in in Advanced Morph > precise solver > structural section scaling; confirm HEAD/WAIST/PELVIS_VOLUME on an upright body. Broad X/Y/Z scale consumes only eligible AUTO controls, leaving manual masks and old masters unchanged unless enabled. Simultaneous torso scales interpolate across core sections instead of adding overlapping masks. Regional contact rollback remains discrete; no continuous collision guarantee.

# Character Kit v0.5.1 RC — native Blender solver revalidation

294/294 Python tests passed. Exact final_solver.py (SHA-256 verified) passed four native solver checks in Blender 4.5.0 and 5.3.1 on GitHub Actions. The 5.3.1 synthetic 61,316-vertex / 121,498-triangle stress check also passed: old global multiplier 0.01995849609375, new 1.0; unrelated-region RMS target error 0.0; local RMS error 0.0164701991. Extreme case total compute time about 2.45 seconds. Partial collision repairs are retained when protected contacts cannot be fully removed. This is an RC: complete add-on registration, UI, Windows and original character model regression were not executed this run. The full source was not uploaded to the public main branch; CI ran only the exact solver and test fixtures. See TEST_REPORT.txt for scope and logs. The three optional constraint features remain disabled by default.

---

# Character Kit v0.5.0 RC — constraint solver update

Validation: 281 existing Python tests plus 10 new synthetic geometry tests passed. Blender runtime, GUI, native BVH, Windows and user models were not available for execution. This is a release candidate, not a verified final release. The historical 800-case benchmark was not rerun.

Back up your .blend, disable the old add-on, install the new ZIP, exit the wizard and reset to neutral. Existing manual weights and registered pivots are retained. For Adaptive masters with strain protection enabled, localized edge/triangle area projections and local displacement backtracking run automatically when the old guard restricts the target.

Under Morph > Advanced Morph Settings > Precision Solver, independently enable surface frame, enclosed volume or new overlap repair at neutral. These are off by default for backwards compatibility. Surface frame transports generated unparented detail R/S axes, and attempts display-only delta rotation; translation remains in master coordinates. Axis-angle display is unsupported. Volume uses signed enclosed volume only for closed oriented manifold shells, skips intentional volume/scale operations, and reports residual error. Overlap repair compares nonadjacent BVH overlap pairs with neutral, tries local correction before global fallback, and reports unresolved contacts. Limits: 250,000 triangles / 2,000,000 returned pairs. Existing contacts, adjacent triangles, continuous collision, other objects, independent shape keys and final modifier output are excluded. Disable live mode for heavy meshes and use Refresh. See Performance and Memory for diagnostics. Global multiplier 100% does not mean every vertex exactly matches the requested target.

The original high-density ear case, native display gizmo, and Blender integration remain unverified. A new Blender smoke script is provided in the development archive. No new arbitrary three-layer hierarchy or physical tissue simulation is claimed.

Historical notes follow.

---

# Character Kit v0.4.2 — full-body precision refinement

Back up your project, install this ZIP, exit the wizard, and reset to neutral. Under Morph > Additional pivots and weights, use **neck and lower-body continuous-weight repair** (목·하체 연속 웨이트 보정) for existing upright-body masters. It preserves existing pivot positions and manual groups; uncertain chains are retained rather than silently replaced. New full-body registration can use the neck/lower-body chain toggle. Head-only registration is excluded.

Under automatic details, enable the two-stage engine, surface following and strain protection. Secondary generated handles can be configured as SCALE, ROTATION or FREE; the center of rotation/scale is transported to the primary-deformed pivot while input axes remain body-local. This is not full oriented-frame transport. Primary deformation is guarded before residuals and cached. The strain guard now attempts local, seam-aware displacement regularization only where original movement is present and protection allows it; it accepts only safe candidates closer to the requested coordinates than the original global limit. Global limiting remains a fallback. Existing ADAPTIVE masters with the guard enabled may evaluate differently: save a backup before updating.

Face proposal coverage is computed separately from broad body masks. The explicit advanced mesh overlap diagnostic compares nonadjacent triangle BVH overlap candidates against neutral, excluding shared vertices and recognized seam adjacency, and is limited to 45,000 triangles. It does not resolve collisions or certify a collision-free surface. Existing manual weights and topology remain intact. High-density slender ear triangles still need improvement; see TEST_REPORT.txt for actual validation and limitations. No Windows or user-specific model verification.

Historical instructions below; the v0.4.2 notes supersede earlier conflicting descriptions.

---

# Character Kit v0.4.1 — precision deformation stabilization

Back up the project, install the ZIP, exit the wizard and reset to neutral. For an existing arm with incomplete support, use Morph > Additional pivots and weights > automatic arm pivot/weight repair. Use the keep-pivots variant if the original positions must be preserved. Manual groups are not replaced. Under automatic detail controls, explicitly select the two-stage precision engine and enable the distortion guard. Existing masters keep their prior mode and guard settings until changed. The guard can reduce the entire requested displacement; the applied fraction is shown under Performance and Memory. It can be disabled. Full-body detail generation prioritizes a facial subset within the original caps. Additional contour-only generation remains available at neutral.

This is not an intersection or volume preservation solver. Lower-limb and neck chains, complete residual frame transport, and large-mesh performance improvements remain open. See TEST_REPORT.txt for the actual validation scope.

---

# Character Kit v0.4.0 — Adaptive Morph Engine

Back up your project and install the ZIP. Existing masters keep the legacy engine. Exit the wizard, reset to neutral and open Morph → automatic detail generation. Generate details if none exist, then select the two-stage precision engine (2단계 정밀 적용). Keep surface following enabled. Use primary handles first, followed by independent G adjustments of the generated surface handles. Switch back to the legacy engine at neutral if needed.

The new opt-in engine evaluates the primary structure first, then applies residual translations of connected generated SURFACE handles. A supported triangle and its changing normal determine displayed detail pivot offsets (vertex fallback for unstable triangles). Automatic contour masks use temporary soft eye/lip guards; raw paint is unchanged. Residual smoothing is screened by edge and local triangle area distortion. Curvature ranks existing anatomical proposals; it is not a new anatomy recognizer. Duplicate testing includes opposite directions, another amplitude, a moved primary anchor, and local maximum response errors. Deleted anchor references are cleaned. Presets store engine mode; missing newly generated unedited details can be restored to neutral in compatible presets, but unknown/deleted IDs, missing primary/manual controls or different engines are rejected. Primary deformation results are cached during secondary adjustments.

Limitations: this is not a complete three-layer anatomical engine, a true enclosed-volume or collision solver, or full frame transport for arbitrary detail rotation/scale; unsupported advanced transforms use the legacy engine. Windows and the user's own models were not tested. Cache reuse was verified, not end-to-end FPS or memory gains.

Historical usage below.

---

# Character Kit v0.3.1 — facial contour and cheek refinement

- Scale facial spacing and local weight radii from the registered face landmarks rather than whole-body dimensions.
- Add eleven three-anchor surface-patch recipes for the upper jawline, jaw angle, lower/front/outer cheek, below the cheekbone, inner cheek, temples and upper chin.
- High density can also split suitable existing contour paths at 25/50/75 percent.
- New generation scopes: facial contour/cheeks/jaw, jaw-focused, and cheek/cheekbone/temple-focused.
- Interior surface candidates must be reachable from at least two local anchors; spacing and protection masks are respected.
- Store local face scale and spacing for new details and reuse face scale in weight regeneration. Existing controls and weights remain unchanged.
- Existing generated points are checked for spacing. Changed settings or previously budget-limited candidates may allow new distinct additions.

## Workflow
Back up the project, install the v0.3.1 ZIP, exit the wizard, and reset to the neutral shape in Object Mode. Use DIRECT blending. In Morph > Automatic detail controls, select the desired face scope and density, analyze candidates, then generate. Existing registered points need not be rebuilt. Move the new SURFACE controls with G and the desired axis. Remove generated details only if you intend to discard the generated controls and their manual edits. Add missing primary landmarks if candidate generation skips a region.

The existing control and per-pass limits remain. More controls may require additional memory and processing. Rule-based refinement is not automatic anatomical recognition, skeleton generation, collision prevention, or a guarantee of artistic quality. Tested in Blender 5.3.1 Linux, not the user's Windows environment or actual project mesh. Some peak edge-strain measurements are higher despite greater coverage; see verification report.

---

# Character Kit v0.3.0 — automatic detail controls

## Automatic secondary controls
Analyze registered landmark locations and regions, connected mesh paths, the symmetry plane, existing influence and protection masks. A conservative library of 33 landmark relationships proposes local surface controls. This is rule-based refinement, not learned anatomical recognition or automatic skeletal rigging.

### Workflow
1. Back up the existing Blender project and install the v0.3.0 ZIP. Existing registered controls do not require re-registration.
2. Exit the registration wizard. In Object Mode, reset to the neutral shape with no mixed shape keys.
3. Open Morph > Automatic detail controls (자동 세밀 피벗 생성). Select All/Face/Body and Light/Balanced/High density.
4. Analyze candidates; this does not modify controls or weights. Generate to add the proposed controls and weights.
5. The original controls, hand-painted weights, topology, Basis and UVs are preserved. Use the region filter to edit new local SURFACE controls.
6. Remove generated detail controls to delete only those automatically created controls (including any edits made to them); dependency checks can block removal.

### Limits
Light/Balanced/High limit a generation pass to 24/48/80 new controls. Total control cap is 160; meshes with at least 50,000 vertices are limited to 32 additions per pass. Actual counts depend on valid connections, spacing, registered landmarks and protected areas. Repeated generation excludes existing candidate keys. The DIRECT blend mode is required; an existing BALANCED mode is not automatically changed. Uncertain and disconnected regions are skipped rather than filled with arbitrary pivots. This is not a guarantee of anatomical placement or bilateral symmetry on every custom model.

### Verification
Blender 5.3.1 Linux runtime; 248 standalone tests, 14 previous Blender integration scripts, five new generation tests and 16 native UI states passed. New tests created 118 controls and exercised 236 moves successfully, with 30 existing-motion comparisons within 1e-8 absolute tolerance. No user-specific Windows or custom model validation. Test fixtures are excluded.


---

# Character Kit v0.2.9 — further evaluation optimization

## v0.2.9 — eye center confirmation fix

The ORBIT (eye center) landmark keeps the exact position of the preview when confirmed, even with surface snapping enabled. Surface vertices are still chosen for weight generation, not for relocating the pivot. Other surface landmarks keep their existing snap setting. To repair an existing misplaced pivot, reset morphs, then use Adjust Pivot to 3D Cursor and regenerate its weights if needed, or delete that eye-center pair and register it again. Existing pivots are not automatically moved.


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
