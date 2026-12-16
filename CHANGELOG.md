# Changelog

[한국어](CHANGELOG.ko.md)

## Character Kit 0.5.1 RC

- Add automatic detail landmarks, two-stage adaptive deformation, arm/neck/lower-body continuity and local strain correction.
- Add optional surface-frame rotation, closed-component volume preservation and new-intersection recovery; preserve successful partial repairs when a protected intersection cannot be corrected.
- Source-only release candidate: 294 standalone checks and native solver tests in Blender 4.5.0 and 5.3.1 were previously reported; full package integration and GUI results must be verified on the current CI commit. User-model and Windows validation remain outstanding.

## Character Kit 0.2.9

- Preserve manually placed eye-center pivots during confirmation; retain surface snapping for other landmarks.
- Add eye-center coordinate regression tests in Blender and the standalone suite.

## Character Kit 0.2.8

- Batch active-pivot comparisons, restrict quality evaluation to affected edges, reuse unchanged-coordinate round trips, and limit large-master caches.
- Preserve all 108 measured vertex arrays and all 576 recorded arm-pose metrics in local regression comparisons. One paired benchmark reduced median evaluation latency from 18.983 to 11.002 ms; batch weight rebuilding and process RSS did not improve in that comparison.
- Update bilingual documentation, lightweight ZIP builder, and 13 self-contained Blender integration checks. See [the local report](character-kit/TEST_REPORT.txt) for conditions and limitations.

## Character Kit 0.2.7

- Reuse geometry, adjacency, seam and mirror caches; restrict smoothing and quality work to relevant regions; add live update caps and cache-release controls.

## Character Kit 0.2.6

- Trace steep A-pose arm centerlines in 3D; use confirmed landmarks as a fallback and offer weight-only repair without moving pivots.

## Character Kit 0.2.5

- Improve conservative boundary-edge matching and distal arm-chain influence, including eligible small disconnected islands.

## Character Kit 0.2.4

- Refine automatic surface weights, adaptive falloff and seam continuity without welding vertices or changing UVs.

## Character Kit 0.2.3

- Add master editing and safe rebasing with unchanged topology, clean-copy recovery, centerline display, registration cancellation and removal, extra pivots and weight repair.

## Character Kit 0.2.2

- Validate each preview against its owner and logical region; invalidate stale previews on recommendation failure without discarding the previous confirmed landmark.
- Keep the active point larger than confirmed points; disable confirmation and focus until a valid preview exists.
- Improve schematic fallback and single/paired registration hints.
- Test injected recommendation failures and recovery in Blender.

## Character Kit 0.2.1

- Keep confirmed landmarks visible and temporarily non-selectable during guided registration; restore prior selection restrictions on exit.
- Add 39 cached offline anatomical schematics and short placement hints to the wizard. Optional display toggles keep the panel compact.
- Add complete schematic coverage tests, selection recovery checks and native UI drawing checks.

## Character Kit 0.2.0

- Publish the complete add-on in a dedicated source folder with Korean and English instructions, installable ZIP builder, and reproducible tests.
- Guided landmark registration, independent face/body morphing, hierarchical sockets, surface fitting, local smoothing, shape key capture and library operations.
- Consolidate release verification in a dedicated Blender 5.3.1 workflow; exclude temporary benchmarks, private assets and generated logs from the main branch.
- Preserve existing footwear and hair tools and their historical changes.

## Unreleased

- Provide paired English and Korean guides across the toolkit and bundle both languages in the Character Kit install ZIP.

- Consolidate the bilingual repository documentation and keep the existing per-tool guides and regression tests.

- Boot 2.5.0: structured starter UV atlas on both boot scripts; separate upper, sole caps, and trim charts, with matching left/right layouts. Validate UV areas and chart bounds, reject non-finite dimensions.
- Hair 1.4.0: reject non-finite reference directions and collapsed/reversing guides; reuse validated geometry in the operator.
- Viewer: avoid large spread-argument calls and handle pointer capture consistently. Add runtime UV checks.

- Boot 2.4.0: lower toe/vamp, defined waist and ankle, subtle asymmetric last, narrower sole with toe spring, thin fitted lace panels, less raised laces, restrained quarter seams and sharp sole cap boundaries. Match the plain boot geometry to the detailed version.
- Hair 1.3.0: defined Blade cross section with optional Round profile, finer tip, earlier taper and longer default sampling; preserve guide endpoints and open/closed options.
- Separate default and fitted boot samples; export orthographic three-angle PNGs and add proportion, face-area and hair-profile regression checks.
- CI is required for runtime verification; visual quality is not established by the numeric checks.

- Boot 2.3.0: rounded wider sole edge and smooth side shading, less dense panel and lace sampling, thicker arched laces with lowered ends, raised ring eyelets, clearer front panel separation.
- Hair 1.2.0: fuller taper profile, optional adaptive even-width rows with quad/triangle transitions, adjustable twist and closed-shell connectivity checks. Uniform rows remain available.
- Add real runtime checks for reduced-loop closed strips and manifold edges. Preview uses the same boot dimensions with toe seam enabled; hair closed example uses adaptive rows and 12 degree twist.

- Boot 2.2.0: rounded loft interpolation, cuff lip, sole shoulder, finer front panels, raised thicker laces and aligned eyelets.
- Hair 1.1.0: adjustable guide interpolation and taper, width-relative closed-back thickness, separated front/rear/perimeter UV islands.
- Preview renders the saved mesh corner normals and material-derived gray tones rather than flat monochrome triangles. Original edges still preserved.
- Additional regression checks; consult Actions for real runtime status. Not a guarantee of intersection-free meshes or professional art quality.

- Boot generator 2.1.0 adds independent toe/cuff fit, sole height, lace width and bar-lace pattern; each boot now has its own local pivot.
- Add editable hair strips from open guide edge chains, with independent subdivisions, taper, roundness, optional closed back and UVs.
- Extend standalone regression and headless Blender 5.3 checks; save separate boot and hair samples. See Actions for actual results.

- Boot generator 2.0.2 reuses sampled surface normals for laces, heel trim and eyelets, and avoids computing normals for zero-offset points. All 144 tested geometry configurations match the previous version exactly.
- Hair setup preserves existing materials on first run by default, with an explicit opt-in for replacing them; reject malformed hexadecimal colors.
- Add regression checks for surface sampling, first-run material policy and malformed colors. Eight standalone Python tests pass; Blender runtime is not tested.

- Organize existing scripts into footwear and hair-material folders; preserve the original tool filenames and implementation.
- Add per-folder usage notes and clarify experimental status in both root READMEs.
- Update test paths and recursive syntax checking to match the new layout.

- Validate boot mesh density and lace-row count before generating geometry.
- Remove unused geometry helpers from the plain boot script.
- Avoid building unused combined mesh buffers when generating separate objects; use a material-index lookup table.
- Preserve existing face material assignments when rerunning hair material setup, and avoid redundant color conversion and slot lookups.
- Expand geometry tests to 144 detailed-boot configurations and add invalid-input and mocked hair-material regression checks.
- Clarify setup behavior and validation limitations in both READMEs.

Historical entries above describe the verification available at the time. Current headless Blender results are reported by Actions; VRM export remains unverified.
