# Character Kit | Morph Rig v0.2.2

[한국어 사용법](README.ko.md) · [Testing](TESTING.md) · [Toolkit](../README.md)

An experimental, local-first Blender add-on for reusing custom stylized character base meshes. No AI model or online API is required. The primary tested target is Blender 5.3.1 on Linux. Back up existing .blend files and master libraries before updating.

## Install

From this directory, run `python build_zip.py` (or `python character-kit/build_zip.py` from the repository root). Install the generated ZIP via Blender Edit > Preferences > Add-ons > Install from Disk. Disable/remove older versions and restart Blender before updating. Enable Character Kit and open the 3D View sidebar with N. Current add-on labels are primarily Korean; the Korean names below help locate the controls.

## Workflow

1. In Object Mode select a single base mesh and choose **Duplicate and Register (복제하여 등록)**. This creates a master separate from the original. Hair, eyes and rigging need not be present.
2. In **Setup (등록)** start the registration wizard. Move the suggested marker with G, confirm and advance. Paired regions can be registered on both sides; the chin, nose and mouth center use single central controls. Confirmed points remain visible as smaller, non-selectable markers during subsequent steps; the current marker is larger. The panel shows a schematic for each region, plus a brief Korean placement hint. Toggle the confirmed points or guide off if needed. Ending the wizard restores ordinary selection and keeps confirmed points.
3. In **Morph (변형)** choose a working region, select a handle and use G for movement, S for scale, R for rotation where the handle type permits. Edit influence weights with the brush. Full reset requires confirmation.
4. Expand Surface Smoothing, Shape Keys, Display/Search or Advanced settings only when needed.
5. In **Parts (파츠)** select an independent mesh and attach it. For eye mode, select 6–24 eye-socket vertices on the master in Edit Mode, then attach the eye to selected vertices. This is not automatic anatomical recognition.
6. In **Library/Output (보관/출력)** save a master or character, load it, or create an independent mesh. Expand paths/presets for storage location and preset management.

## Smoothing

Local smoothing defaults to strength 0.65 and six iterations. Existing masters keep their previous settings. Shade Smooth and Subdivision preview are separate functions. Preview subdivision is non-destructive; do not apply topology-changing modifiers after registration. Excessive movement may be rejected by the quality guard. Reduce the movement and refresh.

## Recovery

- Ending the wizard keeps confirmed points, even if its temporary marker is missing.
- Identical failed live-update states are not repeatedly evaluated. Move a handle or use Refresh to retry.
- Failed preset application is designed to restore previous matrices and part offsets.
- Read the status message; use Refresh, End Registration or Finish Paint when appropriate.

## Testing and limitations

Pure Python regression tests need NumPy. Run `python -m unittest discover -s character_kit/tests -q` from this directory. The repository source includes `character_kit/RUN_BLENDER_TESTS.bat` for seven integration checks on Windows; the small installation ZIP does not include test scripts. See [testing instructions](TESTING.md).

Geometry-based landmark recommendations require manual confirmation. Keep the master topology fixed after registration. Windows manual UI interaction, extreme deformation, multi-object master registration, clothing collision, and artistic quality are not guaranteed.

GPL-3.0-or-later; see [LICENSE](../LICENSE). No private character models, artwork, project assets, credentials, generated logs or Blender binaries are included.

If the next recommendation fails after a successful confirmation, the previous point is preserved and the old preview cannot be confirmed for another region. Choose Recommend Again to resume.
