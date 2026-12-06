# v0.7.0-alpha release notes

Version `v0.7.0-alpha`, 2026-12-06, **source-only pre-release**.

[繁體中文完整改版說明](https://github.com/NewYAWARA/ai-vector-cleanroom/blob/v0.7.0-alpha/release/RELEASE_NOTES.md)

## What changes in this release

This release follows `v0.6.0-alpha`. Its focus is to remove some of the redrawing and reselecting a designer does after opening `working.svg`. Each item below names the designer action it may save. These are results of program checks and measurements on synthetic test images. **They have not been confirmed in Illustrator, and no designer timing has been done**, so they do not establish any amount of time saved.

### 1. Source-confirmed rectangles arrive as native `<rect>` elements

The default geometry level is now the new `regular` level. A traced flat rectangle, a rounded rectangle with four equal corners, or a stadium with fully round ends becomes one native `<rect>` when the original pixels confirm that shape and the change passes the program's per-change checks. The element keeps its object name, fill and stacking position.

- Designer action it may save. To change a corner radius, or to resize without distortion, the designer used to select the traced path, read its bounds and corner radius, redraw it with the Rectangle or Rounded Rectangle tool, restore fill and stacking, and delete the trace. Now the SVG already contains a rectangle with editable width, height and corner radius. Whether Illustrator imports it as a Live Shape whose corners can be edited directly has not been confirmed in the application.
- When it applies. Only when the original is fully opaque, the background is white or near white, and the background setting is not `keep`. Transparent PNGs and images on dark or colored backgrounds skip this step and give the previous output.
- Outlines without enough evidence keep the previous drawing. When part of the edge was measured and the outline is close to a rectangle, the handoff page adds a read-only note ("possibly a rectangle (or rounded rectangle), not applied"). Converted objects carry a note that they were regularized from source evidence.
- To get the previous output, choose `conservative` when rerunning in the workbench, or pass `--geometry conservative` on the command line. The result matches the `v0.6.0-alpha` default. An older result whose report records no level still shows `conservative`, and a rerun does not silently switch it to another level.
- Measurements (machine metrics). On the 118 public synthetic test images, 20 traced shapes became native `<rect>` elements, 3 corner-radius tasks moved from "needs redrawing" to "direct edit", and no measured task became harder. Test images with JPEG compression, blur, an off-white background or upscaling gained no conversions in this release.

### 2. One click in Illustrator no longer selects the whole artwork

Exported `working.svg`, `accepted.svg` and `draft.svg` files often had an outer group wrapping the whole artwork, so a click anywhere with the Selection tool selected everything. Exports now remove such wrapper-only groups and move the paint attributes they carried onto the objects inside. Groups with opacity, transforms, clipping, masks or filters are kept. The conversion result, the object list and saved decisions do not change.

- Designer action it may save. Entering or ungrouping a group before an individual object can be selected.
- Check (machine metric). For the exports of the public synthetic test images, renders before and after removing the wrapper are identical, with the same stacking order and effective paint.

### 3. Thin dark objects take their color from their own interior

Thin dark objects such as rings, letters and outlines used to have their color pulled toward the lighter antialiased edge, and identical objects could get different colors depending on their size. Each traced path now chooses its color from its own visible interior pixels. Edge transition colors, gradient bands, and cases where a change would make the color less accurate keep the original color.

- Designer action it may save. Select Same Fill picks up all pieces of the same object, so one recolor replaces several.

### 4. Curve refitting no longer depends on machine load

Curve refitting used to stop after 45 seconds, so on a busy machine it could stop early and the same image could produce files with different anchor counts. This step now stops only at a fixed number of probes and writes the same file however busy the machine is. The report also records why the step stopped.

- Designer action it may save. Converting again because two runs differed, then comparing them to decide which one to keep.

### 5. Whole-image cleanup keeps the designer's marks

After Clean up the whole image (`自動整理整張圖`), simplified objects used to return to Review, so marks such as Manual were lost. All marks now carry over unchanged. Marks changed while the cleanup was running are carried into the new version as an unsaved draft.

- Designer action it may save. Finding and marking objects again after cleanup.

### Other changes

- Some distance calculations are faster. Conversion output is byte-identical.
- A development tool, the designer-action ruler (`tests/run_designer_benchmark.py`), estimates on synthetic test images how many clicks each object needs, whether it can be edited directly, and whether it must be redrawn. These are machine estimates based on documented selection behavior and on how the file is written, not Illustrator measurements.

## Open working.svg first after export

- **`working.svg`** contains the complete vector candidate plus an embedded raster reference that is hidden by default. It is suitable for starting manual editing, but it is not vector-only final artwork.
- **`accepted.svg`** contains only parts you accepted. All objects start as Review, so this file is blank if you export without making any decisions.
- **`draft.svg`** contains accepted parts, a raster reference, hidden candidates and location markers for redrawing. It is not vector-only final artwork either.
- The handoff package also includes lists, decision JSON and `OPEN_IN_ILLUSTRATOR.txt`. Each export is saved separately and does not overwrite a previous package.

Before finishing, remove the reference image, markers and unwanted hidden candidates; check transparency, holes, gradients and overlaps; then save as `.ai`. The tool does not write `.ai` files, and text is usually outlines; original fonts cannot be recovered reliably.

## Installing and updating

1. Prepare Windows x64 with CPython 3.12 x64, including the Python Launcher.
2. Download `AI-Vector-Cleanroom-v0.7.0-alpha.zip`, extract it to a new folder and run `setup_windows.bat`. The first installation needs internet access to install the pinned dependencies.
3. Close any old workbench that uses the same data folder, then run `工作台.bat`. The English-filename launcher `workbench.bat` behaves the same way.

The default environment is `%LOCALAPPDATA%\AI-Vector-Cleanroom\venvs\v0.7.0-alpha`. Work data stays in `%LOCALAPPDATA%\AIVC\designer4`, as in `v0.6.0-alpha`. **This release does not rerun old results automatically.** Old results and exported packages stay where they are. To convert with the new default, rerun as a new version in the workbench and choose `regular`, or drag the original image in again. Do not overwrite a program folder that is still running, and do not run two workbenches against the same data folder.

If a custom `AVC_VENV_DIR` points to an environment for another version, setup refuses to reuse it because the environment version marker differs. Clear that setting to use the new default environment, or choose a new empty folder; do not edit the marker by hand. A custom `AVC_DATA_DIR` works as before.

This release does not bundle a Python runtime. It is validated on Windows x64 with CPython 3.12.x; other platforms and Python versions have not been formally validated. The release receipt is `SOURCE_RELEASE_RECEIPT_v0.7.0-alpha.json`.

For details, see the [Traditional Chinese README](https://github.com/NewYAWARA/ai-vector-cleanroom/blob/v0.7.0-alpha/README.md), the [full Traditional Chinese guide](https://github.com/NewYAWARA/ai-vector-cleanroom/blob/v0.7.0-alpha/docs/USER_GUIDE.md), the [English README](https://github.com/NewYAWARA/ai-vector-cleanroom/blob/v0.7.0-alpha/README.en.md) and the [full English guide](https://github.com/NewYAWARA/ai-vector-cleanroom/blob/v0.7.0-alpha/docs/USER_GUIDE.en.md).

## Known limits and validation scope

- A set of shapes may be only partly converted. In a set of rays or four identical tiles, some may become `<rect>` while others are stopped by the program's checks and stay as paths, so the designer meets two kinds of object in one set. The handoff page currently says nothing about the stopped shapes.
- When two shapes of very similar color were merged into one by the tracer and the merged result happens to be a rectangle, it also becomes a `<rect>` and carries the "regularized from source evidence" note. The merge existed in earlier versions and is not caused by this release, but the note may suggest that the shape has no problem.
- Rectangles that sit on another color (for example, bars on a colored panel), circles and ellipses remain paths in this release. Parts hidden under upper objects are not completed automatically.
- Compressed, blurred or upscaled images, and images whose edge antialiasing differs from this tool's test images (for example, scans or exports from other software), may get fewer conversions than the test images.
- Several steps other than curve refitting still have time limits, so an extremely busy machine can still make the same image convert differently.
- Text interiors, thin rays, fading tips, banding, touching edges and local colors may still need manual editing or redrawing. Hints may be missed or excessive. No hint, fewer nodes or passing machine checks do not mean the artwork is ready to deliver.
- The full local test run before release: 1277 unittest tests, 1264 passed, 13 skipped because they need private fixtures, 0 failures. Tests skipped for private fixtures do not count as passing; checks for the public commit are those of its CI run.
- **There is still no Illustrator import or finishing validation, and no controlled designer timing.** Test counts and the machine metrics above are not quality scores or time-saving percentages.
