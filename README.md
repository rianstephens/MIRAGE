# MIRAGE: Enabling Real-Time Automotive Mediated Reality

[![Paper](https://img.shields.io/badge/Paper-ACM%20CHI%2026-blue)](https://doi.org/10.1145/3772318.3791195)
[![arXiv](https://img.shields.io/badge/Paper-arXiv-b31b1b)](https://arxiv.org/pdf/2601.19385)
[![Video](https://img.shields.io/badge/Video-YouTube-red)](https://youtu.be/MMBduUx9ZG4)

![An illustration comparing reality (left) with an Automotive Mediated Reality (right)](./images/teaser_mirage.png)

Traffic is inherently dangerous, with around 1.19 million fatalities annually. Automotive Mediated Reality (AMR) can enhance driving safety by overlaying critical information (e.g., outlines, icons, text) on key objects to improve awareness, altering objects' appearance to simplify traffic situations, and diminishing their appearance to minimize distractions. However, real-world AMR evaluation remains limited due to technical challenges. To fill this sim-to-real gap, we present `MIRAGE`, an open-source tool that enables real-time AMR in real vehicles. `MIRAGE` implements 15 effects across the AMR spectrum of augmented, diminished, and modified reality using state-of-the-art computational models for object detection and segmentation, depth estimation, and inpainting. In an on-road expert user study (N=9) of `MIRAGE`, participants enjoyed the AMR experience while pointing out technical limitations and identifying use cases for AMR. We discuss these results in relation to prior work and outline implications for AMR ethics and interaction design.

## This fork

This repository ([rianstephens/MIRAGE](https://github.com/rianstephens/MIRAGE)) extends MIRAGE with fine-grained **diminished reality (DR) of people** and **live use in a Meta Quest 3 / 3S** headset:

| Feature | What it does | Model (optional) | Details |
|---|---|---|---|
| **Body region DR** | Opacity, blur and outline per body region (head, arms, legs, glasses, shirt, shoes, shorts; regions of Rixen et al., CHI '21), set with a 2D opacity/blur graph and an outline slider | SCHP (LIP) or SegFormer-B0 (ATR) | [Models/SCHP/README.md](Models/SCHP/README.md) |
| **Bone-gradient DR** | Opacity, blur and outline per bone of the skeleton (head, chest, belly, upper arms, forearms, hands, thighs, shins, feet) that blend smoothly into each other over the body, e.g. no DR at the head, full DR at the belly, none at the legs | YOLO26n-pose, optional RTMW-m for hands and feet | [Models/Pose/README.md](Models/Pose/README.md) |
| **Face-gradient DR** | Opacity, blur and outline per face region (forehead, brows, eyes, nose, cheeks, mouth, chin) that blend smoothly into each other, e.g. full DR at the mouth fading out into cheeks and chin | MediaPipe Face Landmarker + YOLO26n-pose | [Models/Face/README.md](Models/Face/README.md) |
| **Combined DR** | Body regions, bone gradients and face gradients work at the same time; per pixel and effect the stronger DR wins. Blur and opacity on the same region now combine (before, the blur hid the opacity). | – | [Effects](#available-effects) |
| **Live Quest 3 / 3S** | The headset's front camera is the input (Passthrough Camera API over Meta Horizon Link); the DR video is shown in the headset, registered to the world; the DR settings are changed on the PC screen (or in the headset with a controller) | – | [Meta Quest 3 / 3S over Link](#meta-quest-3--3s-over-link-vr-scene) |
| **Gaussian splat person** | A 3DGS scan of a person stands still on the floor in front of the viewer; it is composited into the camera images, so all DR effects process it like a physical person | – | [Gaussian splat person](#gaussian-splat-person) |
| **Resolution profiles** | Low / Medium / High / Ultra for camera, displayed image and DR masks, switchable while running, with a live frame-rate readout | – | [Resolution profiles](#resolution-profiles) |

Without the optional models MIRAGE works as before; the related UI is hidden.

## Authors
[Pascal Jansen](https://scholar.google.de/citations?user=cR1_0-EAAAAJ&hl=en)* <sup>a b</sup>,
[Julian Britten](https://scholar.google.de/citations?user=yQ40eSIAAAAJ&hl=en&oi=ao)* <sup>a</sup>,
[Mark Colley](https://scholar.google.de/citations?user=Kt5I7wYAAAAJ&hl=en&oi=ao)* <sup>b</sup>,
Markus Sasalovici <sup>a c</sup>,
Enrico Rukzio <sup>a</sup>

**Authors contributed equally to this work*<br>
*a: Institute of Media Informatics, Ulm University*<br>
*b: UCL Interaction Centre*<br>
*c: Mercedes-Benz Tech Innovation GmbH*

## Start here

- **Using a prepared MIRAGE copy:** follow the [operator tutorial](Docs/OPERATOR_GUIDE.md). Open **Help & setup (F1)** to choose a recording or camera, load a starter preset, save your setup, or export support logs.
- **Preparing MIRAGE for your team:** follow [Getting started](Docs/GETTING_STARTED.md), then the [release checklist](Docs/RELEASE_CHECKLIST.md). The Unity menus under **MIRAGE > Prepare desktop**, **MIRAGE > Prepare VR** and **MIRAGE > Build** apply consistent defaults.
- **Diagnosing a problem:** see [Logging and support](Docs/LOGGING.md). Session diagnostics and presets live in the user's application-data folder; support exports contain metadata and logs, not recordings.

The repository contains no model weights, videos or prebuilt installer. You need the Unity Editor and the ONNX models below.

## Requirements

- Windows PC with an NVIDIA GPU (benchmarks below: RTX 3080 to RTX 5080)
- [Unity](https://unity.com/download) `6000.7.0f1` (Unity 6.7). The project was upgraded from `6000.2.2f1` through `6000.6.11f1`, and its assets are now saved in the 6.7 format, so older editors are not supported.
- The Unity module Android Build Support (with OpenJDK and Android SDK & NDK Tools). MIRAGE runs on the PC, but the Meta XR SDK looks for the Android SDK whenever scripts reload and shows an "Android SDK not found" dialog without it.
- Python 3 with `pip` for exporting the models to ONNX
- For the headset: Meta Quest 3 or 3S, a Link cable, the Meta Horizon Link PC app (see [Meta Quest 3 / 3S over Link](#meta-quest-3--3s-over-link-vr-scene))

## Models

MIRAGE runs ONNX models with Unity Inference Engine (`com.unity.ai.inference` 2.6.1). **ONNX files are not part of the repository** (`*.onnx` and their `.meta` files are git-ignored): export or download them, copy them into the Unity project (anywhere below `Assets`, e.g. next to the runner in `Assets/Resources/Models/...`), then assign each one to the **Model Asset** field of its object below the `Models` object in every scene you use.

| Model | Used for | Needed | Object in the scene | How to get it |
|---|---|---|---|---|
| YOLO26s-seg (Ultralytics) | Object detection and instance segmentation (every effect) | **Required** | `YOLO` | [below](#object-detection-and-segmentation-yolo) |
| Depth Anything 3 Small (`DA3-SMALL-504`) | Relative depth: distance ranges of effects, distance labels | Optional (effects apply by class without it); see [Known issues](#known-issues) | `DepthAnything` | [below](#depth-estimation-depth-anything-3) |
| MI-GAN | Inpainting: *Remove*, *Opacity*, *Outline only*, *Scale down*, region, bone and face opacity | Required for removal / opacity | `MI-GAN` | [below](#inpainting-mi-gan) |
| SCHP (LIP), or SegFormer-B0 (ATR) | Body region DR | Optional | `PartParsing` | [Models/SCHP/README.md](Models/SCHP/README.md) |
| YOLO26n-pose (Ultralytics, COCO-17 keypoints) | Bone-gradient DR | Optional | `PoseEstimation` | [below](#pose-yolo26-pose) |
| MediaPipe Face Landmarker (478 landmarks) | Face-gradient DR | Optional (needs the pose model) | `PoseEstimation/FaceLandmarks` | [Models/Face/README.md](Models/Face/README.md) |
| Moebius | Inpainting quality comparison (local Python server, not ONNX) | Optional | – | [Models/Moebius/README.md](Models/Moebius/README.md) |

Check each model's licence before use; the Ultralytics YOLO models are AGPL-3.0 (stated in their ONNX metadata).

### Object detection and segmentation (YOLO)
`YOLOSegmentationRunner` (`OutputFormat = Auto`) supports Ultralytics YOLO26 / YOLO27 segmentation exports, both NMS-free end-to-end (`end2end=True`, output `(1, 300, 38)`) and dense (`end2end=False`, output `(1, 116, 8400)`):

```python
from ultralytics import YOLO
YOLO("yolo26s-seg.pt").export(format="onnx")   # or export(format="onnx", end2end=False)
```

The runner reads the candidate rows back without waiting for the GPU and selects the detections on the CPU (`CandidateSelector`: score threshold, score order, NMS for dense exports); the masks of the selected detections stay at prototype resolution and the instance shader upsamples them per pixel. **MIRAGE > Validate > Detection selection** compares the detections and the instance buffer with the previous GPU graph (`Functional.NMS`, full-resolution masks) on frames of a test video (`Models/YOLO/extract_test_frames.py`).

For an `800×800` model (e.g. `yolo27l-seg`) set `Input Width` and `Input Height` on the `YOLO` object to `800`. See the [Ultralytics documentation](https://docs.ultralytics.com/tasks/segment/).

Multi-object tracking uses [ByteTrack](https://github.com/penspanic/ByteTrack-CSharp) (included in `Assets/ByteTrack-CSharp/`); enable `Allow 'unsafe' Code` in `Edit > Project Settings > Player > Other Settings`.

### Depth estimation (Depth Anything 3)
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) Small, exported with [Depth-Anything-3-Onnx](https://github.com/devin-lai/Depth-Anything-3-Onnx):

```bash
pip install -r requirements.txt addict safetensors
python export_onnx.py --model depth-anything/DA3-SMALL --process-res 504 --output DA3-SMALL-504.onnx
```

DA3-Small gives **relative depth**, not metres; distance labels show `(relative)`. With depth disabled (or not loaded), effects apply by class alone.

### Inpainting (MI-GAN)
[MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN): clone the repository, replace `scripts/create_onnx_pipeline.py` with [Models/MI-GAN/create_onnx_pipeline.py](Models/MI-GAN/create_onnx_pipeline.py), and follow the developers' ONNX export instructions.

The MI-GAN runner inpaints contextual crops around the selected objects (overlapping crops are merged), keeps the model's aspect ratio and composites a full-frame overlay. `Dilation Pixels` and `Feather Pixels` control the mask edges. `EnableTemporalStabilization` (default on) applies a motion-compensated temporal filter against frame-to-frame GAN shimmer; `EnableTemporalReuse` (experimental) reuses a cached fill when the background is static.

The optional `MoebiusRunner` uses the official Moebius diffusion model through a local Python process for quality comparisons (not real time); **MIRAGE > Inpainting** switches a Pipeline between MI-GAN and Moebius.

### Body parts (SCHP / SegFormer)
SCHP (most accurate, 267 MB) or SegFormer-B0 (several times faster, coarser). Both map onto the same body parts, so presets work with either. Export, checks (`Models/SCHP/check_schp_onnx.py`) and settings: [Models/SCHP/README.md](Models/SCHP/README.md).

### Pose (YOLO26-pose)
```python
from ultralytics import YOLO
YOLO("yolo26n-pose.pt").export(format="onnx")   # NMS-free end2end output (1, 300, 57)
```

End-to-end and dense pose exports with the 17 COCO keypoints are detected automatically; `n` (12 MB) is enough for the skeleton. Copy the file to `Assets/Resources/Models/Pose/yolo26n-pose.onnx` and assign it to `PoseEstimation`. Then remove the TopK at the end of an end-to-end export: the GPU TopK of the Unity Inference Engine takes 15 of the model's 19 ms, and `PoseRunner` ranks the rows on the CPU instead (the runner logs a hint for an uncut model):

```bash
uv run --with onnx python Models/Pose/strip_pose_topk.py
```

Check a file (and see the poses it finds in an image):

```bash
python Models/Pose/check_pose_onnx.py path/to/yolo26n-pose.onnx path/to/image.jpg
```

### Pose (RTMW whole-body)
Optional. RTMW-m measures where the hands and feet end, so the hand and foot bones follow the fingers and toes. Without it, they extend the forearm and shin. Download, verify and copy the ONNX export from OpenMMLab (Apache-2.0, 129 MB) and compare it with onnxruntime on `test.jpg`:

```bash
uv run Models/Pose/fetch_rtmw_onnx.py
```

The script writes `Assets/Resources/Models/Pose/rtmw-m_wholebody_256x192.onnx` and runs `Models/Pose/split_rtmw_convs.py` on it. That script splits the three 7x7 convolutions of the head over their input channels; the output is the same within 3e-7, and RTMW takes 7.4 instead of 9.9 ms on an RTX 5090. The pipeline adds `WholeBodyRunner` to `PoseEstimation` when that file exists. In Unity, **MIRAGE > Validate > Whole-body keypoints (RTMW hands and feet, GPU)** compares the Unity graph with onnxruntime.

## Scenes

| Scene (`Assets/Resources/Scenes/Pipeline/`) | Use |
|---|---|
| `Desktop UI` | Settings UI on the monitor, input from a webcam, a video or an external texture. Recommended first. |
| `Desktop` | Effects are set by hand in the Inspector. |
| `VR` | Prepared for the **Meta Quest 3 / 3S over Link** (live headset camera, DR in the headset). **MIRAGE > Prepare VR > In-vehicle windshield** switches it back to the in-vehicle study setup. |

### Preparing a scene
1. Open the scene.
2. Select the `CameraInput` object:
   - webcam: **Refresh Camera List**, select the webcam, untick **Use Debug Video Input**;
   - video: add the video to the `VideoPlayer` child (runtime video controls are included);
   - external texture or Unity camera: `UseExternalTextureInput`, with `ExternalSourceTexture`, `ExternalSourceCamera` or `SubmitExternalFrame(...)` (CAVE virtual cameras, stereo rigs, Spout/NDI feeds).
3. Below `Models`, assign the ONNX files to the **Model Asset** fields (see [Models](#models)). In `Desktop UI` and `VR` the `PartParsing` and `PoseEstimation` objects are already in the scene; in other scenes drag `Assets/Resources/Models/SCHP/PartParsing.prefab` and `Assets/Resources/Models/Pose/PoseEstimation.prefab` below `Models`.
4. Press Play and set the effects in the UI. **ESC** opens and closes the settings; closing applies and remembers them. Presets store everything, including body regions, bones and face regions.

For dual-viewpoint / multi-occupant CAVE setups configure `SecondaryViewpoints` on `Pipeline` (one shared perception pass, per-viewpoint effects), or one `Pipeline` per feed with explicit `sourceInput` and `postProcessorsRoot` (`RegisterAsGlobalInstance = false` on secondary inputs).

The pipeline processes one immutable camera snapshot per iteration. With `Run As Sequence` off, segmentation, depth, pose and face landmarks run concurrently on that snapshot; body parts, object depth, the bone and face field and inpainting follow. The previous complete frame stays visible during processing, and newer camera frames replace older unprocessed ones.

## DR of people

### Body regions
In the class column, switch to the second page (**Body Parts >**) and tick a region. Its card shows a 2D graph (x = opacity DR, y = blur DR, each 0 to 1; click or drag) and an outline slider (0 to 50 px). Regions the assigned model cannot predict are hidden. Details: [Models/SCHP/README.md](Models/SCHP/README.md).

Opacity on a body region removes the whole person from the inpainting model's input, so the fill comes from the background around the person and never from neighbouring regions (arms, neck, feet). Only the selected region shows the fill.

### Bone gradients
On the same page tick **Bones (gradient)**. The card shows a front-view skeleton (the person's left is on the right):

1. Click bones to select them (clicks add to the selection; **All** / **None**). Selected bones are outlined, bones with DR turn orange.
2. Set the DR of the selected bones with the opacity/blur graph and the outline slider. **Reset** removes their DR.
3. **Fade** sets how much of each bone is used for the gradient into its neighbours: 100% = the DR changes continuously from bone centre to bone centre.

Bone opacity inpaints every person in the frame and redraws each person pixel with its DR. The fill shows only where the field has DR, and a redrawn pixel keeps the frame's colour: effects write in the sRGB encoding of the overlays (`OutputColor` in `SegmentationCommon.hlsl`). Bones without DR therefore look unchanged on the desktop and stay outside the DR patches in the headset.

Bones without DR count as 0, so setting only **Belly** to opacity 1 gives: head 0, chest centre 0, chest/belly joint 0.5, belly centre 1, pelvis 0.33, thighs 0. Each joint takes the mean DR of the bones meeting there, and along each bone the DR ramps from the joint value to the bone's own value at its centre, without hard edges (largest step between neighbouring pixels in the checks: 0.054). Poses are tracked and smoothed over frames (One Euro filter) and assigned to the segmented persons; persons without a pose get no bone DR. Model, settings and limitations: [Models/Pose/README.md](Models/Pose/README.md).

### Face gradients
On the same page tick **Face (gradient)**. The card shows a front view of the face with ten regions (forehead, brows, eyes, nose, cheeks, mouth, chin; the person's left is on the right). Selection, the opacity/blur graph, the outline slider, **Fade**, **All** / **None** / **Reset** work as on the bone card. Regions without DR count as 0, so mouth 1 fades out into cheeks, nose and chin. Faces are found from the poses (nose and eyes) and tracked with the face landmarks. Face DR and bone DR share one field; per pixel the stronger DR wins. Setup, the field and limitations: [Models/Face/README.md](Models/Face/README.md).

### Parameter space
For optimisation studies, such as human-in-the-loop Bayesian optimisation, the DR of people has 98 parameters. The table leaves out the effects of the whole person class (opacity, blur, Kuwahara, colour, outline and inpainting on the person card).

| Mechanism | Items | Parameters | Total |
|---|---|---|---|
| Body regions | 7: head, arms, legs, glasses, shirt, shoes, shorts | opacity, blur and outline per item | 21 |
| Bones | 15: head, chest, belly, left and right upper arm, forearm, hand, thigh, shin and foot | opacity, blur and outline per item, one fade | 46 |
| Face regions | 10: forehead, left and right brow, eye and cheek, nose, mouth, chin | opacity, blur and outline per item, one fade | 31 |

Opacity and blur range from 0 to 1 in steps of 0.01 (blur 1 is a Gaussian sigma of 16 px). Outline ranges from 0 to 50 px in whole pixels. Fade ranges from 0.1 to 1. Presets store all 98 values (`MiragePresetStore`).

A Gaussian process needs about 10 evaluations per dimension ([Loeppky et al., 2009](https://doi.org/10.1198/TECH.2009.08040)). A headset session gives about 40 to 60 judgements, so an optimisation should use 4 to 8 parameters. Use one mechanism per study, because the three mechanisms overlap and the stronger DR wins per pixel. Fix the outline at 0 and the fade at 1, tie left and right items, and keep the items the research question targets.

### Random allocation
**DR: Random** in the [headset options](#headset-options) draws a random point of this space for the regions, bones and face regions the scene offers (`RandomDr`). It leaves all outlines at 0, so it draws 66 of the 98 parameters: opacity and blur per item and the two fades. Each parameter is applied with probability p (`ResolutionPanel.RandomDrProbability`, default 0.5). An applied parameter gets a level drawn uniformly from its steps: opacity and blur 0.01 to 1, fade 0.1 to 1. A parameter that is not applied has no DR, and a fade that is not applied stays at 1. Each press uses a new seed. The seed is logged (`[MIRAGE RANDOM_DR]`) and names the result (`Random DR <seed>`), so **Save preset** in the help window (F1) can keep it. Every parameter takes the same two draws in a fixed order, so a seed gives each parameter the same level in every scene and for every p. Raising p only adds parameters. **DR: Reset** removes all effect cards, including cards that Random did not create.

### Preference BO
The preference study finds the bone DR a participant prefers with preferential Bayesian optimisation. The participant sees two copies of the [Gaussian splat person](#gaussian-splat-person) side by side, each with a different DR, and presses **X** (left controller) for the left person or **A** (right controller) for the right person. The next pair follows. Both copies go through the pipeline like physical people.

The space `opacity12` has 12 parameters (`PreferenceSpace`, `PreferenceBO/mirage_pbo/space.py`): an opacity DR and a gradient fade for each of six body regions. Every bone of a region gets the region's opacity and fade.

| Region | Bones | Opacity | Fade |
|---|---|---|---|
| head | head | 0 to 1 | 0.1 to 1 |
| torso | chest, belly | 0 to 1 | 0.1 to 1 |
| arms | left and right upper arm and forearm | 0 to 1 | 0.1 to 1 |
| hands | left and right hand | 0 to 1 | 0.1 to 1 |
| legs | left and right thigh and shin | 0 to 1 | 0.1 to 1 |
| feet | left and right foot | 0 to 1 | 0.1 to 1 |

The fade parameters are named `<region>_fade`. Opacity 0 is no DR and 1 removes the region. The fade sets how much of each half bone ramps into the neighbouring joint value. The field shader reads one fade per bone (`BoneValues.w` in `BoneDrField.compute`). The fade starts at 0.1 because the shader treats smaller fades as 0.1. Blur, outlines, body region DR and face DR stay off during the study.

The hands and feet are separate regions. YOLO26n-pose has 17 COCO keypoints, which end at the wrists and ankles. RTMW-m ([Jiang et al., 2024](https://arxiv.org/abs/2407.08634), OpenMMLab, Apache-2.0) adds 21 keypoints per hand and 3 per foot. YOLO pose still finds and tracks the persons, because RTMW is a top-down model that needs a person box. RTMW runs on each tracked person's box and gives the hand end (the wrist plus twice the offset to the centroid of the finger keypoints) and the foot end (the mean of the toe keypoints). Without RTMW, or when its keypoints score below 0.3, the hand extends the forearm by 0.74 of its length and the foot extends the shin by 0.25 ([Winter, 2009](https://doi.org/10.1002/9780470549148)). Setup: [Pose (RTMW whole-body)](#pose-rtmw-whole-body).

The BO service (`PreferenceBO/`, Python, [BoTorch](https://botorch.org/)) models the choices with a Gaussian process preference model (`PairwiseGP`, probit likelihood, Laplace approximation). The first max(4, 12) = 12 pairs come from a scrambled Sobol design. Every later pair maximises the expected utility of the best option (EUBO, [Lin et al., 2022](https://proceedings.mlr.press/v151/lin22a.html)). The service draws which option appears on the left from the session seed. It logs every pair, choice, response time and estimate to `PreferenceBO/logs/<time>_<participant>_seed<seed>.jsonl` (ignored by git). In simulated sessions (`mirage-pbo simulate`, seed 1, probit noise 0.1), the estimate lay 0.116 after 60 comparisons and 0.098 after 100 comparisons from the simulated optimum (RMS distance as a share of each range). A random point lies 0.41 from it. A session therefore has 100 trials by default.

Run a session:

1. Start the service: `cd PreferenceBO`, then `uv run mirage-pbo serve` ([uv](https://docs.astral.sh/uv/) installs Python 3.12, PyTorch and BoTorch on the first run).
2. Open `VR Study.unity` (or the VR scene) and press **Play**. Set the participant code, seed and number of trials on the **Preference Study** object (defaults: P00, a new seed per session, 100 trials).
3. In the [headset options](#headset-options), press **Pref. BO: Start**. The two persons appear 2.5 m in front of the viewer, 1.2 m apart (`SplatPerson.PairDistanceMeters`, `PairSpacingMeters`). To put them elsewhere, press **Splat: Floor**, point a controller at the floor and pull the trigger: the pair's centre moves there, facing you. Press **Floor** again to end the placement mode. **Move here** returns to the placement in front of you. A prompt 0.15 m above their heads asks for the choice after 2 s of viewing; it follows the pair when you move it and scales with distance, so it covers no body region (`PreferenceStudy.MinViewSeconds`). Between pairs both persons disappear for 0.75 s (`BlankSeconds`). The arrow keys choose on the PC.
4. While the study runs, the settings panel shows a bone card with every bone at full opacity. These values switch the field effects on; each person's DR replaces them. **Pref. BO: Stop** ends the session early. At the end the console shows the estimated optimum (`[MIRAGE PBO]`), and the effect setup is reset.

Each detected person gets the DR of the copy whose projected centre is nearest to its bounding box centre (`PreferenceSpace.Side`). Persons further than half the copy distance from both copies, such as the experimenter, get no DR. The status line in the headset options shows the persons matched to each side (in stereo each copy appears once per eye). The choice log records these counts, so trials in which a copy was not detected can be excluded.

## Meta Quest 3 / 3S over Link (VR scene)

MIRAGE runs on the PC. The headset is connected with a Link cable; its left front colour camera is the input (Meta [Passthrough Camera API](https://developers.meta.com/horizon/documentation/unity/unity-pca-overview/), `PassthroughCameraAccess` from MRUK), and the DR video is shown in the headset.

### One-time setup
1. **Headset:** Horizon OS v74 or newer.
2. **PC:** install the Meta Horizon Link app (v2.1+). Its runtime version (**Settings > About**) must not be older than the Meta SDK in the project (`com.meta.xr.sdk.core` / `com.meta.xr.mrutilitykit` **207.0.1**); with a newer SDK than runtime, OpenXR fails with `Display_Initialize: unknown error`.
3. In the Link app: **Settings > General**: set Meta Quest Link as the **active OpenXR runtime**. **Settings > Beta**: turn on **Developer Runtime Features** and **Passthrough over Meta Quest Link**. **Settings > Developer**: turn on **Spatial Data over Meta Quest Link** (depth for placing the DR patches over the passthrough). If these toggles are missing, check that the headset is in Developer Mode or look under the other of the two menus. Restart Unity afterwards.
4. In Unity: let the Package Manager resolve the Meta packages, then run **Meta > Tools > Project Setup Tool** for Windows and apply the fixes (OpenXR with the Meta XR feature; the Oculus Touch and Meta Quest Touch Plus controller profiles are already enabled).
5. Copy the ONNX files into the project and assign them in `VR.unity` (see [Models](#models)).

`VR.unity` is already prepared. **MIRAGE > Prepare VR > Quest headset** re-applies the setup at any time: headset camera as the only input (test video and webcam off), pose model below `Models`, the DR video visible everywhere with soft edges, black around it, resolution profiles, and the settings on the PC screen.

### VR Study scene
`VR Study.unity` holds only what the [preference study](#preference-bo) needs: the Quest camera input and XR rig, YOLO segmentation, depth, pose with RTMW whole-body, MI-GAN inpainting, the output, the headset options (resolution, splat placement, **Pref. BO: Start / Stop**) and the **Preference Study** object. Body part parsing, face DR and the FPS and debug overlays are removed. **MIRAGE > Prepare VR > VR Study scene** rebuilds it from `VR.unity` (batch: `-executeMethod MirageStudyScene.BuildBatch`), so run it again after changing the VR scene.

### Each session
1. Connect the cable, put the headset on and start Link.
2. Open `VR.unity` and press **Play**. The DR video appears in front of you, registered to the world: the camera pose of each displayed frame is used, so the video stays in place while you move your head despite MIRAGE's latency.
3. Change the DR on the **PC screen** (Unity Game view, mouse): **ESC** opens the settings, **ESC** again applies them. The headset shows only the DR video and updates immediately. Maximise the Game view or drag its tab out for a bigger window.

### Controls
| Input | Action |
|---|---|
| ESC (keyboard) | Open / close the settings (closing applies them) |
| F2 | Move the settings between the PC screen and the headset |
| B (right controller) or ☰ (left controller) | Open / close the settings |
| Trigger (settings in the headset) | Point at the panel with a controller, click and drag |
| Mouse, arrow keys, Enter/Space; Xbox controller (left stick, A, B) | Operate the settings |

### Headset options
Below the settings panel (open the settings with Esc in the Game view, B on the right controller or ☰ on the left one). The box has two columns: resolution, DR patch margin and DR patch fade on the left, view, settings location and eyes on the right. On a small Game view the box shrinks to fit below the settings panel; if it is still too small, the box moves up over the bottom edge of the panel.
- frame rate and latency of the pipeline;
- a live thumbnail of the raw camera image with the camera status (`Receiving W×H`);
- **View: Black / Passthrough / DR patches**. **Black** shows the DR video on black and always works. **Passthrough** shows the headset's own passthrough around the DR video (`OVRPassthroughLayer` underlay). **DR patches** shows the passthrough everywhere and the DR video where the DR changed the image ([below](#dr-patches-over-passthrough)). Over Link the Passthrough Camera API may stop delivering images while passthrough is shown (the DR video then turns black); the thumbnail shows whether the camera still delivers images;
- **DR patch margin -/+** and **DR patch fade -/+** for the DR patches view;
- **Settings: PC screen / Headset** (same as F2);
- **Eyes: Mono / Stereo**: one camera for both eyes, or one camera per eye ([below](#mono-and-stereo)). Like the resolution, the choice applies the DR settings and restarts the scene;
- **Splat: Off / On / Move here / Floor**: a Gaussian splat scan of a person on the floor in front of you ([below](#gaussian-splat-person));
- **DR: Random / Reset**: **Random** replaces the effect cards with a random allocation of the person DR space without outlines ([below](#random-allocation)), and the line beside it shows the seed and the number of applied parameters. **Reset** removes all effect cards. Both keep the layers and model update rates and apply at once;
- **Resolution** (below).

### DR patches over passthrough
**View: DR patches** shows the headset's own passthrough everywhere and covers it with the DR video where the DR changed the camera image, plus a margin. Unchanged areas keep the sharpness, frame rate and latency of the headset's passthrough.

How the patches are found (`PassthroughPatchMask` on the projection surface, `PassthroughPatchMask.compute`):
1. After each published frame, the layers of the output canvas (inpainting, image effects, effect overlays) are composited over the camera frame. A pixel counts as changed where the composite differs from the camera frame by more than the threshold (0.01) in a colour channel. The mask has one texel per frame pixel (`BlockPixels` 1). When margin plus fade exceed 64 texels, the mask uses larger blocks so that the next passes search at most 64 texels.
2. Each texel gets its Euclidean distance to the nearest changed texel (two separable passes, exact up to the search radius; CPU reference `PatchMaskGeometry`). The mask is 1 up to the margin and falls linearly to 0 over the fade width. A patch therefore follows the outline of the changed pixels at a constant distance. With margin 0 and fade 0 it covers exactly the changed pixels. Margin and fade are angles of the camera's horizontal field of view.
3. The projection shader multiplies the alpha of the DR video by the mask. Where the alpha is 0, the passthrough underlay is visible.

How the patches are placed (`QuestPassthroughCameraInput`, `VideoProjectionSurface` in camera-ray mode, `CameraRayGeometry`):
1. MRUK gives the camera pose at the capture time of each frame, in the XR tracking space. MIRAGE converts it to world space with the parent of the XR camera (`TrackingSpace`, found automatically). After the first 90 frames the log compares this pose with the XR camera over 30 frames (`Camera pose vs XR camera: ... cm median`). More than 20 cm means the two use different spaces, and the patches cannot line up.
2. The image lies on a grid of camera rays (33 x 19 vertices for a 16:9 frame) from MRUK's lens model: focal length, principal point, the sensor crop of the delivered size and MIRAGE's centre crop.
3. In the Passthrough and DR patches views, each ray is cast against Meta's environment depth (MRUK `EnvironmentRaycastManager`, Depth API) when the frame arrives. Its vertex is placed at the measured distance. Rays without a hit take the distance of the nearest ray with a hit. At depth edges, far vertices next to a near surface take the near distance: an arm keeps its own distance up to its edge, and the stretch to the wall behind it lies outside the arm, in the patch margin if there is one.
4. Both eyes then see each pixel where the camera saw it. In the synthetic check (`Tests/Validate-Projection.ps1`), points on an arm at 0.45 m appear within 0.004 degrees of the real point for both eyes. On a surface at a fixed 2 m they are 3.8 and 5.4 degrees off.

Over Link, depth needs **Spatial Data over Meta Quest Link** in the Link app (see [Meta Quest 3 / 3S over Link](#meta-quest-3--3s-over-link-vr-scene), step 3). The settings panel shows the state under the camera thumbnail, e.g. `Placement: Depth-aligned: 590/627 rays hit, 1.2 ms`. Without depth (toggle off, Black view, or `AlignToDepth` off) the image lies at the surface's viewing distance (2 m in VR.unity). `GridColumns` (32) and `MaxDepthMeters` (8) on `QuestPassthroughCameraInput` set the grid density and the longest distance.

Settings: **DR patch margin -/+** (0 to 15 degrees, default 0.5) and **DR patch fade -/+** (0 to 10 degrees, default 0.5) in the headset options, in steps of 0.25 and remembered. The threshold (0.01) is on `HeadsetView`. Study logs record the view and these settings (section `headsetView`).

Choosing the margin: a patch shows the camera image of the published frame at its capture pose. During the pipeline latency, a moving person keeps moving in the passthrough. The margin has to cover this movement (angular speed x latency). A person walking across the view at 1 m/s and 2 m distance moves 28.6 degrees per second; at 150 ms latency the margin needs 4.3 degrees. The headset options show the latency. A larger margin hides more motion and shows more camera image around the patch. A margin of 0 to 0.5 degrees keeps a patch at the size of the DR change (e.g. a body part); while it moves, the live passthrough shows at the patch edge for the duration of the latency. Effects that change pixels outside the segmentation, such as the inpainting's `Dilation Pixels` and `Feather Pixels`, are part of the change and stay inside the patch.

Limitations:
- A person who moves further than the margin during the latency appears twice: live in the passthrough and inpainted in the patch.
- Colour, exposure and sharpness of the camera image differ from the headset's passthrough, so patch edges can be visible. The fade softens the transition. Apps cannot read the passthrough image, so MIRAGE cannot match the colours.
- A patch shows the camera image at capture time. A moving arm or person is ahead of its patch by the pipeline latency; only still objects line up exactly. The margin covers the motion.
- Depth edges are resolved to one grid cell (about 2 degrees with 32 columns); next to an edge a patch can be off by up to the parallax between the two distances. Thin objects (fingers) and objects closer than the depth map reaches can get the distance of what lies behind them.
- Without depth the patches lie at the viewing distance. Objects at other distances are then off by the parallax between camera and eye, several degrees for an arm.
- Effects that change pixels by less than the threshold (e.g. blur on uniform areas) leave holes in a patch. The margin closes holes up to twice its size.
- Images of CPU effects that do not cover the whole output (e.g. labels) are not part of the mask; they are visible inside patches.
- Over Link the Passthrough Camera API may stop delivering images while passthrough is shown. The view then shows the passthrough without DR. Check the camera thumbnail after switching.
- Untested in the headset: frame time, the visibility of patch edges, camera images over Link with passthrough on, and the depth placement (environment raycasting over Link, its CPU time per frame and depth noise).

Other Meta passthrough features do not provide this. [Surface-projected passthrough](https://developers.meta.com/horizon/documentation/unity/unity-customize-passthrough-surface-projected-passthrough/) shows passthrough inside app geometry; it cannot erase or move real objects, and Meta marks it as deprecated from SDK v83. MIRAGE places the patches with the [Depth API](https://developers.meta.com/horizon/documentation/unity/unity-depthapi-overview/) through MRUK's environment raycasting; Meta XR SDK v207 supports it over Link with Spatial Data over Meta Quest Link.

### Mono and stereo
**Mono** (default) uses one front camera (`Camera` on `QuestPassthroughCameraInput`, left by default) and one projection surface that both eyes see. The surface is placed with that camera's pose, lens model and depth. A pixel then lines up for both eyes only where the measured depth is correct. A depth error e for an object at distance d shifts the object by about b·e/d² radians for an eye at distance b from the camera. The left camera sits in front of the left eye, so b is small for the left eye. The right eye is about one interpupillary distance (6.3 cm) away: an arm at 0.5 m with 10 cm depth error is 1.4 degrees off for the right eye. The Quest 3S has no depth sensor; its depth of near objects is coarse, so in mono the patches line up with the left eye and not with the right one.

**Stereo** (**Eyes: Stereo** in the headset options) runs both front cameras. Each eye sees the image of the camera in front of it, placed with that camera's own pose, lens model and depth, as the headset's own passthrough does. Remaining depth errors are then scaled by the small camera to eye distance for both eyes.

How it works:
1. `QuestPassthroughCameraInput` opens one `PassthroughCameraAccess` per camera. When the left camera delivers an image, it waits up to `StereoWaitSeconds` (30 ms) for the right one. It then stacks both images in one frame (`StereoCompose.compute`, `StereoLayout`): the left camera in the bottom half, the right camera in the top half. `MirageResolution` doubles the image and mask heights, so each eye keeps the profile's size.
2. The pipeline processes the stacked frame once. Tracking, temporal inpainting and the effects run unchanged.
3. The projection surface shows the bottom half to the left eye only. A copy of it (`VideoProjectionSurface.CreateEyeCopy`) shows the top half to the right eye only (`_UvRect` and `_Eye` in `FeatheredProjection.shader`, Single Pass Instanced and multiview). Each surface has its own anchor, camera-ray grid and depth rays per frame.
4. Both surfaces share one patch mask, built once per frame. Its margin stays within each eye's image (`_Bands` in `PassthroughPatchMask.compute`).

Approaches considered:

| Approach | Right eye lines up | Cost | Decision |
|---|---|---|---|
| Constant offset of the right image | at one distance only | none | rejected: the parallax depends on the distance of each object |
| Denser grid or filtered depth (mono) | better, not exact | CPU | rejected as the fix: near depth on Quest 3S stays coarse; still useful in both modes |
| Warp the left image to the right eye with depth | same depth error as mono | GPU | rejected: no gain over mono, plus holes where the left camera sees nothing |
| Two pipelines, one per camera | yes | about 2x all model work and memory | rejected: twice the model work of the chosen approach |
| Side-by-side frame through one pipeline | yes | 1x fixed-size models | rejected: each eye gets half the width in the square model inputs |
| **Stacked frame through one pipeline** | **yes** | 1x fixed-size models, 2x image and per-person work | **chosen** |

Cost of stereo compared with mono:
- two camera streams over Link;
- twice the pixels in the camera copy, masks, effects and output;
- models with a fixed input size (YOLO 640, Depth Anything) run once per frame on the stacked frame, so each eye gets less of their input: 2/3 of the mono width for 4:3 cameras (Low to High), 1/2 for 1:1 (Ultra). Small or distant persons are detected less reliably;
- per-person models (SCHP, pose, face) run for each person in both images;
- two sets of depth rays per frame (the placement status shows the time per camera).

Choose **Mono** on slower PCs or when the frame rate in the headset options drops. The choice is remembered (`MIRAGE.Stereo`); `DefaultStereo` on `MirageResolution` sets the default. Other inputs (webcam, video, CAVE) always run mono.

Stereo limitations:
- Untested in the headset: whether Link delivers both camera streams at the same time, and the frame rate. If the right camera delivers no image, both eyes see the left camera (mono), the camera status adds `(right camera missing)` and the log explains it.
- The two cameras are not synchronised by MIRAGE. The right image can be up to one camera frame older than the left one. Each image is placed with its own capture pose, so only moving objects show the difference.
- Each image is segmented on its own. A person detected in one image and missed in the other is erased for one eye only.
- With mask blocks larger than one pixel (margin plus fade above 64 pixels), a patch can reach up to one block into the other eye's image at the row where the two images meet, which is the top or bottom edge of the camera view.

### Resolution profiles
Choosing a profile applies the DR settings and restarts the scene with the new sizes; the choice is remembered. The default and *Custom* sizes are on the `MirageResolution` component of `Pipeline`.

| Profile | Camera | Displayed image | DR masks (edge sharpness) | Intended for |
|---|---|---|---|---|
| Low | 640×480 | 640×480 | 320×240 | laptops, older GPUs |
| Medium (default) | 1280×960 | 1280×960 | 640×480 | – |
| High | 1280×960 | 1280×960 | 960×720 | sharper DR edges |
| Ultra | 1728×1728 requested | 1728×1728 | 1152×1152 | fast GPUs (e.g. RTX 4090 / 5090) |

The pipeline uses the camera's aspect ratio, so the whole camera view is used. The model inputs (YOLO 640, MI-GAN 512, SCHP 473, pose 640) are fixed by the ONNX exports and do not change. Meta's documentation lists **1280×1280** as the largest Passthrough Camera API image; an unavailable size falls back to the next lower one, so Ultra may receive 1280×1280 and upscale it (the camera status shows the received size). Choose the profile by the frame rate shown. Link compression also limits sharpness; the Link app's render resolution (**Settings > Graphics**) can be raised if the GPU allows.

### Field of view and limits
- **The DR video covers one front camera's view, not your whole view.** The Passthrough Camera API gives apps the two front colour cameras only (Quest 3S: two 4 MP colour cameras; the four tracking cameras are not accessible; MIRAGE uses one in mono and both in [stereo](#mono-and-stereo)); the headset's own wrap-around passthrough is not available to apps. Enlarging the projection would only magnify the same image and break the registration with the real world. Full wrap-around DR needs other hardware (e.g. a video see-through headset with full-view camera access such as the Varjo XR-4, or a 360° camera).
- MIRAGE's latency (several frames) is visible as lag against the headset's passthrough; moving persons near the edge of the DR video or of a DR patch can appear twice for a moment (the patch margin reduces this, see [DR patches over passthrough](#dr-patches-over-passthrough)).
- The camera sits a few centimetres from the eyes. With depth placement each pixel lies where the camera saw it, so near objects line up for both eyes; without depth they show parallax. The projection uses MRUK's lens model (focal length, principal point, sensor crop).
- Camera images stay on the PC (Meta: images sent to the host over Link do not leave it).

### Gaussian splat person
A Gaussian splat (3DGS) scan of a person can stand in the room in front of you. The DR effects then process it like a physical person, and physical people in the room are processed at the same time.

Setup:
1. Put a `.ply` or `.spz` splat file into `MIRAGE Unity/Assets/StreamingAssets/Splats/`. With several files, the first by name is used. `Source` on the `SplatPerson` component (created at runtime on the `QuestPassthroughCameraInput` object) can name another file or folder.
2. Optional: add per-file settings next to the file as `<file>.mirage.json`:
   ```json
   { "frontYawDegrees": 158.1, "importScale": { "x": 1, "y": -1, "z": 1 }, "floorCropMeters": 0.09 }
   ```
   - `importScale` (default (1, -1, 1)) converts the y-down axes of most 3DGS captures to Unity's y-up axes without mirroring.
   - `frontYawDegrees` turns the person about the vertical axis so that their front faces you when placed.
   - `floorCropMeters` removes the splats lower than this above the scan's lowest splat. Most scans include a disc of the floor the person stood on; without the crop it appears as a rug under the feet and stays visible when the DR erases the person. The feet then stand on the room's floor. 0 keeps all splats.
3. Unity must run on Direct3D 12, because the splat renderer needs compute features that Direct3D 11 lacks. The project lists Direct3D 12 first for Windows (**Project Settings > Player > Windows > Other Settings > Graphics APIs**). Restart Unity once after pulling this change.

The folder `StreamingAssets/Splats/` is in `.gitignore`. A splat scan identifies the person. Get their consent before scanning and using it, keep it on the local machine, and do not commit or share it.

Use: **Splat: Off / On / Move here / Floor** in the [headset options](#headset-options). **On** places the person on the floor 1.5 m in front of you, facing you. The person stays at that spot in the room while you walk around it. **Move here** places it in front of you again. **Floor** switches the placement mode: each trigger press with a controller pointing at the floor (up to 8 m away, `SplatPerson.MaxPlacementMeters`) puts the person, or the pair's centre, at that point, facing you. The status line beside the buttons shows the number of splats, the height and the distance, or why the splat is not shown. The choice is remembered (`MIRAGE.Splat`).

How it works (`SplatPerson`, `QuestPassthroughCameraInput`, `StereoCompose.compute`):
1. The headset never draws the splat. For each camera frame, MIRAGE renders the splat from that camera's capture pose and lens (an off-axis frustum from MRUK's lens model) with [aras-p/UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) v2.0.0 (MIT).
2. The kernel `ComposeSplat` composites the render into the camera image before the pipeline. In stereo, each camera image gets the render from its own camera.
3. Segmentation, body parts, pose, face, depth and all effects then process the virtual person with the camera's latency and resolution.
4. The DR patch mask counts the person's pixels as changed, so the DR patches view shows the processed person over the passthrough.
5. Environment depth does not see the virtual person. Each vertex of the camera's ray grid takes the distance of the nearest splat centre that projects to it (up to 32,768 centres with opacity of at least 0.5, read from the .ply), where the person is nearer than the room. The person's pixels are then projected onto its own surface, so it stays on the floor when you move. A .spz file uses a vertical cylinder around the person (its height and horizontal radius).
6. When needed, `SplatPlyPrepare` loads a prepared copy from `Splats/.mirage-cache/`. The copy applies the floor crop and sets infinite opacity values to opacity 1. Some exporters write fully opaque splats as +infinity, and the renderer rejects such files ("Invalid or unrepresentable values").

Limitations:
- The person is drawn over the camera image. A physical person or object between you and the virtual person does not hide it.
- Lighting and colours are those of the scan, not of the room.
- The surface is sampled at the ray grid (32 columns by default). Within a grid cell the distance is interpolated, and at the silhouette the near distance extends one vertex outwards. With a .spz file the cylinder places the person's pixels nearer than the body surface, by the gap between cylinder and body (0.31 m at the chest of the validation scan, cylinder radius 0.38 m), and the person moves against the floor when you move.
- Recentering the headset moves the tracking space and the person with it. Use **Move here** afterwards.
- Untested in the headset: Direct3D 12 with Link, the Passthrough Camera API and Inference Engine, and the frame time of the splat renders. If the headset or the camera fails under Direct3D 12, move Direct3D 11 to the top of the Graphics APIs list. The splat status then reports that it needs Direct3D 12, and everything else works as before.

### In-vehicle VR (windshield)
For the in-vehicle study setup (**MIRAGE > Prepare VR > In-vehicle windshield**): the DR video is only visible through the `Front Glass Placeholder` (stencil):
1. Set up passthrough for your XR headset (depends on the XR system).
2. Match the `Front Glass Placeholder` to your vehicle's windshield (ideally replace it with a 3D model of the windshield using the same material and shader); run the scene to align it with the real world.
3. Move the `Camera Input` object (green gizmo) to the position of the real windshield camera.
4. Set the `VideoProjectionSurface` field of view to your camera's field of view (ideally covering the whole windshield) and adjust the viewing distance if needed.
5. Document the adjustments; they only need to be done once per vehicle setup.

## Available Effects
All post-processing effects are in `Assets/Resources/PostProcessing`. With a `Pipeline` in the scene each effect registers automatically; the `Desktop` scene contains all of them under `PostProcessors`.

Each PostProcessor has a `Class Settings` list: `Class ID` is the COCO class index (`Resources/Models/YOLO/coco_classes.txt`); body parts use `part * 1000` (e.g. Face = 13000, see [Models/SCHP/README.md](Models/SCHP/README.md)). Every effect has a minimum and maximum distance range. Some effects use the `Color` field as a colour, others as a packed parameter vector. Unity initialises colours as (0,0,0,0), which is fully transparent and can make an effect invisible. After changing `Class Settings` at runtime press **Update Classes**.

The names below are the conceptual labels of the paper (name in the Inspector in brackets).

### Augmented Reality Effects

| Effect Name | Description | Script(s) | Settings | Additional Info |
|---|---|---|---|---|
| Outline Overlay (Expand) | Draws a coloured outline around detected objects | PostProcessor, OutlineSegmentationShader | Class ID, Range, Color, Width | Width 0 = thin edge; > 0 = outline of that many pixels outside the region (also used by region and bone outlines) |
| Object Icon | Renders a 2D icon anchored to the object's bounding box | IconPostProcessor | Class ID, Range, Color, Location, Offset | – |
| Info Label (Text) | Displays object class name and distance as a text label | ObjectInfoPostProcessor | Class ID, Range, Color, Location, Offset | – |
| Bounding Box | Draws a rectangular bounding box around the object | BoundsPostProcessor | Class ID, Range, Color | – |

### Diminished Reality Effects

| Effect Name | Description | Script(s) | Settings | Additional Info |
|---|---|---|---|---|
| Object Removal | Removes the object visually using inpainting | MIGANRunner | Class ID, Range | Applied directly to the MI-GAN model |
| Opacity Reduction (Transparentize) | Makes the object semi-transparent | ImagePostProcessor, OpacityMaskSegmentationShader | Class ID, Range, Opacity (Color.alpha) | Requires Object Removal. Runs after blur/painterly and keeps their result, so they combine. |
| Outline Only | Removes the object interior while keeping an outline | – | Class ID, Range, Color | Combines Object Removal + Outline Overlay |
| Gaussian Blur | Applies a blur filter over the object region | GaussianBlurImagePostProcessor | Class ID, Range, Radius (Color.r), Sigma (Color.g) | Radius (0–30)*, Sigma (0–16)* |
| Scale Down Object** | Reduces the apparent size of the object | TransformPostProcessor, ImageCopyPostProcessor | Class ID, Range, Scale, Location, Offset | Requires Object Removal |
| Body region / bone DR | Opacity, blur and outline per body region or per bone (gradients) | The Opacity, Gaussian Blur and Outline effects read the body parts and the bone field | Set in the UI (region and bone cards) | See [DR of people](#dr-of-people) |

### Modified Reality Effects

| Effect Name | Description | Script(s) | Settings | Additional Info |
|---|---|---|---|---|
| Color Mask | Recolours the object using a flat colour overlay | PostProcessor, ColoredMaskSegmentationShader | Class ID, Range, Color | – |
| Painterly Filter (Style Transfer) | Applies a Kuwahara-style painterly filter to the object | ImagePostProcessor, KuwaharaSegmentationShader | Class ID, Range, Radius (Color.r), Sectors (Color.g), Strength (Color.b) | Radius (1–5)*, Sectors (4–16)*, Strength (0–255)* |
| Sprite Replace | Replaces the object with a 2D sprite prefab | BoundsPostProcessor | Class ID, Range, Color, Location, Offset, Image Prefab | Requires Object Removal |
| Scale Up Object** | Increases the size of the object | TransformPostProcessor, ImageCopyPostProcessor | Class ID, Range, Scale | Can be combined with Object Removal |
| Translate Object** | Moves the object in screen or world space | TransformPostProcessor, ImageCopyPostProcessor | Class ID, Range, Location, Offset | Can be combined with Object Removal |
| Rotate Object** | Rotates the object around its centre | TransformPostProcessor, ImageCopyPostProcessor | Class ID, Range, Rotation | Can be combined with Object Removal |

\* Assumes the Unity colour picker is set to RGBA (0–255)<br>
\*\* Requires `TransformPostProcessor` and `ImageCopyPostProcessor` with identical class settings

## Creating new Effects
Effects are C# scripts with compute shaders. `SegmentationCommon.hlsl` handles the class settings on the shader side (including body parts and the bone DR field).

- **PostProcessor (GPU):** executes a shader that adds something to the image, using the segmentation mask. Example: `ColoredMaskSegmentationShader.compute`.
- **ImagePostProcessor (GPU):** manipulates the input image using the segmentation mask. Examples: `CopySegmentationShader.compute`, `GaussianBlurImagePostProcessor.cs`.
- **CPUPostProcessor (CPU):** effects built from Unity prefabs (e.g. a bounding box); handles classes, initialisation and updates. Example: `IconPostProcessor.cs`.

## Adding new models
MIRAGE uses Unity Inference Engine (`com.unity.ai.inference` 2.6.1, formerly Sentis); see its [documentation](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/index.html) and `ModelRunner.cs`.

1. Export the model to ONNX (not all ONNX models are [compatible](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.2/manual/supported-operators.html); we cannot help with exports of other models). Add it to Unity; if no errors are shown it is most likely compatible. Note its input and output tensors.
2. Inherit from `ModelRunner` (or `InpaintingRunner`, `DepthEstimationRunner`, `SegmentationRunner`) and implement the abstract methods; `YOLORunner`, `MIGANRunner`, `DepthAnythingRunner`, `PartParsingRunner` and `PoseRunner` are examples.
3. Test it in a scene with a `ModelExecutor` (see `Scenes/Models/`), then integrate it in `Pipeline.cs`.

## Validation

- **Offline checks** (no Unity needed; PowerShell 7 executes them, Windows PowerShell 5.1 only compiles): shaders, runtime, presets, UI, usability, and the bone-gradient field — see [Tests/README.md](Tests/README.md). `Tests/Validate-Projection.ps1` checks the DR patch placement: grid, crop, hole filling, depth edges and a synthetic arm seen by both eyes, and the round margin and fade of the patch mask (also in Unity: **MIRAGE > Validate > DR patch alignment checks (lens model, depth placement)**). `Tests/Validate-PresetsUi.ps1` also checks the random allocation (66 parameters, no outlines, levels on their steps, one allocation per seed, monotone in p, an applied share of 0.5 at p = 0.5 over 400 seeds) and the Random and Reset path of the settings (also in Unity: **MIRAGE > Validate > Random DR checks**, sampler only). `Tests/Validate-BoneDr.ps1` checks the bone DR field (CPU reference of the shader): the example profile, no step above 0.1 DR between neighbouring pixels, constant DR preserved, fade, hidden hips, One Euro filter, tracking, assignment and presets.
- **In Unity (graphics device needed):** **MIRAGE > Validate > Effect colour round trip** (an effect redraws frame pixels in the frame's colour; batch: `-executeMethod Mirage.Validation.EffectColorValidation.RunBatch`), **MIRAGE > Validate > Inpainting GPU smoke tests** (batch: `Mirage.Validation.InpaintingGpuValidation.RunBatch`) and **MIRAGE > Validate > Bone DR GPU and pose model check** (compares the bone field shader with its CPU reference, and the Unity pose graph with onnxruntime on `Assets/Resources/Videos/test.jpg`, a local image with one person that you provide; skipped without it) and **MIRAGE > Validate > Face DR checks (CPU, GPU field, face runner)** (region layout, field continuity, the face field shader against its CPU reference, and the face runner against onnxruntime on the same image) and **MIRAGE > Validate > DR patch view checks (mask, layers, projection shader)** (the patch mask shader against its CPU reference, the choice of canvas layers, and the alpha of the projection shader with and without the mask) and **MIRAGE > Validate > Splat person checks (placement, rendering, compose, patch mask)** (loads the splat file, renders it from a camera in front of and behind the person, checks the floor contact, height and centre in the image, the composite in mono and stereo, the patch mask, the cylinder depth and the surface depth from the splat centres (inside the person, down to the floor, behind the cylinder at the chest), and writes `front.png`, `back.png` and `composite.png` to `Logs/SplatPersonValidation` for a visual check). `Tests/Validate-Projection.ps1` also checks the splat placement geometry and `SplatPlyPrepare`.

These checks do not replace testing a scene with the real models, recorded videos and the target hardware.

## Known issues

- **Inference Engine 2.6.1 cannot compile Depth Anything 3 into one graph:** `FunctionalGraph` compilation throws a `NullReferenceException` in `EinsumToMatMulPass` (inside the package). `DepthAnythingRunner` therefore runs the imported model as it is and compiles the pre- and post-processing as two separate graphs. Depth works. **MIRAGE > Validate > Depth Anything GPU check** reports whether the package bug is still present. [Tests/UpstreamRepro/InferenceEngineEinsum](Tests/UpstreamRepro/InferenceEngineEinsum/README.md) reproduces it without a model. It was submitted to Unity on 2026-12-08 as case IN-163064.
- **Passthrough and DR patches over Link** can stop the camera images (see [Headset options](#headset-options)).
- **Direct3D 12** is the first graphics API for Windows, for the [Gaussian splat person](#gaussian-splat-person). The [OpenXR 1.17 documentation](https://docs.unity3d.com/Packages/com.unity.xr.openxr@1.17/manual/index.html) lists DX12 for Oculus PC + Link. MIRAGE has not tested it with Link, the Passthrough Camera API and Inference Engine in the headset.
- **Ultra** requests 1728×1728, which Meta's documentation does not list (see [Resolution profiles](#resolution-profiles)).
- The managed test assemblies only execute under PowerShell 7 (`pwsh`); Windows PowerShell 5.1 compiles them.

## Upstream reports
Bugs found while building this fork were reported or fixed upstream (status on 2026-12-10: all open):

- [judah4/HSV-Color-Picker-Unity#70](https://github.com/judah4/HSV-Color-Picker-Unity/pull/70): fix `ColorPresets` leaking `OnColorsUpdated` subscriptions.
- [judah4/HSV-Color-Picker-Unity#71](https://github.com/judah4/HSV-Color-Picker-Unity/pull/71): mark `HSVChangedEvent` and `SliderOnChangeEndEvent` `[Serializable]`, so `onHSVChanged` and the sliders' change-end events show in the Inspector.
- [hustvl/Moebius#7](https://github.com/hustvl/Moebius/pull/7): keep latents in the model dtype between DDIM steps.
- [hustvl/Moebius#8](https://github.com/hustvl/Moebius/pull/8): import the FLA teacher only when flash-linear-attention is installed.
- [aras-p/UnityGaussianSplatting#231](https://github.com/aras-p/UnityGaussianSplatting/pull/231): accept infinite opacity logits in PLY files (`SplatPlyPrepare` covers this locally).
- [aras-p/UnityGaussianSplatting#232](https://github.com/aras-p/UnityGaussianSplatting/pull/232): add `GaussianSplatRenderer.RenderSplats` for custom render loops.
- [oculus-samples/Unity-MRUtilityKitSample#19](https://github.com/oculus-samples/Unity-MRUtilityKitSample/issues/19): MRUK does not connect to OpenXR when the session is not ready at `BeforeSplashScreen` (Editor over Link).
- Unity Inference Engine 2.6.1, `EinsumToMatMulPass`: see [Known issues](#known-issues).
- [boxqkrtm/com.unity.ide.cursor#49](https://github.com/boxqkrtm/com.unity.ide.cursor/pull/49): compile on Unity 6.5 and newer, which report the assembly analyzers UAC0005 to UAC0007 as errors. Until it is merged, `Packages/manifest.json` takes the Cursor package (`com.boxqkrtm.ide.cursor`) from the commit of this PR.
- Unity UI Extensions 3.0.0 does not compile with uGUI 2.6 (Unity 6.6): `UIPrimitiveBase` lacks the new `ILayoutElement.maxWidth` and `maxHeight` ([issue #534](https://github.com/Unity-UI-Extensions/com.unity.uiextensions/issues/534)). The fix is on its `development` branch, so `Packages/manifest.json` takes commit `8110e00` (3.0.1-pre.1) from GitHub. Switch back to the OpenUPM release once 3.0.1 is published.
- [GlitchEnzo/NuGetForUnity#773](https://github.com/GlitchEnzo/NuGetForUnity/pull/773): use the Unity 6.5+ assembly APIs (UAC0005, UAC0007) for plugin discovery. No effect on MIRAGE, which uses no NuGetForUnity plugins.
- [varjocom/VarjoUnityXRPlugin#15](https://github.com/varjocom/VarjoUnityXRPlugin/pull/15): fix the AR Foundation 6.7 deprecation warnings in `VarjoSessionSubsystem`.
- [oculus-samples/Unity-MRUtilityKitSample#20](https://github.com/oculus-samples/Unity-MRUtilityKitSample/issues/20): MR Utility Kit 207.0.1 `HighlightsAndShadows.shader` includes URP `Lighting.hlsl` without `Core.hlsl` and fails to compile with URP 17.7 ("unrecognized identifier 'VertexPositionInputs'"). MIRAGE does not use this shader. 210.0.0 has the same include.

## Benchmarks
Data and instructions are in the `Benchmarks` folder.

### Results
| Hardware | Segmentation ms | Inpainting ms | Depth Estimation ms | Post Processing ms | Unity FPS |
|---|---|---|---|---|---|
| 11th Gen Intel(R) Core(TM) i7-11700K @ 3.60GHz : NVIDIA GeForce RTX 3080 | 133.66 ± 33.45 | 146.78 ± 35.07 | 148.48 ± 30.99 | 0.11 ± 0.12 | 20.77 ± 10.95 |
| AMD Ryzen 5 9600X 6-Core Processor : NVIDIA GeForce RTX 4070 Ti SUPER | 75.52 ± 20.19 | 85.18 ± 19.78 | 85.30 ± 19.64 | 0.05 ± 0.12 | 28.48 ± 9.59 |
| Intel(R) Core(TM) i7-14700F : NVIDIA GeForce RTX 4080 SUPER | 88.53 ± 25.38 | 105.43 ± 28.35 | 106.90 ± 25.37 | 0.07 ± 0.10 | 28.92 ± 14.28 |
| Intel(R) Core(TM) i7-14700KF : NVIDIA GeForce RTX 4090 | 72.39 ± 15.41 | 86.41 ± 20.33 | 87.37 ± 17.93 | 0.04 ± 0.09 | 28.43 ± 12.16 |
| Intel(R) Core(TM) i7-14700K : NVIDIA GeForce RTX 5080 | 57.50 ± 15.84 | 71.87 ± 23.75 | 72.23 ± 23.20 | 0.04 ± 0.09 | 38.89 ± 17.32 |

These measurements are from September 2025, before the current YOLO26/DA3 stack, the synchronized pipeline and the body part / pose stages; rerun the benchmarks before using them to estimate current performance. In concurrent mode, segmentation and depth overlap, so adding their durations does not give an iteration's latency. The Unity FPS refers to the updated content; passthrough runs at the headset's own rate (90 Hz for the Varjo 3).

`Pipeline.PublishedFrameId`, `PublishedFrameCount`, `PublishedCaptureTime` and `LastFrameLatencyMilliseconds` expose processed-frame information; the latency is source arrival to Unity graphics-queue submission, not camera-to-display latency.

### Pipeline rate in the VR scenes
Every scene with the pipeline logs a `[MIRAGE PERF]` line every 10 s (console, and `Player.log` in a build): the rendered frame rate with its median and 95th percentile frame time, the camera frame rate, the pipeline and inpainting rates, and when each model stage of the last iteration finished. The camera rate is the upper bound of the pipeline rate (the Passthrough Camera API delivers at most 30 frames per second).

While an XR display is active, all model runners together schedule layers for at most 5 ms of main-thread time per rendered frame (`ModelRunner.FrameSchedulingBudgetMilliseconds`); the remaining layers follow in the next frame, so the headset keeps its frame rate.

Batch benchmark of **VR Study** on a test video (no headset; the camera frame has the size of the saved resolution profile, both eyes stacked in stereo):

```bash
Unity -batchmode -force-d3d12 -projectPath "MIRAGE Unity" -executeMethod Mirage.Validation.MiragePlayBenchmark.RunBatch -benchFps 90 -benchBudget 5 -logFile bench.log
```

On an RTX 5090 with the Ultra stereo profile (camera frame 1728x3456, masks 1152x2304, six persons) and bone opacity on all bones, capped at 90 frames per second: 88.5 frames per second (95th percentile 11.1 ms) and 29.2 inpainted pipeline iterations per second. **MIRAGE > Benchmark > Model GPU times** times each ONNX model and the segmentation runner. `-benchDisable WholeBodyRunner` (or another runner) measures a stage by its absence.

### How to Benchmark
1. Open one of the benchmark scenes (pre-configured to use all pipeline components).
2. Assign the models as in [Preparing a scene](#preparing-a-scene).
3. Adjust the `BenchmarkManager` in the Inspector (by default a 60-second benchmark starts on launch), or use the **Benchmark Controller** window in the `MIRAGE` menu.
4. Results are reported in the console and, if enabled, exported as `.csv` to `MIRAGE Unity/BenchmarkExports/`. `BenchmarkAutomation` automates runs.

## Expert User Study
The data from the expert user study and the evaluation script are in the `ExpertSurvey` folder. Participants' verbal feedback was transcribed with [OpenAI Whisper](https://github.com/openai/whisper).

## Statistical Analysis
The statistical analyses (benchmark and expert user study) were tested with RStudio 2026.01.0, R 4.5.2 and Rtools45.

## Citation

If you use this work, please cite it as:

Pascal Jansen, Julian Britten, Mark Colley, Markus Sasalovici, and Enrico Rukzio. 2026. **MIRAGE: Enabling Real-Time Automotive Mediated Reality.** In *Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems (CHI ’26)*, April 13–17, 2026, Barcelona, Spain. ACM. DOI: 10.1145/3772318.3791195

```
@inproceedings{jansen2026mirage,
  author    = {Jansen, Pascal and Britten, Julian and Colley, Mark and Sasalovici, Markus and Rukzio, Enrico},
  title     = {MIRAGE: Enabling Real-Time Automotive Mediated Reality},
  booktitle = {Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems (CHI '26)},
  year      = {2026},
  month     = apr,
  location  = {Barcelona, Spain},
  publisher = {ACM},
  doi       = {10.1145/3772318.3791195},
  isbn      = {979-8-4007-2278-3/2026/04}
}
```

## References

- [Unity Inference Engine](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/index.html)
- [Ultralytics YOLO](https://docs.ultralytics.com/) (segmentation, pose)
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN), [ByteTrack](https://github.com/penspanic/ByteTrack-CSharp)
- [Self-Correction-Human-Parsing (SCHP)](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing), [SegFormer-B0 clothes](https://huggingface.co/mattmdjaga/segformer_b0_clothes)
- Body regions: Rixen et al., *Exploring Augmented Visual Alterations in Interpersonal Communication*, CHI '21
- Keypoint smoothing: Casiez, Roussel and Vogel, *1 € Filter*, CHI '12, https://doi.org/10.1145/2207676.2208639
- Meta [Passthrough Camera API](https://developers.meta.com/horizon/documentation/unity/unity-pca-overview/) (MRUK `PassthroughCameraAccess`)

The UI was built using
- [Unity UI Extensions](https://github.com/Unity-UI-Extensions/com.unity.uiextensions)
- [HSV Color Picker](https://github.com/judah4/HSV-Color-Picker-Unity)

Graphics for (Replace Effect)
- https://de.m.wikipedia.org/wiki/Datei:Person_icon_BLACK-01.svg
- https://de.wikipedia.org/wiki/Datei:Car_pictogram.svg
