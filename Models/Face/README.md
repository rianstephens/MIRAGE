# Face landmarks and face-gradient DR (MediaPipe Face Landmarker) - optional

MIRAGE uses MediaPipe's Face Landmarker network to get 478 3D landmarks of a face: the 468-point canonical face mesh plus 10 iris points. The landmarks drive the face-gradient DR (section 4).

## 1. Get the model

```
uv run Models/Face/fetch_face_onnx.py
```

The script downloads `face_landmarker_Nx3x256x256.onnx` from the `weights` release of [yakhyo/mediapipe-face-mesh-onnx](https://github.com/yakhyo/mediapipe-face-mesh-onnx), verifies its SHA-256, runs it with onnxruntime on the face in `test.jpg`, draws the landmarks (`face_check.png` in the work directory) and copies it to `MIRAGE Unity/Assets/Resources/Models/Face/` (ONNX files are not part of the repository).

The graph is a PyTorch port of Google's `face_landmarks_detector.tflite` from the Face Landmarker task bundle, exported to ONNX (opset 17, float32). The float16 weights of Google's file are read as float32; no quantization is added. The port reports 6e-4 px agreement with the TFLite model. Model and port are licensed under Apache-2.0. Google's [model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) reports 3.24% mean absolute error of the inter-ocular distance for one pass on a detector crop.

## 2. Tensors

| Tensor | Shape | Content |
| --- | --- | --- |
| `input` | `(N, 3, 256, 256)` | RGB face crop in [0, 1] |
| `landmarks` | `(N, 478, 3)` | x and y in crop pixels (0 to 256), z relative depth on the same scale (smaller is closer) |
| `score` | `(N, 1)` | Face presence logit; apply a sigmoid for a probability |

Landmarks 0 to 467 follow MediaPipe's canonical mesh topology. Landmarks 468 to 472 are one iris and 473 to 477 the other, each ordered centre, right, top, left, bottom.

The crop must follow MediaPipe's ROI rule: a square with 1.5 times the long side of the face box, rotated so the eye line is horizontal. The model tolerates about 10% shift or scale error and 8 degrees of roll. The network contains no face detector. The ROI can come from the face keypoints (nose, eyes, ears) of the pose model or from BlazeFace (`face_detection_short_range.onnx` in the same release).

## 3. Checks

1. `fetch_face_onnx.py`: SHA-256, ONNX checker, op list, presence on the test face (0.997) and on random input (0.0005), all landmarks inside the crop.
2. Unity (menu **MIRAGE > Validate > Face landmarker GPU check**, or batch mode `-executeMethod Mirage.Validation.FaceLandmarkerGpuValidation.RunBatch`): Inference Engine imports the file and runs it on the GPU. Landmarks agree with onnxruntime within 0.07 px and with the Inference Engine CPU backend within 1e-4 px; a black image scores 0.000.

All 13 op types of the graph (Add, Cast, Concat, Constant, ConstantOfShape, Conv, Identity, MaxPool, PRelu, Pad, Reshape, Slice, Transpose) are supported by Inference Engine 2.6.1. The importer warns that the MaxPool attribute `ceil_mode` is unsupported; the graph uses the default value 0, so the warning has no effect.

## 4. Face-gradient DR

The face card is the face counterpart of the bone card ([Models/Pose/README.md](../Pose/README.md)). It sets opacity, blur and outline per face region. The DR blends smoothly from region to region.

![Face regions and the DR field for mouth = 1](face_regions_preview.png)

### Setup

1. Get the ONNX with `fetch_face_onnx.py` (section 1). The pose model (YOLO26n-pose) is also required: faces are found from the nose and eyes of the tracked poses.
2. The `PoseEstimation` prefab contains a child `FaceLandmarks` with `FaceRunner`. Both scenes use this prefab. To add the child again, use **MIRAGE > Setup > Add face landmarks to the pose prefab** (batch mode: `-executeMethod Mirage.Setup.FaceSetupMenu.AddFaceStageBatch`). Without the ONNX the runner switches itself off and the card is not offered.
3. Press Play. On the second page of the class column (**Body Parts >**, or **Bones, Face >** without a body part model) tick **Face (gradient)**.

### Using the card

The card shows a front view of the face. The person's left (L) is on the right, as on the bone card.

1. Click regions to select them (clicks add to the selection; **All** / **None**). Selected regions get a yellow border. Regions with DR turn orange.
2. Set the DR of the selected regions with the opacity/blur graph and the outline slider. **Reset** removes their DR.
3. **Fade** sets how much of each region is used for the gradient into its neighbours. At 100% the DR changes continuously from region centre to region centre. At lower values each region keeps its own DR further out and the transition gets narrower.

The ten regions are Forehead, Left brow, Right brow, Left eye, Right eye, Nose, Left cheek, Right cheek, Mouth and Chin. Regions without DR count as 0. Presets store the face DR in their own `face` section (fade and the regions with DR). Opacity on a face region inpaints the whole person, as opacity on bones does.

### How the field is computed

1. `build_face_regions.py` defines the regions in the texture (UV) layout of MediaPipe's canonical face model. Eyes, brows, nose and mouth are their contours widened by a margin (0.09, 0.06, 0.03 and 0.08 of the eye span). The remaining skin is split into forehead (above the brows), chin (lower part between lip and chin) and the two cheeks (split at the midline). The script stores a signed distance field per region (128 x 128 texels) and the inradius of each region in `MIRAGE Unity/Assets/Resources/Models/Face/FaceRegions.bytes`. The mesh files come from the MediaPipe repository at a pinned commit (Apache-2.0) and are checked by SHA-256. A rerun reproduces the file byte for byte.
2. Each frame, `FaceRunner` cuts a rotated square crop per face out of the camera frame (`CropFaces` kernel). The crop comes from the face landmarks of the previous frame. Without landmarks it comes from the pose: side 4.19 and centre 0.51 eye distances below the eyes, the eye distance estimated from the eyes and from the nose. The landmark model runs on all crops in one batch, in parallel with the other models. Landmarks are smoothed with a One Euro filter per face.
3. After the bone field of the frame, `RasterizeFaces` draws the 898 triangles of every face mesh onto the pixels of its person (closest triangle wins). `ShadeFaces` interpolates the UV of each pixel, samples the region distances and evaluates the field. It writes the maximum of bone DR and face DR into the shared field, so the Opacity, Blur and Outline effects need no change.
4. Field per pixel in region r (the region with the smallest distance s): the boundary value J is the mean DR of the regions that meet at the nearest boundary (weights exp(-distance / 0.02 UV)). From the boundary inwards the DR ramps from J to the region's own value: g(x) = x (2 - x), x = min(1, D / (fade x inradius)). D is half the difference between the distance of the nearest other region and s. D is 0 exactly where the owning region changes, so the field has no seams. `FaceRegions.Evaluate` (C#) is the CPU reference of the kernel; `build_face_regions.py` contains the same formula for the previews.

`FaceRunner` settings: `MaxFaces` (4, at most 8), `MinPresence` (0.5), `KeypointConfidence` (0.4, nose and eyes of the pose), `BoundarySoftness` (0.02 UV), One Euro filter parameters and `MaxMissedFrames` (5).

### Limitations

- A face is only found for a person with a tracked pose whose nose and both eyes are visible, or whose face was found in the previous frame. Persons without a pose get no face DR.
- The crop is planned from the previous frame, so fast head movements can lose the face for a frame. The pose crop then finds it again.
- Strongly turned faces: the model still returns all 478 landmarks, but the hidden half of the mesh is estimated. Only the closest triangle per pixel is drawn.
- The field is drawn on all pixels of the person's mask inside the face mesh. A hand of the same person in front of the face gets the face DR.
- Frame time on the target hardware has not been measured.

## 5. Checks of the face-gradient DR

1. Unity (menu **MIRAGE > Validate > Face DR checks (CPU, GPU field, face runner)**, or batch mode `-executeMethod Mirage.Validation.FaceDrValidation.RunBatch`):
   - CPU: every region contains its anchor landmark, the person's left is on the right, each region reaches its own DR at its centre, the boundary between mouth (1) and cheek (0) has 0.45, a shorter fade never gives less DR, and the largest step between neighbouring samples (1/16384 UV) on 18 lines across the face is 0.0022. Crops, the crop from the pose and face presets round-trip.
   - GPU: `RasterizeFaces` and `ShadeFaces` on two synthetic faces of two persons (one rolled, one with presence 0.5) agree with `FaceRegions.Evaluate` within 1e-5 DR and 5e-4 px outline. Coverage equals a CPU rasterization; pixels of the other person and of the background stay unchanged.
   - Face runner on `test.jpg` (crop kernel, model graph, readback, crop to image transform): landmarks within 0.11 px of onnxruntime, presence 0.997.
2. `Tests/Validate-PresetsUi.ps1` checks the face card in the UI code: DR reaches the face runner, the pose stage runs, the effects read the field, opacity inpaints the person, presets round-trip, and a face preset is rejected without the face model. PowerShell 7 executes it; Windows PowerShell 5.1 only compiles it.
