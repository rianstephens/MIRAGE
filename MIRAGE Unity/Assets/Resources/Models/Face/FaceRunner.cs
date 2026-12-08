using System;
using System.Collections;
using System.Collections.Generic;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// OPTIONAL face landmark stage for the face-gradient DR, the face counterpart of the bone-gradient DR (<see cref="PoseRunner"/>): DR
/// parameters (opacity, blur, outline) are set per face region and blend smoothly into each other over the face. See
/// <see cref="FaceRegions"/>. It needs the pose model: faces are found from the nose and eyes of the tracked persons and belong to them.
///
/// Model: MediaPipe Face Landmarker (478 landmarks), face_landmarker_Nx3x256x256.onnx from Models/Face/fetch_face_onnx.py. Without a
/// Model Asset the runner loads it from Resources (<see cref="DefaultModelPath"/>); without the file the stage stays off and the face
/// UI is hidden.
///
/// Per frame, only while a face region has DR (executed by the <see cref="Pipeline"/>, in parallel with pose, segmentation and depth):
/// 1. One crop per face (<see cref="FaceTracker.Plan"/>): from the landmarks of the last frame, or from the nose and eyes of the pose
///    for a new face. The crops are cut from the camera snapshot on the GPU and run as one batch.
/// 2. Landmarks and face presence are read back (one small buffer) and smoothed with a One Euro filter (<see cref="FaceTracker"/>).
/// 3. <see cref="PoseRunner.BuildField"/> calls <see cref="BuildField"/> after the bone field: the landmark mesh of every face is
///    rasterized onto the pixels of its person, and <c>FaceDrField.compute</c> writes the face DR into the same field as the bones,
///    the stronger DR wins per channel. The effects need no change.
/// </summary>
public class FaceRunner : ModelRunner
{
#region Variables
    public const string DefaultModelPath = "Models/Face/face_landmarker_Nx3x256x256";
    private const string RegionDataPath = "Models/Face/FaceRegions";
    private const string ComputeShaderPath = "Models/Face/FaceDrField";
    public const int MaxFacesLimit = 8;
    private const int RowStride = FaceRegions.LandmarkCount * 3 + 1;

    [Tooltip("Maximum number of faces that get face DR per frame (the closest ones)")]
    [Range(1, MaxFacesLimit)]
    public int MaxFaces = 4;

    [Tooltip("Minimum face presence probability of the landmark model; below it the face counts as missed")]
    [Range(0.05f, 0.95f)]
    public float MinPresence = 0.5f;

    [Tooltip("Visibility of the nose and eyes of a pose needed to look for its face")]
    [Range(0f, 1f)]
    public float KeypointConfidence = 0.4f;

    [Tooltip("Width (UV units, the face is about 1 wide) over which the DR at a region boundary follows a change of the neighbour region " +
             "(near the corners where three regions meet)")]
    [Range(0.005f, 0.1f)]
    public float BoundarySoftness = FaceRegions.DefaultBoundarySoftness;

    [Header("Temporal smoothing (One Euro filter, Casiez et al. CHI 2012)")]
    public bool TemporalSmoothing = true;
    [Tooltip("Cutoff frequency in Hz at rest: lower = steadier landmarks, more lag")]
    public float SmoothingMinCutoff = 1f;
    [Tooltip("Cutoff increase per pixel/second of landmark speed: higher = less lag on fast motion")]
    public float SmoothingBeta = 0.02f;
    [Tooltip("Frames a face keeps its last landmarks when the model misses it; its DR fades out over these frames")]
    [Range(0, 30)]
    public int MaxMissedFrames = 5;

    public int LastFaces { get; private set; }
    /// <summary>Faces drawn into the field in the last frame</summary>
    public int LastFieldFaces { get; private set; }
    /// <summary>Face tracks with smoothed landmarks in image pixels, for diagnostics and validation</summary>
    public IReadOnlyList<FaceTrack> Tracks => tracker.Tracks;

    /// <summary>Part of each region's depth used for the gradient into the neighbouring regions, see <see cref="FaceRegions"/></summary>
    public float Fade { get; private set; } = FaceRegions.DefaultFade;
    public bool UsesOpacity { get; private set; }
    public bool UsesBlur { get; private set; }
    public bool UsesOutline { get; private set; }
    public float MaxOutlinePx { get; private set; }
    public bool HasFaceDr => UsesOpacity || UsesBlur || UsesOutline;
    public FaceRegions.Data Regions { get; private set; }

    private readonly BoneDrValue[] regionValues = new BoneDrValue[FaceRegions.RegionCount];
    private readonly FaceTracker tracker = new FaceTracker();
    private readonly List<FaceRequest> pendingRequests = new List<FaceRequest>();
    private readonly Dictionary<int, Tensor<float>> inputTensors = new Dictionary<int, Tensor<float>>();
    private PoseRunner pose;

    private Tensor<float> rowsTensor;
    private AsyncGPUReadbackRequest readback;
    private bool readbackPending;
    private float[] rows, landmarks, presence;
    private double resultTime;
    private Vector2 frameSize;

    private ComputeShader shader;
    private int cropKernel, rasterizeKernel, shadeKernel;
    private ComputeBuffer cropBuffer, verticesBuffer, faceParamsBuffer, regionValuesBuffer, uvBuffer, trianglesBuffer, distancesBuffer, idsBuffer;
    private Vector4[] cropData, vertexData, faceParams;
    private Vector4[] regionData = new Vector4[FaceRegions.RegionCount];
#endregion

#region Face DR settings
    /// <summary>Sets the DR of every region (<see cref="FaceRegions.RegionCount"/> values, missing = no DR) and the fade width</summary>
    public void SetFaceDr(IList<BoneDrValue> values, float fade)
    {
        UsesOpacity = UsesBlur = UsesOutline = false;
        MaxOutlinePx = 0f;
        for (int r = 0; r < FaceRegions.RegionCount; r++)
        {
            var value = values != null && r < values.Count ? values[r] : default;
            value.Opacity = Mathf.Clamp(value.Opacity, 0f, 1f);
            value.Blur = Mathf.Clamp(value.Blur, 0f, 1f);
            value.Outline = Mathf.Clamp(value.Outline, 0f, 100f);
            regionValues[r] = value;
            UsesOpacity |= value.Opacity > 0f;
            UsesBlur |= value.Blur > 0f;
            UsesOutline |= value.Outline > 0f;
            MaxOutlinePx = Mathf.Max(MaxOutlinePx, value.Outline);
        }
        Fade = Mathf.Clamp(fade, FaceRegions.MinFade, FaceRegions.MaxFade);
    }

    public BoneDrValue GetFaceDr(int region) => regionValues[region];

    /// <summary>True if the face regions use the effect (Opacity, GaussianBlur, Outline), i.e. the effect must read the field</summary>
    public bool UsesEffect(EffectType type)
    {
        switch (type)
        {
            case EffectType.Opacity: return UsesOpacity;
            case EffectType.GaussianBlur: return UsesBlur;
            case EffectType.Outline: return UsesOutline;
            default: return false;
        }
    }

    /// <summary>True if the runner exists and has a landmark model (assigned or at <see cref="DefaultModelPath"/> in Resources)</summary>
    public static bool IsAvailable(FaceRunner runner) =>
        runner != null && (runner.ModelAsset != null || Resources.Load<ModelAsset>(DefaultModelPath) != null);

    private static FaceRegions.Data sharedRegions;

    /// <summary>Region geometry (Resources/Models/Face/FaceRegions.bytes), parsed once and shared by the runners and the face DR panel</summary>
    public static FaceRegions.Data LoadRegions()
    {
        if (sharedRegions != null) return sharedRegions;
        var data = Resources.Load<TextAsset>(RegionDataPath);
        if (data == null) throw new InvalidOperationException("Missing face regions: " + RegionDataPath + " (Models/Face/build_face_regions.py)");
        sharedRegions = FaceRegions.Parse(data.bytes);
        Resources.UnloadAsset(data);
        return sharedRegions;
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStatics() => sharedRegions = null;

    /// <summary>True while this stage runs (face DR set and prepared); <see cref="PoseRunner.BuildField"/> then adds the faces</summary>
    public bool IsActiveStage => enabled && IsEnabled && IsPrepared;

    /// <summary>Forget all tracked faces (source switch, seek)</summary>
    public void ResetTracking()
    {
        tracker.Reset();
        pendingRequests.Clear();
    }

    /// <summary>The pose stage whose persons this stage follows (set by <see cref="PoseRunner.AttachFace"/>)</summary>
    internal void AttachPose(PoseRunner runner) { pose = runner; }
#endregion

#region Model Preparation
    protected override void Awake()
    {
        if (ModelAsset == null) ModelAsset = Resources.Load<ModelAsset>(DefaultModelPath);
        // Optional component: without an ONNX the stage stays off (no error), so the object can stay in the scene
        if (ModelAsset == null)
        {
            Debug.Log("Face: no landmark ONNX found, face-gradient DR is off. See Models/Face/README.md.", this);
            enabled = false;
            return;
        }
        SyncWithSegmentation();
        base.Awake();
    }

    protected override void OnEnable()
    {
        SyncWithSegmentation();
        base.OnEnable();
    }

    /// <summary>The face DR is written into the bone field, which has the layout of the YOLO instance buffer</summary>
    private void SyncWithSegmentation()
    {
        if (IsPrepared) return;
        var source = FindAnyObjectByType<YOLOSegmentationRunner>();
        if (source != null)
        {
            ImageWidth = source.ImageWidth;
            ImageHeight = source.ImageHeight;
            OutputWidth = source.OutputWidth;
            OutputHeight = source.OutputHeight;
            MaxObjects = source.MaxObjects;
        }
        InputWidth = InputHeight = FaceRegions.CropSize;
    }

    protected override void PrepareModel()
    {
        Regions = LoadRegions();

        var model = ModelLoader.Load(ModelAsset);
        var graph = new FunctionalGraph();
        var input = graph.AddInput(DataType.Float, new DynamicTensorShape(-1, 3, FaceRegions.CropSize, FaceRegions.CropSize));
        var outputs = Functional.Forward(model, input);
        // (N, 478, 3) landmarks in crop pixels and (N, 1) presence logit -> one (N, 1435) row per face, read back at once
        var flat = Functional.Reshape(outputs[0], new[] { -1, FaceRegions.LandmarkCount * 3 });
        var score = Functional.Reshape(outputs[1], new[] { -1, 1 });
        runtimeModel = graph.Compile(Functional.Concat(new[] { flat, score }, 1));

        rows = new float[MaxFacesLimit * RowStride];
        landmarks = new float[MaxFacesLimit * FaceRegions.LandmarkCount * 3];
        presence = new float[MaxFacesLimit];
        PrepareField();
    }

    private void PrepareField()
    {
        var asset = Resources.Load<ComputeShader>(ComputeShaderPath);
        if (asset == null) throw new InvalidOperationException("Missing compute shader: " + ComputeShaderPath);
        shader = Instantiate(asset); // private bindings
        cropKernel = shader.FindKernel("CropFaces");
        rasterizeKernel = shader.FindKernel("RasterizeFaces");
        shadeKernel = shader.FindKernel("ShadeFaces");

        int pixels = OutputWidth * OutputHeight;
        idsBuffer = new ComputeBuffer(pixels, sizeof(uint));
        var empty = new uint[pixels];
        Array.Fill(empty, uint.MaxValue);
        idsBuffer.SetData(empty);
        cropBuffer = new ComputeBuffer(MaxFacesLimit, sizeof(float) * 4);
        verticesBuffer = new ComputeBuffer(MaxFacesLimit * FaceRegions.LandmarkCount, sizeof(float) * 4);
        faceParamsBuffer = new ComputeBuffer(MaxFacesLimit, sizeof(float) * 4);
        regionValuesBuffer = new ComputeBuffer(FaceRegions.RegionCount, sizeof(float) * 4);
        uvBuffer = new ComputeBuffer(FaceRegions.LandmarkCount, sizeof(float) * 2);
        uvBuffer.SetData(Regions.VertexUv);
        trianglesBuffer = new ComputeBuffer(Regions.Triangles.Length, sizeof(int));
        trianglesBuffer.SetData(Regions.Triangles);
        distancesBuffer = new ComputeBuffer(Regions.Distances.Length, sizeof(float));
        distancesBuffer.SetData(Regions.Distances);
        cropData = new Vector4[MaxFacesLimit];
        vertexData = new Vector4[MaxFacesLimit * FaceRegions.LandmarkCount];
        faceParams = new Vector4[MaxFacesLimit];

        shader.SetInt("Width", OutputWidth);
        shader.SetInt("Height", OutputHeight);
        shader.SetInt("PersonClass", BodyParts.PersonClassId);
        shader.SetInt("TriangleCount", Regions.TriangleCount);
        shader.SetInt("AtlasSize", Regions.AtlasSize);
        shader.SetInt("InputIsLinear", QualitySettings.activeColorSpace == ColorSpace.Linear ? 1 : 0);
    }
#endregion

#region Model Execution
    /// <summary>
    /// Finds the landmarks of the faces of the persons tracked by the pose stage (their state after the last frame) in the camera
    /// snapshot <paramref name="inputs"/>[0], for the frame set with <see cref="ModelRunner.SetInputFrame"/>.
    /// </summary>
    public override IEnumerator RunModel(params Texture[] inputs)
    {
        var frame = inputs[0];
        pendingRequests.Clear();
        if (frame != null) frameSize = new Vector2(frame.width, frame.height);
        if (pose == null) pose = FindAnyObjectByType<PoseRunner>();
        if (pose != null && frame != null && pose.FieldContentSize.x > 0f && pose.FieldContentSize.y > 0f)
        {
            ConfigureTracker();
            tracker.Plan(pose.Tracks, frame.width / pose.FieldContentSize.x, frame.height / pose.FieldContentSize.y,
                KeypointConfidence, Mathf.Min(MaxFaces, MaxFacesLimit), pendingRequests);
        }
        yield return Infer(frame);
    }

    /// <summary>
    /// Runs the landmark model on given crops of <paramref name="frame"/> without the pose stage (validation, tools); read the results
    /// with <see cref="GetResult"/>. Set the frame with <see cref="ModelRunner.SetInputFrame"/> first.
    /// </summary>
    public IEnumerator RunCrops(Texture frame, IList<FaceRegions.Crop> crops)
    {
        pendingRequests.Clear();
        frameSize = new Vector2(frame.width, frame.height);
        for (int i = 0; i < crops.Count && i < MaxFacesLimit; i++) pendingRequests.Add(new FaceRequest { Crop = crops[i] });
        yield return Infer(frame);
    }

    /// <summary>Faces found by the last inference that are not yet consumed by <see cref="BuildField"/></summary>
    public int PendingFaces => pendingRequests.Count;

    /// <summary>Landmarks (image pixels, z on the same scale, <see cref="FaceRegions.LandmarkCount"/> x 3) and presence of a pending face</summary>
    public void GetResult(int face, float[] imageLandmarks, out float facePresence)
    {
        if (face < 0 || face >= pendingRequests.Count) throw new ArgumentOutOfRangeException(nameof(face));
        Array.Copy(landmarks, face * FaceRegions.LandmarkCount * 3, imageLandmarks, 0, FaceRegions.LandmarkCount * 3);
        facePresence = presence[face];
    }

    /// <summary>Crops the faces of <see cref="pendingRequests"/> out of the frame and runs the landmark model on them</summary>
    private IEnumerator Infer(Texture frame)
    {
        int count = pendingRequests.Count;
        LastFaces = count;
        if (count == 0)
        {
            OutputFrameId = InputFrameId; // no face to look for is a valid result
            yield break;
        }

        for (int i = 0; i < count; i++)
        {
            var crop = pendingRequests[i].Crop;
            cropData[i] = new Vector4(crop.CenterX, crop.CenterY, crop.Side, crop.Angle);
        }
        cropBuffer.SetData(cropData);
        var input = GetInputTensor(count);
        shader.SetTexture(cropKernel, "Frame", frame);
        shader.SetInt("FrameWidth", frame.width);
        shader.SetInt("FrameHeight", frame.height);
        shader.SetBuffer(cropKernel, "Crops", cropBuffer);
        shader.SetBuffer(cropKernel, "InputTensor", ComputeTensorData.Pin(input).buffer);
        int groups = Mathf.CeilToInt(FaceRegions.CropSize / 8f);
        shader.Dispatch(cropKernel, groups, groups, count);

        schedule = worker.ScheduleIterable(input);
        yield return RunInference();
    }

    private void ConfigureTracker()
    {
        tracker.Smoothing = TemporalSmoothing;
        tracker.MinCutoff = SmoothingMinCutoff;
        tracker.Beta = SmoothingBeta;
        tracker.MaxMissed = MaxMissedFrames;
    }

    protected override void PeekOutput()
    {
        rowsTensor = worker.PeekOutput(0) as Tensor<float>;
        readbackPending = rowsTensor != null;
        if (readbackPending)
            readback = AsyncGPUReadback.Request(ComputeTensorData.Pin(rowsTensor).buffer, pendingRequests.Count * RowStride * sizeof(float), 0);
    }

    protected override bool RequestsDone() => !readbackPending || readback.done;

    protected override void ReadOutput()
    {
        if (!readbackPending)
        {
            pendingRequests.Clear();
            return;
        }
        readbackPending = false;
        rowsTensor = null; // owned by the worker
        if (readback.hasError)
        {
            Debug.LogWarning("Face: landmark readback failed; this frame has no faces.", this);
            pendingRequests.Clear();
            return;
        }
        var data = readback.GetData<float>();
        int count = Mathf.Min(pendingRequests.Count, data.Length / RowStride);
        if (count < pendingRequests.Count) pendingRequests.RemoveRange(count, pendingRequests.Count - count);
        Unity.Collections.NativeArray<float>.Copy(data, 0, rows, 0, count * RowStride);
        // Landmarks are in pixels of the 256 x 256 crop; store them in image pixels (z on the same scale)
        for (int f = 0; f < count; f++)
        {
            var crop = pendingRequests[f].Crop;
            float zScale = crop.Side / FaceRegions.CropSize;
            for (int i = 0; i < FaceRegions.LandmarkCount; i++)
            {
                int o = f * RowStride + i * 3, t = (f * FaceRegions.LandmarkCount + i) * 3;
                crop.ToImage(rows[o], rows[o + 1], out landmarks[t], out landmarks[t + 1]);
                landmarks[t + 2] = rows[o + 2] * zScale;
            }
            float logit = rows[f * RowStride + RowStride - 1];
            presence[f] = float.IsNaN(logit) ? 0f : 1f / (1f + Mathf.Exp(-logit));
        }
        resultTime = InputCapturedAt;
    }

    public override void DisposeOutput()
    {
        rowsTensor = null;
    }

    private Tensor<float> GetInputTensor(int batch)
    {
        if (!inputTensors.TryGetValue(batch, out var tensor))
        {
            tensor = new Tensor<float>(new TensorShape(batch, 3, FaceRegions.CropSize, FaceRegions.CropSize));
            inputTensors[batch] = tensor;
        }
        return tensor;
    }
#endregion

#region Face DR field
    /// <summary>
    /// Updates the face tracks with the result of this frame and adds the face DR of every person that has a face to the bone field.
    /// Called by <see cref="PoseRunner.BuildField"/> after the bone field of the same frame.
    /// </summary>
    /// <param name="segmentation">Instance buffer of the frame (object index, class code per pixel)</param>
    /// <param name="objectSlots">Object index -> person slot of the bone field, -1 without a pose</param>
    /// <param name="slotTracks">Pose track of each person slot</param>
    /// <param name="field">Bone field (opacity DR, blur DR, outline px, posed person) to add the faces to</param>
    /// <param name="fieldContentSize">Size of the image content in pixels of the field (YOLOSegmentationRunner.OutputContentSize)</param>
    public void BuildField(ComputeBuffer segmentation, ComputeBuffer objectSlots, int numObjects, PoseTrack[] slotTracks, int slots,
        ComputeBuffer field, Vector2 fieldContentSize, long frameId)
    {
        if (!IsPrepared) return;
        if (frameSize.x <= 0f) frameSize = new Vector2(Mathf.Max(1, ImageWidth), Mathf.Max(1, ImageHeight));
        var imageToField = new Vector2(fieldContentSize.x / frameSize.x, fieldContentSize.y / frameSize.y);
        ConfigureTracker();
        if (OutputFrameId >= 0 && OutputFrameId == frameId)
            tracker.Update(pendingRequests, landmarks, presence, MinPresence, resultTime);
        else tracker.MarkAllMissed();
        // Results are consumed once (the same frame may be processed again after a settings change)
        pendingRequests.Clear();

        int faces = 0;
        for (int slot = 0; slot < slots && faces < MaxFacesLimit; slot++)
        {
            var track = slotTracks[slot] != null ? tracker.Find(slotTracks[slot]) : null;
            if (track == null || !track.HasLandmarks || track.Presence <= 0f) continue;
            PackFace(faces, track.Landmarks, imageToField, vertexData);
            faceParams[faces] = new Vector4(BoundarySoftness, track.Presence * slotTracks[slot].Presence, Fade, slot);
            faces++;
        }
        LastFieldFaces = faces;
        if (faces == 0) return;

        for (int r = 0; r < FaceRegions.RegionCount; r++)
        {
            var value = regionValues[r];
            regionData[r] = new Vector4(value.Opacity, value.Blur, value.Outline, Regions.Inradius[r]);
        }
        verticesBuffer.SetData(vertexData, 0, 0, faces * FaceRegions.LandmarkCount);
        faceParamsBuffer.SetData(faceParams, 0, 0, faces);
        regionValuesBuffer.SetData(regionData);
        Dispatch(segmentation, objectSlots, numObjects, faces, field);
    }

    /// <summary>Rasterizes the faces onto the pixels of their persons and adds their DR to the field (FaceDrField.compute)</summary>
    internal void Dispatch(ComputeBuffer segmentation, ComputeBuffer objectSlots, int numObjects, int faces, ComputeBuffer field)
    {
        shader.SetInt("NumObjects", numObjects);
        shader.SetInt("NumFaces", faces);
        foreach (int kernel in new[] { rasterizeKernel, shadeKernel })
        {
            shader.SetBuffer(kernel, "Segmentation", segmentation);
            shader.SetBuffer(kernel, "ObjectSlot", objectSlots);
            shader.SetBuffer(kernel, "FaceVertices", verticesBuffer);
            shader.SetBuffer(kernel, "FaceParams", faceParamsBuffer);
            shader.SetBuffer(kernel, "VertexUv", uvBuffer);
            shader.SetBuffer(kernel, "Triangles", trianglesBuffer);
            shader.SetBuffer(kernel, "FaceIds", idsBuffer);
        }
        shader.SetBuffer(shadeKernel, "RegionValues", regionValuesBuffer);
        shader.SetBuffer(shadeKernel, "Distances", distancesBuffer);
        shader.SetBuffer(shadeKernel, "Field", field);
        shader.Dispatch(rasterizeKernel, Mathf.CeilToInt(Regions.TriangleCount / 64f), faces, 1);
        shader.Dispatch(shadeKernel, Mathf.CeilToInt(OutputWidth / 8f), Mathf.CeilToInt(OutputHeight / 8f), 1);
    }

    /// <summary>Mesh vertices of one face in the layout of FaceDrField.compute: x, y in field pixels, depth 0 (closest) to 1</summary>
    public static void PackFace(int face, float[] imageLandmarks, Vector2 imageToField, Vector4[] vertices)
    {
        float minZ = float.MaxValue, maxZ = float.MinValue;
        for (int i = 0; i < FaceRegions.MeshVertexCount; i++)
        {
            minZ = Mathf.Min(minZ, imageLandmarks[i * 3 + 2]);
            maxZ = Mathf.Max(maxZ, imageLandmarks[i * 3 + 2]);
        }
        float range = Mathf.Max(1e-3f, maxZ - minZ);
        for (int i = 0; i < FaceRegions.LandmarkCount; i++)
            vertices[face * FaceRegions.LandmarkCount + i] = new Vector4(imageLandmarks[i * 3] * imageToField.x, imageLandmarks[i * 3 + 1] * imageToField.y,
                Mathf.Clamp01((imageLandmarks[i * 3 + 2] - minZ) / range), 0f);
    }
#endregion

    private void OnDestroy()
    {
        if (readbackPending) readback.WaitForCompletion();
        if (worker != null) worker.Dispose();
        foreach (var tensor in inputTensors.Values) tensor.Dispose();
        inputTensors.Clear();
        cropBuffer?.Release();
        verticesBuffer?.Release();
        faceParamsBuffer?.Release();
        regionValuesBuffer?.Release();
        uvBuffer?.Release();
        trianglesBuffer?.Release();
        distancesBuffer?.Release();
        idsBuffer?.Release();
        if (shader != null) Destroy(shader);
    }
}
