using System;
using System.Collections;
using System.Collections.Generic;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// OPTIONAL human pose stage for the bone-gradient DR: DR parameters (opacity, blur, outline) are set per bone of the skeleton and
/// blend smoothly into each other over the body (e.g. no DR at the head, full DR at the belly, no DR at the legs). See <see cref="Skeleton"/>.
///
/// Model: an Ultralytics YOLO pose ONNX with COCO-17 keypoints, e.g. YOLO26n-pose (https://docs.ultralytics.com/tasks/pose/):
///     from ultralytics import YOLO
///     YOLO("yolo26n-pose.pt").export(format="onnx")    # NMS-free end2end output (1, 300, 57)
/// End-to-end exports (1, Q, 6 + 51), dense exports (end2end=False, (1, 5 + 51, anchors)) and end-to-end exports cut before their TopK
/// (output named <see cref="OneToOneOutput"/>: (1, anchors, 5 + 51) with corner boxes, Models/Pose/strip_pose_topk.py) are detected
/// automatically. The cut export is about 5 times faster: Inference Engine's GPU TopK takes most of the end-to-end model's time.
///
/// Setup (same as for the other models): drag the PoseEstimation prefab below the "Models" object and assign the ONNX to its
/// Model Asset field. Without it MIRAGE works as before and the bone UI is hidden.
///
/// Per frame, only while a bone has DR (executed by the <see cref="Pipeline"/>):
/// 1. The model runs on the same immutable camera snapshot as segmentation and depth (in parallel with them).
/// 2. All candidate rows are read back without waiting; the best <see cref="MaxDetections"/> are selected on the CPU
///    (<see cref="CandidateSelector"/>), so no GPU NMS or TopK stalls the main thread.
/// 3. Poses are tracked over frames and their keypoints smoothed with a One Euro filter (<see cref="PoseTracker"/>).
/// 4. Each tracked pose is assigned to a person instance of the segmentation by bounding box IoU.
/// 5. <c>BoneDrField.compute</c> evaluates the DR of every pixel of these persons (<see cref="FieldBuffer"/>).
/// 6. Before step 5, the optional whole-body stage (<see cref="WholeBodyRunner"/>, RTMW) sets where the hands and feet of the tracked
///    persons end; without it the hand and foot bones extend the forearms and shins.
/// 7. The optional face stage (<see cref="FaceRunner"/>) adds the face-gradient DR of these persons to the same field.
/// The Opacity, Gaussian blur and Outline effects read the field (SegmentationCommon.hlsl) and combine it with the DR of their class
/// settings (the stronger DR wins), so bone gradients, face gradients and body region DR can be used at the same time.
/// </summary>
public class PoseRunner : ModelRunner
{
#region Variables
    private const string ComputeShaderPath = "Models/Pose/BoneDrField";
    /// <summary>Values per pose row read back: x1, y1, x2, y2, score, 17 x (x, y, visibility)</summary>
    public const int RowStride = 5 + Skeleton.KeypointValues;
    /// <summary>Output name of an end-to-end export cut before its TopK (rows x1, y1, x2, y2, score, keypoints per anchor)</summary>
    public const string OneToOneOutput = "one2one_rows";
    public const int MaxPersonsLimit = 16;
    public const float LetterboxValue = 114f / 255f; // padding colour of the Ultralytics letterbox

    [Tooltip("Minimum confidence of a detected pose")]
    [Range(0.05f, 0.95f)]
    public float MinScore = 0.3f;

    [Tooltip("IoU threshold of the non-maximum suppression; only used for dense (end2end=False) exports")]
    [Range(0.1f, 1f)]
    public float IouThreshold = 0.7f;

    [Tooltip("Number of poses read back per frame")]
    [Range(1, 64)]
    public int MaxDetections = 20;

    [Tooltip("Maximum number of persons that get bone DR per frame")]
    [Range(1, MaxPersonsLimit)]
    public int MaxPersons = 8;

    [Tooltip("Keypoint visibility at which a bone starts to count. Between this and the upper value bones fade in, so keypoints that are " +
             "barely visible do not switch bones on and off.")]
    [Range(0f, 1f)]
    public float KeypointConfidenceLow = 0.25f;

    [Tooltip("Keypoint visibility at which a bone counts fully")]
    [Range(0f, 1f)]
    public float KeypointConfidenceHigh = 0.5f;

    [Tooltip("Minimum IoU between a pose and a person of the segmentation (and between a pose and its track of the last frame)")]
    [Range(0.05f, 0.95f)]
    public float MatchIou = 0.3f;

    [Tooltip("Width (fraction of the person's height) over which unrelated bones that touch blend, e.g. an arm in front of the torso. " +
             "Joints always blend smoothly (see Skeleton).")]
    [Range(0.005f, 0.1f)]
    public float BoundarySoftness = Skeleton.DefaultBoundarySoftness;

    [Header("Temporal smoothing (One Euro filter, Casiez et al. CHI 2012)")]
    public bool TemporalSmoothing = true;
    [Tooltip("Cutoff frequency in Hz at rest: lower = steadier keypoints, more lag")]
    public float SmoothingMinCutoff = 1f;
    [Tooltip("Cutoff increase per pixel/second of keypoint speed: higher = less lag on fast motion")]
    public float SmoothingBeta = 0.02f;
    [Tooltip("Frames a person keeps its last pose when the model misses it; its bone DR fades out over these frames")]
    [Range(0, 30)]
    public int MaxMissedFrames = 5;

    /// <summary>Per pixel of the segmentation output: opacity DR, blur DR, outline px, 1 if a posed person (see BoneDrField.compute)</summary>
    public ComputeBuffer FieldBuffer { get; private set; }
    /// <summary>Frame the <see cref="FieldBuffer"/> was computed for</summary>
    public long FieldFrameId { get; private set; } = -1;
    public int LastDetections { get; private set; }
    public int LastPersons { get; private set; }
    /// <summary>Persons followed over frames (after the last <see cref="BuildField"/>), keypoints in pixels of the field</summary>
    public IReadOnlyList<PoseTrack> Tracks => tracker.Tracks;
    /// <summary>Size of the image content in pixels of the field in the last <see cref="BuildField"/> (0 before the first)</summary>
    public Vector2 FieldContentSize { get; private set; }

    /// <summary>
    /// Poses decoded from the last inference, in UV of the image (0-1, top-left origin), until <see cref="BuildField"/> consumes them.
    /// For diagnostics and validation.
    /// </summary>
    public IReadOnlyList<PoseDetection> PendingDetections => detections;

    /// <summary>Part of each half bone used for the gradient into the neighbouring bones, see <see cref="Skeleton"/></summary>
    public float Fade { get; private set; } = Skeleton.DefaultFade;
    public bool UsesOpacity { get; private set; }
    public bool UsesBlur { get; private set; }
    public bool UsesOutline { get; private set; }
    public float MaxOutlinePx { get; private set; }
    public bool HasBoneDr => UsesOpacity || UsesBlur || UsesOutline;

    /// <summary>
    /// DR of one person instead of the bone DR settings, e.g. a different setting per Gaussian splat copy in the preference study
    /// (<see cref="PreferenceStudy"/>). Called for every person in the field.
    /// </summary>
    public interface IPersonBoneDr
    {
        /// <param name="track">The person, bounding box and keypoints in pixels of the field</param>
        /// <param name="fieldContentSize">Size of the field's content (the segmentation output without padding) in pixels</param>
        /// <param name="frameId">Camera frame of the segmentation output the field is built for</param>
        /// <param name="boneChannels">Filled with BoneCount x (opacity, blur, outline)</param>
        /// <param name="boneFades">Filled with the gradient fade of every bone (BoneCount, clamped to MinFade-MaxFade)</param>
        /// <returns>False to use the bone DR settings for this person</returns>
        bool TryGetPersonDr(PoseTrack track, Vector2 fieldContentSize, long frameId, float[] boneChannels, float[] boneFades);
    }

    /// <summary>Per-person DR (null: every person gets the bone DR settings). The settings' flags (UsesOpacity, ...) still decide
    /// which effects read the field, so they must cover every effect the per-person values use.</summary>
    public IPersonBoneDr PersonDr { get; set; }

    private readonly BoneDrValue[] boneValues = new BoneDrValue[Skeleton.BoneCount];
    private readonly float[] boneChannels = new float[Skeleton.BoneCount * Skeleton.Channels];
    private readonly float[] personChannels = new float[Skeleton.BoneCount * Skeleton.Channels];
    private readonly float[] personFades = new float[Skeleton.BoneCount];
    private Vector4[] slotBoneValues;
    private readonly float[] startValues = new float[Skeleton.BoneCount * Skeleton.Channels];
    private readonly float[] endValues = new float[Skeleton.BoneCount * Skeleton.Channels];
    private readonly PoseTracker tracker = new PoseTracker();
    private readonly List<PoseDetection> detections = new List<PoseDetection>();
    private readonly List<PoseDetection> detectionPool = new List<PoseDetection>();

    private Tensor<float> inputTensor;
    private Tensor<float> rowsTensor;
    private TextureTransform inputTransform;
    private AsyncGPUReadbackRequest readback;
    private bool readbackPending;
    private float[] rows;
    private int candidateCount;
    private float candidateIou;
    private readonly CandidateSelector selector = new CandidateSelector();
    private int[] picked;

    private ComputeShader shader;
    private int fieldKernel;
    /// <summary>float4 per bone and person in BoneDrField.compute</summary>
    public const int BoneStride = 6;
    private ComputeBuffer bonesBuffer, slotParamsBuffer, objectSlotBuffer, boneValuesBuffer;
    private float[] primitives;
    private Vector4[] boneData;
    private Vector4[] slotParams;
    private int[] objectSlots, objectToTrack;
    private readonly PoseTrack[] slotTracks = new PoseTrack[MaxPersonsLimit];
    private FaceRunner face;
    private WholeBodyRunner wholeBody;
#endregion

#region Bone DR settings
    /// <summary>Sets the DR of every bone (<see cref="Skeleton.BoneCount"/> values, missing = no DR) and the fade width</summary>
    public void SetBoneDr(IList<BoneDrValue> values, float fade)
    {
        UsesOpacity = UsesBlur = UsesOutline = false;
        MaxOutlinePx = 0f;
        for (int b = 0; b < Skeleton.BoneCount; b++)
        {
            var value = values != null && b < values.Count ? values[b] : default;
            value.Opacity = Mathf.Clamp(value.Opacity, 0f, 1f);
            value.Blur = Mathf.Clamp(value.Blur, 0f, 1f);
            value.Outline = Mathf.Clamp(value.Outline, 0f, 100f);
            boneValues[b] = value;
            boneChannels[b * 3] = value.Opacity;
            boneChannels[b * 3 + 1] = value.Blur;
            boneChannels[b * 3 + 2] = value.Outline;
            UsesOpacity |= value.Opacity > 0f;
            UsesBlur |= value.Blur > 0f;
            UsesOutline |= value.Outline > 0f;
            MaxOutlinePx = Mathf.Max(MaxOutlinePx, value.Outline);
        }
        Fade = Mathf.Clamp(fade, Skeleton.MinFade, Skeleton.MaxFade);
    }

    public BoneDrValue GetBoneDr(int bone) => boneValues[bone];

    /// <summary>True if the bones use the effect (Opacity, GaussianBlur, Outline), i.e. the effect must read the field</summary>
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

    /// <summary>Forget all tracked persons (source switch, seek)</summary>
    public void ResetTracking()
    {
        tracker.Reset();
        if (face != null) face.ResetTracking();
        if (wholeBody != null) wholeBody.ResetTracking();
        FieldFrameId = -1;
    }

    /// <summary>Registers the optional whole-body stage that measures the hand and foot ends of the tracked persons</summary>
    public void AttachWholeBody(WholeBodyRunner runner)
    {
        wholeBody = runner;
        if (runner != null) runner.AttachPose(this);
    }

    /// <summary>The whole-body stage on this object; created if the RTMW ONNX is in Resources (<see cref="WholeBodyRunner.DefaultModelPath"/>)</summary>
    public WholeBodyRunner EnsureWholeBody()
    {
        var runner = gameObject.GetComponent<WholeBodyRunner>();
        if (runner == null && Resources.Load<ModelAsset>(WholeBodyRunner.DefaultModelPath) != null) runner = gameObject.AddComponent<WholeBodyRunner>();
        return runner;
    }

    /// <summary>Registers the optional face stage that adds the face-gradient DR of the tracked persons to the field</summary>
    public void AttachFace(FaceRunner runner)
    {
        face = runner;
        if (runner != null) runner.AttachPose(this);
    }
#endregion

#region Model Preparation
    protected override void Awake()
    {
        // Optional component: without an ONNX the stage stays off (no error), so the prefab can stay in the scene
        if (ModelAsset == null)
        {
            Debug.Log("Pose: no ONNX assigned, bone-gradient DR is off. See Models/Pose/README.md.", this);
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

    /// <summary>The field has exactly the layout of the YOLO instance buffer, so image and output size are taken from it</summary>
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
        if (InputWidth <= 0) InputWidth = 640;
        if (InputHeight <= 0) InputHeight = 640;
    }

    protected override void PrepareModel()
    {
        CalculateScaleAndPadding();
        // The size of the input tensor defines the resize (SetDimensions is deprecated)
        inputTransform = new TextureTransform()
            .SetChannelSwizzle(ChannelSwizzle.RGBA)
            .SetTensorLayout(TensorLayout.NCHW);
        inputTensor = new Tensor<float>(new TensorShape(1, 3, scaledHeight, scaledWidth));
        int[] padding = { 0, pad_w, 0, pad_h };
        var model = ModelLoader.Load(ModelAsset);

        // Probe the output shape once: end2end (1, Q, 57) or dense (1, 56, anchors)
        var probe = new FunctionalGraph();
        var probeInput = Functional.Pad(probe.AddInput(DataType.Float, new DynamicTensorShape(1, 3, scaledHeight, scaledWidth)), padding, LetterboxValue);
        var probeOutputs = Functional.Forward(model, probeInput);
        int[] dims = YOLOSegmentationRunner.ParseShapeDimensions(probeOutputs != null && probeOutputs.Length > 0 && probeOutputs[0] != null ? probeOutputs[0].ToString() : null);
        bool oneToOne = model.outputs.Count > 0 && model.outputs[0].name == OneToOneOutput;
        ResolveLayout(dims, out bool endToEnd, out bool transpose);
        if (oneToOne) { endToEnd = false; transpose = dims.Length >= 3 && dims[1] == RowStride && dims[2] != RowStride; }

        var graph = new FunctionalGraph();
        var input = Functional.Pad(graph.AddInput(DataType.Float, new DynamicTensorShape(1, 3, scaledHeight, scaledWidth)), padding, LetterboxValue);
        var raw = Functional.Forward(model, input)[0][0, .., ..];
        FunctionalTensor poseRows;
        if (oneToOne)
        {
            // (A, 56): x1, y1, x2, y2, score, keypoints of the one-to-one head; NMS-free, so the selection only ranks by score
            poseRows = transpose ? Functional.Transpose(raw, 0, 1) : raw;
            candidateIou = 1f;
        }
        else if (endToEnd)
        {
            // (Q, 57): x1, y1, x2, y2, score, class, keypoints
            var det = transpose ? Functional.Transpose(raw, 0, 1) : raw;
            poseRows = Functional.Concat(new[] { det[.., 0..4], det[.., 4..5], det[.., 6..(6 + Skeleton.KeypointValues)] }, 1);
            candidateIou = 1f; // NMS-free head: only removes rows below the score threshold
        }
        else
        {
            // (56, A) -> (A, 56): cx, cy, w, h, score, keypoints
            var det = transpose ? Functional.Transpose(raw, 0, 1) : raw;
            var centerToCorners = Functional.Constant(new TensorShape(4, 4), new float[]
            {
                 1f,    0f,    1f,   0f,
                 0f,    1f,    0f,   1f,
                -0.5f,  0f,    0.5f, 0f,
                 0f,   -0.5f,  0f,   0.5f
            });
            var corners = Functional.MatMul(det[.., 0..4], centerToCorners);
            poseRows = Functional.Concat(new[] { corners, det[.., 4..RowStride] }, 1);
            candidateIou = IouThreshold;
        }
        // Every candidate row (fixed shape) is read back; CandidateSelector picks the detections on the CPU
        runtimeModel = graph.Compile(poseRows);
        candidateCount = dims.Length >= 3 ? (transpose ? dims[2] : dims[1]) : -1; // rows after the optional transpose
        if (candidateCount <= 0)
            throw new InvalidOperationException("Pose: the number of candidate rows is unknown; export the ONNX with a fixed input size.");
        if (!oneToOne && endToEnd)
            Debug.Log("Pose: this end-to-end ONNX ends in a TopK that costs most of its GPU time. Run Models/Pose/strip_pose_topk.py once to remove it.", this);

        rows = new float[candidateCount * RowStride];
        picked = new int[MaxDetections];
        PrepareField();
    }

    /// <summary>End2end: (1, Q, 6 + 51) or transposed; dense: (1, 5 + 51, anchors) or transposed. Unknown shapes use end2end.</summary>
    internal static void ResolveLayout(int[] dims, out bool endToEnd, out bool transpose)
    {
        int endToEndColumns = 6 + Skeleton.KeypointValues;
        endToEnd = true;
        transpose = false;
        if (dims == null || dims.Length < 3) return;
        int d1 = dims[1], d2 = dims[2];
        if (d2 == endToEndColumns) return;
        if (d1 == endToEndColumns) { transpose = true; return; }
        if (d1 == RowStride) { endToEnd = false; transpose = true; return; }
        if (d2 == RowStride) { endToEnd = false; return; }
        if (d1 > 0 && d2 > 0)
            throw new InvalidOperationException($"Pose: unsupported model output ({d1} x {d2}). Expected a YOLO pose model with 17 COCO keypoints.");
    }

    private void PrepareField()
    {
        var asset = Resources.Load<ComputeShader>(ComputeShaderPath);
        if (asset == null) throw new InvalidOperationException("Missing compute shader: " + ComputeShaderPath);
        shader = Instantiate(asset); // private bindings
        fieldKernel = shader.FindKernel("BuildField");

        int pixels = OutputWidth * OutputHeight;
        FieldBuffer = new ComputeBuffer(pixels, sizeof(float) * 4);
        FieldBuffer.SetData(new Vector4[pixels]);
        bonesBuffer = new ComputeBuffer(MaxPersonsLimit * Skeleton.BoneCount * BoneStride, sizeof(float) * 4);
        slotParamsBuffer = new ComputeBuffer(MaxPersonsLimit, sizeof(float) * 4);
        boneValuesBuffer = new ComputeBuffer(MaxPersonsLimit * Skeleton.BoneCount, sizeof(float) * 4);
        slotBoneValues = new Vector4[MaxPersonsLimit * Skeleton.BoneCount];
        int objects = Mathf.Max(1, MaxObjects);
        objectSlotBuffer = new ComputeBuffer(objects, sizeof(int));
        primitives = new float[Skeleton.BoneCount * Skeleton.PrimitiveStride];
        boneData = new Vector4[MaxPersonsLimit * Skeleton.BoneCount * BoneStride];
        slotParams = new Vector4[MaxPersonsLimit];
        objectSlots = new int[objects];
        objectToTrack = new int[objects];

        shader.SetInt("Width", OutputWidth);
        shader.SetInt("Height", OutputHeight);
        shader.SetInt("PersonClass", BodyParts.PersonClassId);
    }
#endregion

#region Model Execution
    public override IEnumerator RunModel(params Texture[] inputs)
    {
        TextureConverter.ToTensor(inputs[0], inputTensor, inputTransform);
        schedule = worker.ScheduleIterable(inputTensor);
        yield return RunInference();
    }

    protected override void PeekOutput()
    {
        rowsTensor = worker.PeekOutput(0) as Tensor<float>;
        readbackPending = rowsTensor != null;
        if (readbackPending)
            readback = AsyncGPUReadback.Request(ComputeTensorData.Pin(rowsTensor).buffer, rows.Length * sizeof(float), 0);
    }

    protected override bool RequestsDone() => !readbackPending || readback.done;

    protected override void ReadOutput()
    {
        detections.Clear();
        if (!readbackPending) return;
        readbackPending = false;
        rowsTensor = null; // owned by the worker
        if (readback.hasError)
        {
            Debug.LogWarning("Pose: keypoint readback failed; this frame has no poses.", this);
            return;
        }
        readback.GetData<float>().CopyTo(rows);
        int count = selector.Select(rows, candidateCount, RowStride, Mathf.Max(MinScore, 1e-5f), candidateIou, MaxDetections, picked);

        // Rows are in pixels of the letterboxed model input; store them in UV of the image (0-1, top-left origin)
        float su = 1f / Mathf.Max(1, scaledWidth), sv = 1f / Mathf.Max(1, scaledHeight);
        for (int p = 0; p < count; p++)
        {
            int o = picked[p] * RowStride;
            float score = rows[o + 4];
            var detection = NextDetection();
            detection.X1 = rows[o] * su; detection.Y1 = rows[o + 1] * sv;
            detection.X2 = rows[o + 2] * su; detection.Y2 = rows[o + 3] * sv;
            detection.Score = score;
            for (int k = 0; k < Skeleton.KeypointCount; k++)
            {
                detection.Keypoints[k * 3] = rows[o + 5 + k * 3] * su;
                detection.Keypoints[k * 3 + 1] = rows[o + 5 + k * 3 + 1] * sv;
                detection.Keypoints[k * 3 + 2] = rows[o + 5 + k * 3 + 2];
            }
            detections.Add(detection);
        }
    }

    private PoseDetection NextDetection()
    {
        if (detections.Count >= detectionPool.Count) detectionPool.Add(new PoseDetection());
        return detectionPool[detections.Count];
    }

    public override void DisposeOutput()
    {
        rowsTensor = null;
    }
#endregion

#region Bone DR field
    /// <summary>
    /// Computes <see cref="FieldBuffer"/> for the frame of the segmentation. Always produces a field for that frame, also without a pose
    /// result (then the tracked persons fade out), so effects never read a field of another frame.
    /// The segmentation must have CPU metadata (bounding boxes) for this frame.
    /// </summary>
    public void BuildField(YOLOSegmentationRunner segmentation, double time)
    {
        if (!IsPrepared || segmentation == null || segmentation.OutputBuffer == null) return;
        tracker.Smoothing = TemporalSmoothing;
        tracker.MinCutoff = SmoothingMinCutoff;
        tracker.Beta = SmoothingBeta;
        tracker.MatchIou = MatchIou;
        tracker.MaxMissed = MaxMissedFrames;

        // Poses in pixels of the segmentation output, the space of its bounding boxes
        var content = segmentation.OutputContentSize;
        FieldContentSize = content;
        if (OutputFrameId >= 0 && OutputFrameId == segmentation.OutputFrameId)
        {
            foreach (var d in detections)
            {
                d.X1 *= content.x; d.X2 *= content.x; d.Y1 *= content.y; d.Y2 *= content.y;
                for (int k = 0; k < Skeleton.KeypointCount; k++)
                {
                    d.Keypoints[k * 3] *= content.x;
                    d.Keypoints[k * 3 + 1] *= content.y;
                }
            }
            tracker.Update(detections, time);
            LastDetections = detections.Count;
            detections.Clear(); // converted in place, must not be used twice
        }
        else
        {
            tracker.MarkAllMissed();
            LastDetections = 0;
        }
        if (wholeBody != null && wholeBody.IsActiveStage) wholeBody.Apply(tracker.Tracks, content, segmentation.OutputFrameId);

        int count = Mathf.Min(segmentation.NumObjDetected, objectSlots.Length);
        Array.Fill(objectSlots, -1);
        Array.Clear(slotTracks, 0, slotTracks.Length);
        int slot = 0;
        if (segmentation.RequireCpuMetadataReadback && count > 0 && tracker.Tracks.Count > 0)
        {
            PoseMatching.AssignToInstances(tracker.Tracks, segmentation.BBoxes, segmentation.LabelIDs, count, BodyParts.PersonClassId,
                MatchIou, Mathf.Min(MaxPersons, MaxPersonsLimit), objectToTrack);
            for (int i = 0; i < count; i++)
            {
                int t = objectToTrack[i];
                if (t < 0) continue;
                var track = tracker.Tracks[t];
                float[] channels = boneChannels;
                bool own = PersonDr != null && PersonDr.TryGetPersonDr(track, content, segmentation.OutputFrameId, personChannels, personFades);
                if (own) channels = personChannels;
                PackPerson(track.Keypoints, KeypointConfidenceLow, KeypointConfidenceHigh, channels, slot, boneData, primitives, startValues, endValues,
                    track.LimbEnds);
                for (int b = 0; b < Skeleton.BoneCount; b++)
                    slotBoneValues[slot * Skeleton.BoneCount + b] = new Vector4(channels[b * 3], channels[b * 3 + 1], channels[b * 3 + 2],
                        Mathf.Clamp(own ? personFades[b] : Fade, Skeleton.MinFade, Skeleton.MaxFade));
                float height = Mathf.Max(1f, track.Y2 - track.Y1);
                slotParams[slot] = new Vector4(Mathf.Max(1f, BoundarySoftness * height), track.Presence, 0f, 0f);
                slotTracks[slot] = track;
                objectSlots[i] = slot++;
            }
        }
        LastPersons = slot;

        bonesBuffer.SetData(boneData);
        slotParamsBuffer.SetData(slotParams);
        objectSlotBuffer.SetData(objectSlots);
        boneValuesBuffer.SetData(slotBoneValues);

        shader.SetInt("NumObjects", count);
        shader.SetBuffer(fieldKernel, "Segmentation", segmentation.OutputBuffer);
        shader.SetBuffer(fieldKernel, "ObjectSlot", objectSlotBuffer);
        shader.SetBuffer(fieldKernel, "Bones", bonesBuffer);
        shader.SetBuffer(fieldKernel, "SlotParams", slotParamsBuffer);
        shader.SetBuffer(fieldKernel, "BoneValues", boneValuesBuffer);
        shader.SetBuffer(fieldKernel, "Field", FieldBuffer);
        shader.Dispatch(fieldKernel, Mathf.CeilToInt(OutputWidth / 8f), Mathf.CeilToInt(OutputHeight / 8f), 1);
        // Faces of the same persons on top (the stronger DR wins per channel)
        if (face != null && face.IsActiveStage)
            face.BuildField(segmentation.OutputBuffer, objectSlotBuffer, count, slotTracks, slot, FieldBuffer, content, segmentation.OutputFrameId);
        FieldFrameId = segmentation.OutputFrameId;
    }

    /// <summary>
    /// Bone shapes, axes, confidences and joint values of one person in the layout of BoneDrField.compute (BoneStride float4 per bone).
    /// </summary>
    /// <param name="keypoints">17 x (x, y, visibility) in pixels of the field</param>
    /// <param name="boneChannels">BoneCount x (opacity, blur, outline)</param>
    /// <param name="primitives">Scratch, BoneCount x Skeleton.PrimitiveStride</param>
    /// <param name="startValues">Scratch, BoneCount x Skeleton.Channels</param>
    /// <param name="endValues">Scratch, BoneCount x Skeleton.Channels</param>
    /// <param name="limbEnds">Measured hand and foot ends (<see cref="PoseTrack.LimbEnds"/>), null: they follow the forearms and shins</param>
    public static void PackPerson(float[] keypoints, float confidenceLow, float confidenceHigh, float[] boneChannels, int slot,
        Vector4[] boneData, float[] primitives, float[] startValues, float[] endValues, float[] limbEnds = null)
    {
        Skeleton.BuildPrimitives(keypoints, 0, confidenceLow, confidenceHigh, primitives, 0, limbEnds);
        Skeleton.JointValues(primitives, 0, boneChannels, startValues, endValues);
        for (int b = 0; b < Skeleton.BoneCount; b++)
        {
            int p = b * Skeleton.PrimitiveStride;
            int v = (slot * Skeleton.BoneCount + b) * BoneStride;
            int c = b * Skeleton.Channels;
            boneData[v] = new Vector4(primitives[p], primitives[p + 1], primitives[p + 2], primitives[p + 3]);
            boneData[v + 1] = new Vector4(primitives[p + 4], primitives[p + 5], primitives[p + 6], primitives[p + 7]);
            boneData[v + 2] = new Vector4(primitives[p + 8], primitives[p + 9], primitives[p + 10], primitives[p + 11]);
            boneData[v + 3] = new Vector4(primitives[p + Skeleton.ConfidenceOffset],
                Skeleton.IsFreeEnd(Skeleton.BoneStart[b]) ? 0f : 1f, Skeleton.IsFreeEnd(Skeleton.BoneEnd[b]) ? 0f : 1f, 0f);
            boneData[v + 4] = new Vector4(startValues[c], startValues[c + 1], startValues[c + 2], 0f);
            boneData[v + 5] = new Vector4(endValues[c], endValues[c + 1], endValues[c + 2], 0f);
        }
    }
#endregion

    private void OnDestroy()
    {
        if (readbackPending) readback.WaitForCompletion();
        if (worker != null) worker.Dispose();
        inputTensor?.Dispose();
        FieldBuffer?.Release();
        bonesBuffer?.Release();
        slotParamsBuffer?.Release();
        objectSlotBuffer?.Release();
        boneValuesBuffer?.Release();
        if (shader != null) Destroy(shader);
    }
}
