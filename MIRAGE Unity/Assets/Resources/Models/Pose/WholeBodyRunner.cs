using System;
using System.Collections;
using System.Collections.Generic;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// OPTIONAL whole-body stage of the bone-gradient DR: measures where the hands and feet of the tracked persons end, so the hand and foot
/// bones of <see cref="Skeleton"/> cover them. Without it (or while a hand or foot is not found) these bones extend the forearms and shins.
///
/// Model: RTMW-m whole-body pose (MMPose, Apache-2.0; Jiang et al. 2024, arXiv:2407.08634), 133 COCO-WholeBody keypoints of which
/// 17-22 are the feet (big toe, small toe, heel; left then right), 91-111 the left and 112-132 the right hand.
/// rtmw-m_wholebody_256x192.onnx from Models/Pose/fetch_rtmw_onnx.py. Without a Model Asset the runner loads it from Resources
/// (<see cref="DefaultModelPath"/>); without the file the stage stays off. RTMW is a top-down model: it needs person boxes, which come
/// from the persons that the pose stage (YOLO pose) tracks.
///
/// Per frame while the pose stage runs (executed by the <see cref="Pipeline"/>, in parallel with pose, segmentation and depth):
/// 1. One crop per person tracked up to the last frame (box centre, 1.25 x the box at aspect 3:4), run as one batch.
/// 2. The SimCC maxima of the 48 used keypoints (6 foot, 42 hand) are read back (one small buffer).
/// 3. <see cref="PoseRunner.BuildField"/> calls <see cref="Apply"/> after tracking: per hand and foot, the end
///    (<see cref="Skeleton.HandEnd"/>, <see cref="Skeleton.FootEnd"/>) and a weight from the mean keypoint score, smoothed with a One Euro
///    filter, go to <see cref="PoseTrack.LimbEnds"/>. A hand or foot that is not found fades back to the limb direction.
/// </summary>
public class WholeBodyRunner : ModelRunner
{
#region Variables
    public const string DefaultModelPath = "Models/Pose/rtmw-m_wholebody_256x192";
    private const string ComputeShaderPath = "Models/Pose/WholeBodyCrop";
    public const int CropWidth = 192, CropHeight = 256;
    public const float BoxPadding = 1.25f;
    public const int KeypointCount = 133, FirstFootKeypoint = 17, FootKeypoints = 3, FirstHandKeypoint = 91, HandKeypoints = 21;
    /// <summary>Keypoints used per person, in this order: 6 foot points (left big toe, small toe, heel, right ...), 21 left hand, 21 right hand</summary>
    public const int PointCount = 2 * FootKeypoints + 2 * HandKeypoints;
    /// <summary>Per person: PointCount x (x bin, y bin, max x, max y) of the SimCC distributions (2 bins per crop pixel)</summary>
    private const int RowStride = PointCount * 4;
    public const int MaxPersonsLimit = 8;

    [Tooltip("Maximum number of persons whose hands and feet are measured per frame (the most recently seen ones)")]
    [Range(1, MaxPersonsLimit)]
    public int MaxPersons = 4;

    [Tooltip("Keypoints below this score are left out of the hand and foot ends")]
    [Range(0f, 1f)]
    public float MinPointScore = 0.3f;

    [Tooltip("Mean keypoint score of a hand or foot at which its measured end starts to count (random input scores about 0.2)")]
    [Range(0f, 1f)]
    public float ScoreLow = 0.3f;

    [Tooltip("Mean keypoint score at which the measured end counts fully")]
    [Range(0f, 1f)]
    public float ScoreHigh = 0.5f;

    [Header("Temporal smoothing (One Euro filter, Casiez et al. CHI 2012)")]
    public bool TemporalSmoothing = true;
    public float SmoothingMinCutoff = 1f;
    public float SmoothingBeta = 0.02f;
    [Tooltip("Factor per frame on the weight of a hand or foot that was not measured")]
    [Range(0f, 1f)]
    public float MissedDecay = 0.6f;

    /// <summary>Persons cropped in the last inference</summary>
    public int LastPersons { get; private set; }
    /// <summary>Hands and feet with a measured end (weight above 0) after the last <see cref="Apply"/></summary>
    public int LastEnds { get; private set; }

    private struct Request { public PoseTrack Track; public float CenterX, CenterY, Width; }
    private sealed class LimbState
    {
        public readonly OneEuroFilter[] Filters = new OneEuroFilter[8];
        public bool Updated;
    }

    private readonly List<Request> requests = new List<Request>();
    private readonly List<PoseTrack> candidates = new List<PoseTrack>();
    private readonly Dictionary<PoseTrack, LimbState> states = new Dictionary<PoseTrack, LimbState>();
    private readonly List<PoseTrack> stale = new List<PoseTrack>();
    private readonly Dictionary<int, Tensor<float>> inputTensors = new Dictionary<int, Tensor<float>>();
    private readonly float[] limbPoints = new float[HandKeypoints * 3];
    private PoseRunner pose;

    private Tensor<float> rowsTensor;
    private AsyncGPUReadbackRequest readback;
    private bool readbackPending;
    private float[] rows;
    /// <summary>Per request: PointCount x (x, y, score) in image pixels</summary>
    private float[] points;
    private double resultTime;
    private Vector2 frameSize;

    private ComputeShader shader;
    private int cropKernel;
    private ComputeBuffer cropBuffer;
    private readonly Vector4[] cropData = new Vector4[MaxPersonsLimit];
#endregion

#region Setup
    /// <summary>True if the runner exists and has a model (assigned or at <see cref="DefaultModelPath"/> in Resources)</summary>
    public static bool IsAvailable(WholeBodyRunner runner) =>
        runner != null && (runner.ModelAsset != null || Resources.Load<ModelAsset>(DefaultModelPath) != null);

    /// <summary>True while this stage runs; <see cref="PoseRunner.BuildField"/> then applies the limb ends</summary>
    public bool IsActiveStage => enabled && IsEnabled && IsPrepared;

    /// <summary>The pose stage whose persons this stage follows (set by <see cref="PoseRunner.AttachWholeBody"/>)</summary>
    internal void AttachPose(PoseRunner runner) { pose = runner; }

    /// <summary>Forget all limb ends (source switch, seek)</summary>
    public void ResetTracking()
    {
        requests.Clear();
        states.Clear();
    }

    protected override void Awake()
    {
        if (ModelAsset == null) ModelAsset = Resources.Load<ModelAsset>(DefaultModelPath);
        if (ModelAsset == null)
        {
            Debug.Log("Whole body: no RTMW ONNX found, the hand and foot bones follow the forearms and shins. See Models/Pose/README.md.", this);
            enabled = false;
            return;
        }
        SetDimensions();
        base.Awake();
    }

    protected override void OnEnable()
    {
        SetDimensions();
        base.OnEnable();
    }

    private void SetDimensions()
    {
        InputWidth = CropWidth;
        InputHeight = CropHeight;
        OutputWidth = OutputHeight = 1; // no image output
    }

    protected override void PrepareModel()
    {
        var model = ModelLoader.Load(ModelAsset);
        var graph = new FunctionalGraph();
        var input = graph.AddInput(DataType.Float, new DynamicTensorShape(-1, 3, CropHeight, CropWidth));
        var outputs = Functional.Forward(model, input);
        // (N, 133, 384) and (N, 133, 512) -> foot and hand keypoints: arg max and max of each distribution -> one (N, 192) row per person
        FunctionalTensor Used(FunctionalTensor simcc) => Functional.Concat(new[]
            { simcc[.., FirstFootKeypoint..(FirstFootKeypoint + 2 * FootKeypoints), ..], simcc[.., FirstHandKeypoint..KeypointCount, ..] }, 1);
        var x = Used(outputs[0]);
        var y = Used(outputs[1]);
        var columns = new[]
        {
            Functional.ArgMax(x, 2, true).Float(), Functional.ArgMax(y, 2, true).Float(),
            Functional.ReduceMax(x, 2, true), Functional.ReduceMax(y, 2, true)
        };
        runtimeModel = graph.Compile(Functional.Reshape(Functional.Concat(columns, 2), new[] { -1, RowStride }));

        rows = new float[MaxPersonsLimit * RowStride];
        points = new float[MaxPersonsLimit * PointCount * 3];
        var asset = Resources.Load<ComputeShader>(ComputeShaderPath);
        if (asset == null) throw new InvalidOperationException("Missing compute shader: " + ComputeShaderPath);
        shader = Instantiate(asset); // private bindings
        cropKernel = shader.FindKernel("CropPersons");
        cropBuffer = new ComputeBuffer(MaxPersonsLimit, sizeof(float) * 4);
        shader.SetInt("InputIsLinear", QualitySettings.activeColorSpace == ColorSpace.Linear ? 1 : 0);
    }
#endregion

#region Model Execution
    /// <summary>Crop box of a person box (image pixels): centre and width of the 3:4 crop with <see cref="BoxPadding"/></summary>
    public static void CropBox(float x1, float y1, float x2, float y2, out float centerX, out float centerY, out float width)
    {
        centerX = 0.5f * (x1 + x2);
        centerY = 0.5f * (y1 + y2);
        float w = Mathf.Abs(x2 - x1) * BoxPadding, h = Mathf.Abs(y2 - y1) * BoxPadding;
        width = Mathf.Max(1f, Mathf.Max(w, h * CropWidth / CropHeight));
    }

    /// <summary>Measures the hands and feet of the persons tracked by the pose stage (their state after the last frame) in the camera snapshot</summary>
    public override IEnumerator RunModel(params Texture[] inputs)
    {
        var frame = inputs[0];
        requests.Clear();
        if (pose == null) pose = FindAnyObjectByType<PoseRunner>();
        if (frame != null && pose != null && pose.FieldContentSize.x > 0f && pose.FieldContentSize.y > 0f)
        {
            frameSize = new Vector2(frame.width, frame.height);
            float sx = frame.width / pose.FieldContentSize.x, sy = frame.height / pose.FieldContentSize.y;
            candidates.Clear();
            candidates.AddRange(pose.Tracks);
            candidates.Sort((a, b) => a.Missed.CompareTo(b.Missed));
            for (int i = 0; i < candidates.Count && requests.Count < Mathf.Min(MaxPersons, MaxPersonsLimit); i++)
            {
                var track = candidates[i];
                CropBox(track.X1 * sx, track.Y1 * sy, track.X2 * sx, track.Y2 * sy, out float cx, out float cy, out float width);
                requests.Add(new Request { Track = track, CenterX = cx, CenterY = cy, Width = width });
            }
        }
        yield return Infer(frame);
    }

    /// <summary>
    /// Runs the model on given person boxes (image pixels) without the pose stage (validation); read with <see cref="GetPoints"/>, or pass
    /// the persons' tracks to receive the limb ends with <see cref="Apply"/>.
    /// </summary>
    public IEnumerator RunBoxes(Texture frame, IList<Rect> boxes, IList<PoseTrack> tracks = null)
    {
        requests.Clear();
        frameSize = new Vector2(frame.width, frame.height);
        for (int i = 0; i < boxes.Count && i < MaxPersonsLimit; i++)
        {
            CropBox(boxes[i].xMin, boxes[i].yMin, boxes[i].xMax, boxes[i].yMax, out float cx, out float cy, out float width);
            requests.Add(new Request { Track = tracks != null && i < tracks.Count ? tracks[i] : null, CenterX = cx, CenterY = cy, Width = width });
        }
        yield return Infer(frame);
    }

    /// <summary>Persons measured by the last inference that are not yet consumed by <see cref="Apply"/></summary>
    public int PendingPersons => requests.Count;

    /// <summary>The <see cref="PointCount"/> keypoints of a pending person as x, y (image pixels), score</summary>
    public void GetPoints(int person, float[] result)
    {
        if (person < 0 || person >= requests.Count) throw new ArgumentOutOfRangeException(nameof(person));
        Array.Copy(points, person * PointCount * 3, result, 0, PointCount * 3);
    }

    private IEnumerator Infer(Texture frame)
    {
        int count = requests.Count;
        LastPersons = count;
        if (count == 0 || frame == null)
        {
            requests.Clear();
            OutputFrameId = InputFrameId; // no person to measure is a valid result
            yield break;
        }
        for (int i = 0; i < count; i++) cropData[i] = new Vector4(requests[i].CenterX, requests[i].CenterY, requests[i].Width, 0f);
        cropBuffer.SetData(cropData, 0, 0, count);
        var input = GetInputTensor(count);
        shader.SetTexture(cropKernel, "Frame", frame);
        shader.SetInt("FrameWidth", frame.width);
        shader.SetInt("FrameHeight", frame.height);
        shader.SetBuffer(cropKernel, "Crops", cropBuffer);
        shader.SetBuffer(cropKernel, "InputTensor", ComputeTensorData.Pin(input).buffer);
        shader.Dispatch(cropKernel, Mathf.CeilToInt(CropWidth / 8f), Mathf.CeilToInt(CropHeight / 8f), count);
        schedule = worker.ScheduleIterable(input);
        yield return RunInference();
    }

    protected override void PeekOutput()
    {
        rowsTensor = worker.PeekOutput(0) as Tensor<float>;
        readbackPending = rowsTensor != null;
        if (readbackPending)
            readback = AsyncGPUReadback.Request(ComputeTensorData.Pin(rowsTensor).buffer, requests.Count * RowStride * sizeof(float), 0);
    }

    protected override bool RequestsDone() => !readbackPending || readback.done;

    protected override void ReadOutput()
    {
        if (!readbackPending)
        {
            requests.Clear();
            return;
        }
        readbackPending = false;
        rowsTensor = null; // owned by the worker
        if (readback.hasError)
        {
            Debug.LogWarning("Whole body: keypoint readback failed; this frame has no hand or foot ends.", this);
            requests.Clear();
            return;
        }
        var data = readback.GetData<float>();
        int count = Mathf.Min(requests.Count, data.Length / RowStride);
        if (count < requests.Count) requests.RemoveRange(count, requests.Count - count);
        Unity.Collections.NativeArray<float>.Copy(data, 0, rows, 0, count * RowStride);
        for (int f = 0; f < count; f++)
            DecodeRow(rows, f * RowStride, requests[f].CenterX, requests[f].CenterY, requests[f].Width, points, f * PointCount * 3);
        resultTime = InputCapturedAt;
    }

    /// <summary>
    /// One read-back row (PointCount x (x bin, y bin, max x, max y)) to PointCount x (x, y, score) in image pixels. SimCC has 2 bins per crop
    /// pixel; the score is the smaller maximum of both distributions (as in MMPose).
    /// </summary>
    public static void DecodeRow(float[] row, int offset, float centerX, float centerY, float cropWidth, float[] result, int resultOffset)
    {
        float s = cropWidth / CropWidth;
        for (int i = 0; i < PointCount; i++)
        {
            int o = offset + i * 4, r = resultOffset + i * 3;
            result[r] = centerX + (0.5f * row[o] - 0.5f * CropWidth) * s;
            result[r + 1] = centerY + (0.5f * row[o + 1] - 0.5f * CropHeight) * s;
            float score = Mathf.Min(row[o + 2], row[o + 3]);
            result[r + 2] = float.IsNaN(score) ? 0f : score;
        }
    }

    public override void DisposeOutput() { rowsTensor = null; }

    private Tensor<float> GetInputTensor(int batch)
    {
        if (!inputTensors.TryGetValue(batch, out var tensor))
        {
            tensor = new Tensor<float>(new TensorShape(batch, 3, CropHeight, CropWidth));
            inputTensors[batch] = tensor;
        }
        return tensor;
    }
#endregion

#region Limb ends
    /// <summary>
    /// Writes the hand and foot ends of this frame's result into <see cref="PoseTrack.LimbEnds"/> (pixels of the field) and lets ends that
    /// were not measured fade back to the limb directions. Called by <see cref="PoseRunner.BuildField"/> after tracking, before the bones
    /// are built.
    /// </summary>
    public void Apply(IReadOnlyList<PoseTrack> tracks, Vector2 fieldContentSize, long frameId)
    {
        foreach (var state in states.Values) state.Updated = false;
        if (IsPrepared && OutputFrameId >= 0 && OutputFrameId == frameId && frameSize.x > 0f && frameSize.y > 0f)
        {
            float fx = fieldContentSize.x / frameSize.x, fy = fieldContentSize.y / frameSize.y;
            for (int f = 0; f < requests.Count; f++)
            {
                var track = requests[f].Track;
                if (track == null || track.Missed > 0) continue; // a person the pose model lost keeps fading
                if (!states.TryGetValue(track, out var state))
                {
                    state = new LimbState();
                    for (int i = 0; i < state.Filters.Length; i++) state.Filters[i] = new OneEuroFilter(SmoothingMinCutoff, SmoothingBeta);
                    states[track] = state;
                }
                for (int limb = 0; limb < 4; limb++) ApplyLimb(track, state, f, limb, fx, fy);
                state.Updated = true;
            }
        }
        // Results are consumed once (the same frame may be processed again after a settings change)
        requests.Clear();

        int measured = 0;
        stale.Clear();
        foreach (var track in tracks)
        {
            bool updated = states.TryGetValue(track, out var state) && state.Updated;
            for (int limb = 0; limb < 4; limb++)
            {
                int w = limb * 3 + 2;
                if (!updated) track.LimbEnds[w] *= MissedDecay;
                if (track.LimbEnds[w] < 1e-3f) track.LimbEnds[w] = 0f;
                if (track.LimbEnds[w] > 0f) measured++;
            }
        }
        foreach (var track in states.Keys)
        {
            bool present = false;
            foreach (var t in tracks) if (ReferenceEquals(t, track)) { present = true; break; }
            if (!present) stale.Add(track);
        }
        foreach (var track in stale) states.Remove(track);
        LastEnds = measured;
    }

    /// <summary>Limb 0 left hand, 1 right hand, 2 left foot, 3 right foot (the order of <see cref="Skeleton.EndValues"/>)</summary>
    private void ApplyLimb(PoseTrack track, LimbState state, int person, int limb, float fx, float fy)
    {
        bool hand = limb < 2;
        int count = hand ? HandKeypoints : FootKeypoints;
        int first = hand ? 2 * FootKeypoints + limb * HandKeypoints : (limb - 2) * FootKeypoints;
        float sum = 0f;
        for (int i = 0; i < count; i++)
        {
            int p = (person * PointCount + first + i) * 3;
            limbPoints[i * 3] = points[p] * fx;
            limbPoints[i * 3 + 1] = points[p + 1] * fy;
            limbPoints[i * 3 + 2] = points[p + 2];
            sum += points[p + 2];
        }
        int v = limb * 3;
        float weight = Skeleton.Smoothstep(ScoreLow, ScoreHigh, sum / count);
        float endX, endY;
        bool found;
        if (hand)
        {
            int wrist = limb == 0 ? Skeleton.LeftWrist : Skeleton.RightWrist;
            found = Skeleton.HandEnd(limbPoints, 0, track.Keypoints[wrist * 3], track.Keypoints[wrist * 3 + 1], MinPointScore, out endX, out endY);
        }
        else found = Skeleton.FootEnd(limbPoints, 0, MinPointScore, out endX, out endY);
        if (weight <= 0f || !found)
        {
            track.LimbEnds[v + 2] *= MissedDecay;
            return;
        }
        var xFilter = state.Filters[limb * 2];
        var yFilter = state.Filters[limb * 2 + 1];
        xFilter.MinCutoff = yFilter.MinCutoff = SmoothingMinCutoff;
        xFilter.Beta = yFilter.Beta = SmoothingBeta;
        track.LimbEnds[v] = TemporalSmoothing ? xFilter.Filter(endX, resultTime) : endX;
        track.LimbEnds[v + 1] = TemporalSmoothing ? yFilter.Filter(endY, resultTime) : endY;
        track.LimbEnds[v + 2] = weight;
    }
#endregion

    private void OnDestroy()
    {
        if (readbackPending) readback.WaitForCompletion();
        if (worker != null) worker.Dispose();
        foreach (var tensor in inputTensors.Values) tensor.Dispose();
        inputTensors.Clear();
        cropBuffer?.Release();
        if (shader != null) Destroy(shader);
    }
}
