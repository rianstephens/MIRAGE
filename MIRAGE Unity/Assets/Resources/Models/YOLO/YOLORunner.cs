using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.UI;


public enum YoloOutputFormat
{
    Auto = 0,
    DenseAnchors = 1,
    EndToEnd = 2
}

/// <summary>
/// YOLO Segmentation: Model downloaded from https://docs.ultralytics.com/tasks/segment/#models
/// Supports both Ultralytics YOLO27 and YOLO26 (as well as YOLO11/YOLOv8) ONNX segmentation exports:
/// 
/// 1. End-to-End / NMS-free exports (default `end2end=True` in YOLO26/YOLO27, and native query-based
///    Transformer heads in YOLO27m-seg / YOLO27l-seg):
///    - Input shape: (1, 3, H, W) BCHW (e.g., 640x640 or 800x800)
///    - Output 0: (1, MaxDet, 6 + NumProtos), e.g. (1, 300, 38) -> [x1, y1, x2, y2, score, class_id, 32 mask coefs]
///    - Output 1: (1, NumProtos, H/4, W/4), e.g. (1, 32, 160, 160) or (1, 32, 200, 200)
///
/// 2. Dense one-to-many anchor exports (`end2end=False`, e.g., YOLO26s-seg or YOLO27n/s-seg dense):
///    - Output 0: (1, 4 + YOLOClasses + NumProtos, NumAnchors), e.g. (1, 116, 8400) -> [cx, cy, w, h, classes..., coefs...]
///    - Output 1: (1, NumProtos, H/4, W/4)
///
/// Author: J-Britten (updated for YOLO27 / NMS-free End-to-End ONNX compatibility)
/// </summary>
public class YOLOSegmentationRunner : SegmentationRunner
{
#region Variables
    
    /// <summary>
    /// By which factor YOLO downscales the mask output when static prototype dimensions are unavailable. Default: 4
    /// </summary>
    [HideInInspector]
    public int MaskScalingFactor = 4;

    [Tooltip("Auto-detects Dense (end2end=False, e.g. 1x116x8400) vs End-to-End NMS-free (end2end=True / YOLO27m/l-seg, e.g. 1x300x38) ONNX outputs.")]
    public YoloOutputFormat OutputFormat = YoloOutputFormat.Auto;

    [Min(1)]
    [Tooltip("Number of prototype mask channels in output1 (32 for standard Ultralytics YOLO26/YOLO27 segmentation models).")]
    public int MaskPrototypeCount = 32;

    [HideInInspector]
    public YoloOutputFormat ActiveOutputFormat { get; private set; } = YoloOutputFormat.DenseAnchors;
    
    [Tooltip("Enabled if the Output shape should be clipped to match the original Image input ratio. " +
             "If disabled, the output will be a square image with padding. The original aspect ratio will be preserved.")]
    public bool ClipPadding = true;

    public int YOLOClasses = 80; //replace this with count from text asset later labels
    
    /// <summary>
    /// Intersection Over Union (IoU) threshold for Non-Maximum Suppression (NMS). 
    /// Lower values result in fewer detections by eliminating overlapping boxes, useful for reducing duplicates.
    /// </summary>
    public float iouThreshold = 0.7f;
    
    /// <summary>
    /// Sets the minimum confidence threshold for detections. 
    /// Objects detected with confidence below this threshold will be disregarded. 
    /// Adjusting this value can help reduce false positives.
    /// </summary>
    public float scoreThreshold = 0.25f;

    /// <summary>
    /// Threshold for the mask values. Default: 0.25
    /// We use this to remove noise from the mask
    /// </summary>
    public float maskThreshold = 0.25f;
    public Texture2D InputTexture;
    public RawImage InputImage; //Image to display the input texture

    //Input Tensor
    private Tensor<float> inputTensor;

    // Detection stage (main worker): candidate rows (C, 6) = x1, y1, x2, y2, score, class in model-input pixels, their mask
    // coefficients (C, P) and the flattened prototypes (P, H*W). All three are owned by the worker.
    private Tensor<float> candidatesTensor, coefsTensor, protosTensor;
    private int candidateCount;
    private float candidateMinScore, candidateIou;
    private float[] candidateRows;
    private readonly CandidateSelector selector = new CandidateSelector();
    private int[] picked;
    private int[][] pickedExact;
    private AsyncGPUReadbackRequest candidatesReadback;
    private bool candidatesPending;

    // Mask stage: masks (N, 1, OutputHeight, OutputWidth) of the picked candidates, owned by maskWorker
    private Model maskModel;
    private Worker maskWorker;
    private Tensor<int> indicesTensor;
    private Tensor<float> maskTensor; // mask logits at prototype resolution (CompileMaskGraph)
    private int[] logitSize;
    private Vector4 logitScaleBias;

    private float[] rawBoxes; // picked boxes (cx, cy, w, h) in model-input pixels
    private ComputeBuffer rawBoxBuffer;
    private Tensor<float> bboxTensor;
    private bool bboxTensorStale = true;

    /// <summary>Boxes (N, 4: centre x, centre y, width, height in model-input pixels) of this frame's detections; null without detections</summary>
    public Tensor<float> BBoxTensor {
        get {
            if (bboxTensorStale)
            {
                bboxTensor?.Dispose();
                bboxTensor = numDetections > 0 ? new Tensor<float>(new TensorShape(numDetections, 4), rawBoxes[..(numDetections * 4)]) : null;
                bboxTensorStale = false;
            }
            return bboxTensor;
        }
    }

    public override int NumObjDetected => numDetections;

    /// <summary>
    /// Size in pixels of the area of the output buffer that contains the image, i.e. without padding.
    /// <see cref="BBoxes"/> are in pixels of the output buffer.
    /// </summary>
    public Vector2 OutputContentSize => ClipPadding
        ? new Vector2(OutputWidth, OutputHeight)
        : new Vector2(OutputWidth * (float)scaledWidth / InputWidth, OutputHeight * (float)scaledHeight / InputHeight);
    //Output Data (CPU)
    public float[] BBoxes {
        get {
            return bboxData;
        }
    }
    public int[] LabelIDs {
        get {
            return labelIDData;
        }
    }

    public float[] Scores {
        get {
            return scoresData;
        }
    }

    private int[] labelIDData;
    private float[] bboxData;
    private float[] scoresData;

    

    //Pre Processing Variables
    private TextureTransform inputTextureTransform;

    /// <summary>
    /// This shader takes the masks tensor in form of a buffer as input
    /// It takes the NxWxHx1 and turns it into a 1xWxH where each pixel has the ID of the mask that most likely belongs to
    /// </summary>
    private ComputeShader instanceSegmentationShader;
    private int instanceSegmentationKernel;

    /// <summary>
    /// Number of detected objects each iteration, is used for internal calculations
    /// </summary>
    private int numDetections = 0;


    /// <summary>
    /// Shader that is used to visualize everything YOLO detected
    /// </summary>
    private ComputeShader visualizationShader;
    private RenderTexture visualizationTexture;
    private int visualizationKernel;

    /// <summary>Compact per-detection buffers (labels, boxes scaled to output pixels, scores), uploaded from the CPU selection</summary>
    private ComputeBuffer labelIDsOutputBuffer, bboxOutputBuffer, scoresOutputBuffer;
    private Vector2 boxScale;
    private int clearMaskKernel;

    /// <summary>
    /// Whether consumers need <see cref="BBoxes"/>, <see cref="LabelIDs"/> and <see cref="Scores"/> on the CPU. The detections are always
    /// selected on the CPU (<see cref="CandidateSelector"/>), so they are always available; consumers still set this to declare the need.
    /// </summary>
    [NonSerialized]
    public bool RequireCpuMetadataReadback = true;

    public ComputeBuffer ClassIdsBuffer { get => labelIDsOutputBuffer; }

    public ComputeBuffer BBoxBuffer { get => bboxOutputBuffer; }

    public ComputeBuffer ScoresBuffer { get => scoresOutputBuffer; }

#endregion


#region Model Execution

    public override IEnumerator RunModel(params Texture[] inputs) {
        if (InputImage != null) InputImage.texture = inputs[0];
        TextureConverter.ToTensor(inputs[0], inputTensor, inputTextureTransform);
        schedule = worker.ScheduleIterable(inputTensor);

        yield return RunInference();
    }

    protected override bool RequestsDone() => !candidatesPending || candidatesReadback.done;

    /// <summary>The detection stage is scheduled: read its candidate rows back without waiting (no CPU work inside the schedule)</summary>
    protected override void PeekOutput() {
        candidatesTensor = worker.PeekOutput(0) as Tensor<float>;
        coefsTensor = worker.PeekOutput(1) as Tensor<float>;
        protosTensor = worker.PeekOutput(2) as Tensor<float>;
        candidatesPending = candidatesTensor != null;
        if (candidatesPending)
            candidatesReadback = AsyncGPUReadback.Request(ComputeTensorData.Pin(candidatesTensor).buffer, candidateCount * 6 * sizeof(float), 0);
    }

    /// <summary>Selects the detections on the CPU, uploads them and schedules their masks and the instance buffer</summary>
    protected override void ReadOutput()
    {
        Array.Clear(labelIDData, 0, labelIDData.Length);
        Array.Clear(bboxData, 0, bboxData.Length);
        Array.Clear(scoresData, 0, scoresData.Length);
        numDetections = 0;
        bboxTensorStale = true;
        if (!candidatesPending) { ClearInstanceMask(); return; }
        candidatesPending = false;
        if (candidatesReadback.hasError)
        {
            ClearInstanceMask();
            Debug.LogError("YOLO candidate GPU readback failed; this frame has no detections.", this);
            return;
        }
        candidatesReadback.GetData<float>().CopyTo(candidateRows);
        numDetections = selector.Select(candidateRows, candidateCount, 6, candidateMinScore, candidateIou, MaxObjects, picked);
        for (int i = 0; i < numDetections; i++)
        {
            int o = picked[i] * 6;
            float x1 = candidateRows[o], y1 = candidateRows[o + 1], x2 = candidateRows[o + 2], y2 = candidateRows[o + 3];
            rawBoxes[i * 4] = 0.5f * (x1 + x2);
            rawBoxes[i * 4 + 1] = 0.5f * (y1 + y2);
            rawBoxes[i * 4 + 2] = x2 - x1;
            rawBoxes[i * 4 + 3] = y2 - y1;
            bboxData[i * 4] = rawBoxes[i * 4] * boxScale.x;
            bboxData[i * 4 + 1] = rawBoxes[i * 4 + 1] * boxScale.y;
            bboxData[i * 4 + 2] = rawBoxes[i * 4 + 2] * boxScale.x;
            bboxData[i * 4 + 3] = rawBoxes[i * 4 + 3] * boxScale.y;
            scoresData[i] = candidateRows[o + 4];
            labelIDData[i] = Mathf.RoundToInt(candidateRows[o + 5]);
        }
        if (numDetections == 0)
        {
            ClearInstanceMask();
            return;
        }
        labelIDsOutputBuffer.SetData(labelIDData, 0, 0, numDetections);
        bboxOutputBuffer.SetData(bboxData, 0, 0, numDetections * 4);
        scoresOutputBuffer.SetData(scoresData, 0, 0, numDetections);
        rawBoxBuffer.SetData(rawBoxes, 0, 0, numDetections * 4);

        indicesTensor?.Dispose();
        // The tensor copies its whole source array, so it gets one of exactly N indices
        if (pickedExact[numDetections] == null) pickedExact[numDetections] = new int[numDetections];
        Array.Copy(picked, pickedExact[numDetections], numDetections);
        indicesTensor = new Tensor<int>(new TensorShape(numDetections), pickedExact[numDetections]);
        maskWorker.Schedule(indicesTensor, coefsTensor, protosTensor);
        maskTensor = maskWorker.PeekOutput(0) as Tensor<float>;
        CreateInstanceSegmentationMask();
    }
#endregion

#region Model Preparation
    protected override void PrepareModel()
    {
        CalculateScaleAndPadding();
        int[] padding = new int[] { 0, pad_w, 0, pad_h };

        inputTextureTransform = new TextureTransform()
            .SetDimensions(scaledWidth, scaledHeight, 3)
            .SetChannelSwizzle(ChannelSwizzle.RGBA)
            .SetTensorLayout(TensorLayout.NCHW);
        inputTensor = new Tensor<float>(new TensorShape(1, 3, scaledHeight, scaledWidth));

        var model = ModelLoader.Load(ModelAsset);
        string assetName = ModelAsset != null ? ModelAsset.name : null;

        // Probe symbolic output metadata once so Auto mode can distinguish Dense (1, 116, 8400)
        // from End-to-End / YOLO27 NMS-free (1, 300, 38) and read prototype mask dimensions (e.g. 160x160 or 200x200).
        var probeGraph = new FunctionalGraph();
        var probeInput = probeGraph.AddInput(
            DataType.Float,
            scaledHeight > 0 && scaledWidth > 0
                ? new DynamicTensorShape(1, 3, scaledHeight, scaledWidth)
                : new DynamicTensorShape(1, 3, -1, -1));
        probeInput = Functional.Pad(probeInput, padding, paddingValue);
        var probeOutputs = Functional.Forward(model, probeInput);
        string boxesDesc = probeOutputs != null && probeOutputs.Length > 0 && probeOutputs[0] != null ? probeOutputs[0].ToString() : null;
        string protosDesc = probeOutputs != null && probeOutputs.Length > 1 && probeOutputs[1] != null ? probeOutputs[1].ToString() : null;

        ResolveOutputLayout(
            boxesDesc,
            protosDesc,
            assetName,
            YOLOClasses,
            MaskPrototypeCount,
            OutputFormat,
            out YoloOutputFormat resolvedFormat,
            out bool transposeEndToEnd,
            out int protoCount,
            out int protoHeight,
            out int protoWidth);
        try
        {
            runtimeModel = CompileSegmentationGraph(model, padding, resolvedFormat, transposeEndToEnd, protoCount, protoHeight, protoWidth);
            ActiveOutputFormat = resolvedFormat;
        }
        catch (Exception primaryError) when (OutputFormat == YoloOutputFormat.Auto)
        {
            var fallbackFormat = resolvedFormat == YoloOutputFormat.EndToEnd
                ? YoloOutputFormat.DenseAnchors
                : YoloOutputFormat.EndToEnd;
            Debug.LogWarning($"YOLO: Auto format '{resolvedFormat}' failed graph compilation ({primaryError.Message}); retrying '{fallbackFormat}'.", this);
            runtimeModel = CompileSegmentationGraph(model, padding, fallbackFormat, false, protoCount, protoHeight, protoWidth);
            ActiveOutputFormat = fallbackFormat;
        }
        // Candidate rows: anchors (dense, 1 x channels x anchors) or queries (end-to-end, 1 x queries x columns, or transposed)
        int[] boxDims = ParseShapeDimensions(boxesDesc);
        bool queriesFirst = ActiveOutputFormat == YoloOutputFormat.EndToEnd && !(transposeEndToEnd && ActiveOutputFormat == resolvedFormat);
        candidateCount = boxDims.Length >= 3 ? (queriesFirst ? boxDims[1] : boxDims[2]) : -1;
        if (candidateCount <= 0)
            throw new InvalidOperationException($"YOLO: the number of candidate rows is unknown (output {boxesDesc}); export the ONNX with a fixed input size.");
        maskWorker = new Worker(maskModel, BackendType.GPUCompute);
        candidateRows = new float[candidateCount * 6];
        picked = new int[MaxObjects];
        pickedExact = new int[MaxObjects + 1][];
        rawBoxes = new float[MaxObjects * 4];

        PreparePostProcessing();
    }

    private Model CompileSegmentationGraph(
        Model model,
        int[] padding,
        YoloOutputFormat format,
        bool transposeEndToEnd,
        int protoCount,
        int protoHeight,
        int protoWidth)
    {
        int scaleFactor = Mathf.Max(1, MaskScalingFactor);
        int internalMaskWidth = protoWidth > 0 ? protoWidth : Mathf.Max(1, InputWidth / scaleFactor);
        int internalMaskHeight = protoHeight > 0 ? protoHeight : Mathf.Max(1, InputHeight / scaleFactor);
        int pad_h_scaled = InputHeight > 0 ? Mathf.RoundToInt((float)pad_h * internalMaskHeight / InputHeight) : 0;
        int pad_w_scaled = InputWidth > 0 ? Mathf.RoundToInt((float)pad_w * internalMaskWidth / InputWidth) : 0;

        var graph = new FunctionalGraph();
        var input = graph.AddInput(
            DataType.Float,
            scaledHeight > 0 && scaledWidth > 0
                ? new DynamicTensorShape(1, 3, scaledHeight, scaledWidth)
                : new DynamicTensorShape(1, 3, -1, -1));

        input = Functional.Pad(input, padding, paddingValue);
        var outputs = Functional.Forward(model, input);
        var boxes_scores = outputs[0];
        var maskPrototypes = outputs[1];

        FunctionalTensor candidates;
        FunctionalTensor mask_coefs;

        if (format == YoloOutputFormat.EndToEnd)
        {
            // End-to-End / NMS-free layout (YOLO27m-seg, YOLO27l-seg, or YOLO26/YOLO27 exported with end2end=True):
            // outputs[0] is (1, MaxDet, 6 + protoCount), where columns are [x1, y1, x2, y2, score, class_id, mask_coefs...].
            var detections = boxes_scores[0, .., ..];
            if (transposeEndToEnd)
                detections = Functional.Transpose(detections, 0, 1);

            // [x1, y1, x2, y2, score, class]; one-to-one heads have no duplicates, so the selection only drops rows below the score
            candidates = detections[.., 0..6];
            candidateIou = 1f;
            candidateMinScore = Mathf.Max(scoreThreshold, 1e-5f);
            mask_coefs = detections[.., 6..(6 + protoCount)];
        }
        else
        {
            // Dense anchor layout (end2end=False, e.g. (1, 116, 8400)): [cx, cy, w, h, classes..., mask_coefs...]
            var centerToCorners = Functional.Constant(new TensorShape(4, 4), new float[]
            {
                 1f,    0f,    1f,   0f,
                 0f,    1f,    0f,   1f,
                -0.5f,  0f,    0.5f, 0f,
                 0f,   -0.5f,  0f,   0.5f
            });

            int classUpper = 4 + Mathf.Max(1, YOLOClasses);
            var boxCoords = Functional.Transpose(boxes_scores[0, 0..4, ..], 0, 1);
            var allScores = boxes_scores[0, 4..classUpper, ..];
            var scores = Functional.Unsqueeze(Functional.ReduceMax(allScores, 0), -1);
            var classIDs = Functional.Unsqueeze(Functional.Float(Functional.ArgMax(allScores, 0)), -1);
            var boxCorners = Functional.MatMul(boxCoords, centerToCorners);
            candidates = Functional.Concat(new[] { boxCorners, scores, classIDs }, 1);
            candidateIou = iouThreshold;
            candidateMinScore = scoreThreshold;
            mask_coefs = Functional.Transpose(boxes_scores[0, classUpper.., ..], 0, 1);
        }
        var flatPrototypes = Functional.Reshape(maskPrototypes, new int[] { protoCount, -1 });
        maskModel = CompileMaskGraph(protoCount, internalMaskHeight, internalMaskWidth, pad_h_scaled, pad_w_scaled);
        return graph.Compile(new[] { candidates, mask_coefs, flatPrototypes });
    }

    /// <summary>
    /// Mask stage: the mask logits (N + 1, H*W) at prototype resolution of the picked candidates (row 0 is zero: it keeps M >= 1 for the
    /// GEMM). InstanceSegmentationShader upsamples them per pixel (the bilinear Resize of Functional.Interpolate) and thresholds the
    /// logit, so no full-resolution mask is stored per object. Inputs: picked candidate indices (N), coefficients (C, P), flattened
    /// prototypes (P, H*W).
    /// </summary>
    private Model CompileMaskGraph(int protoCount, int internalMaskHeight, int internalMaskWidth, int pad_h_scaled, int pad_w_scaled)
    {
        var graph = new FunctionalGraph();
        var indices = graph.AddInput(DataType.Int, new DynamicTensorShape(-1));
        var coefs = graph.AddInput(DataType.Float, new DynamicTensorShape(-1, protoCount));
        var flatPrototypes = graph.AddInput(DataType.Float, new DynamicTensorShape(protoCount, -1));
        var mask_coefs = Functional.Gather(coefs, 0, Functional.BroadcastTo(Functional.Unsqueeze(indices, -1), new int[] { protoCount }));
        var dummyCoef = Functional.Constant(new TensorShape(1, protoCount), new float[protoCount]);
        var paddedCoefs = Functional.Concat(new FunctionalTensor[] { dummyCoef, mask_coefs }, 0);

        // The pixel (x, y) of the masks samples the prototype grid without its letterbox padding when ClipPadding is set
        int sourceHeight = ClipPadding ? Mathf.Max(1, internalMaskHeight - pad_h_scaled) : internalMaskHeight;
        int sourceWidth = ClipPadding ? Mathf.Max(1, internalMaskWidth - pad_w_scaled) : internalMaskWidth;
        float scaleX = (float)sourceWidth / OutputWidth, scaleY = (float)sourceHeight / OutputHeight;
        logitSize = new[] { internalMaskWidth, internalMaskHeight, sourceWidth, sourceHeight };
        logitScaleBias = new Vector4(scaleX, scaleY, 0.5f * scaleX - 0.5f, 0.5f * scaleY - 0.5f);
        return graph.Compile(Functional.MatMul(paddedCoefs, flatPrototypes));
    }

    public static void ResolveOutputLayout(
        string boxesDescriptor,
        string prototypesDescriptor,
        string modelAssetName,
        int configuredClasses,
        int configuredPrototypes,
        YoloOutputFormat requestedFormat,
        out YoloOutputFormat resolvedFormat,
        out bool transposeEndToEnd,
        out int protoCount,
        out int protoHeight,
        out int protoWidth)
    {
        protoCount = Mathf.Max(1, configuredPrototypes);
        protoHeight = 0;
        protoWidth = 0;
        transposeEndToEnd = false;

        int[] protoDims = ParseShapeDimensions(prototypesDescriptor);
        if (protoDims.Length >= 4)
        {
            if (protoDims[1] > 0) protoCount = protoDims[1];
            if (protoDims[2] > 0 && protoDims[3] > 0)
            {
                protoHeight = protoDims[2];
                protoWidth = protoDims[3];
            }
        }

        int[] boxDims = ParseShapeDimensions(boxesDescriptor);
        int expectedEndToEndCols = 6 + protoCount;
        int expectedDenseChannels = 4 + Mathf.Max(1, configuredClasses) + protoCount;

        if (requestedFormat == YoloOutputFormat.EndToEnd)
        {
            resolvedFormat = YoloOutputFormat.EndToEnd;
            if (boxDims.Length >= 3)
            {
                transposeEndToEnd = boxDims[1] == expectedEndToEndCols && boxDims[2] != expectedEndToEndCols;
                if (!transposeEndToEnd && protoDims.Length < 4 && boxDims[2] > 6 && boxDims[2] != expectedDenseChannels)
                    protoCount = boxDims[2] - 6;
            }
            return;
        }

        if (requestedFormat == YoloOutputFormat.DenseAnchors)
        {
            resolvedFormat = YoloOutputFormat.DenseAnchors;
            return;
        }

        if (boxDims.Length >= 3)
        {
            int d1 = boxDims[1];
            int d2 = boxDims[2];
            if (d2 == expectedEndToEndCols && d1 != expectedDenseChannels)
            {
                resolvedFormat = YoloOutputFormat.EndToEnd;
                return;
            }
            if (d1 == expectedDenseChannels)
            {
                resolvedFormat = YoloOutputFormat.DenseAnchors;
                return;
            }
            if (d1 == expectedEndToEndCols && d2 != expectedEndToEndCols)
            {
                resolvedFormat = YoloOutputFormat.EndToEnd;
                transposeEndToEnd = true;
                return;
            }
        }

        if (!string.IsNullOrEmpty(modelAssetName))
        {
            string lower = modelAssetName.ToLowerInvariant();
            if (lower.Contains("e2e") || lower.Contains("end2end") || lower.Contains("nmsfree") ||
                lower.Contains("yolo27m") || lower.Contains("yolo27l"))
            {
                resolvedFormat = YoloOutputFormat.EndToEnd;
                return;
            }
        }

        resolvedFormat = YoloOutputFormat.DenseAnchors;
    }

    /// <summary>Dimensions from the shape in a FunctionalTensor description, -1 for symbolic ones (also used by <see cref="PoseRunner"/>)</summary>
    internal static int[] ParseShapeDimensions(string descriptor)
    {
        if (string.IsNullOrWhiteSpace(descriptor)) return Array.Empty<int>();
        int close = descriptor.LastIndexOf(')');
        if (close <= 0) return Array.Empty<int>();
        int open = descriptor.LastIndexOf('(', close);
        if (open < 0 || close <= open + 1) return Array.Empty<int>();

        string[] parts = descriptor.Substring(open + 1, close - open - 1).Split(',');
        if (parts.Length < 2) return Array.Empty<int>();
        var dims = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            string token = parts[i].Trim();
            dims[i] = int.TryParse(token, out int value) ? value : -1;
        }
        return dims;
    }

#endregion

#region Post Processing
    private void PreparePostProcessing()
    {   
        rawBoxBuffer = new ComputeBuffer(MaxObjects, 4 * sizeof(float));
        OutputBuffer = new ComputeBuffer(OutputWidth * OutputHeight, sizeof(int) * 2);
        labelIDsOutputBuffer = new ComputeBuffer(MaxObjects, sizeof(int));
        bboxOutputBuffer = new ComputeBuffer(MaxObjects * 4, sizeof(float));
        scoresOutputBuffer = new ComputeBuffer(MaxObjects, sizeof(float));
        bboxData = new float[MaxObjects * 4];
        labelIDData = new int[MaxObjects];
        scoresData = new float[MaxObjects];

        instanceSegmentationShader = Instantiate(Resources.Load<ComputeShader>("Models/YOLO/InstanceSegmentationShader"));
        instanceSegmentationKernel = instanceSegmentationShader.FindKernel("InstanceSegmentation");
        clearMaskKernel = instanceSegmentationShader.FindKernel("ClearInstanceMask");
        instanceSegmentationShader.SetInt("MaskWidth", OutputWidth);
        instanceSegmentationShader.SetInt("MaskHeight", OutputHeight);

        var boxScale = new Vector4((float)OutputWidth / (ClipPadding ? scaledWidth : InputWidth),
            (float)OutputHeight / (ClipPadding ? scaledHeight : InputHeight), 0, 0);
        instanceSegmentationShader.SetVector("Scale", boxScale);
        instanceSegmentationShader.SetInts("LogitSize", logitSize);
        instanceSegmentationShader.SetVector("LogitScaleBias", logitScaleBias);
        float threshold = Mathf.Clamp(maskThreshold, 1e-6f, 1f - 1e-6f);
        instanceSegmentationShader.SetFloat("LogitThreshold", Mathf.Log(threshold / (1f - threshold)));
        this.boxScale = boxScale;

        if (PublishOutputToUI && OutputImage != null)
        {
            EnsureVisualizationResources();
        }
    }

    private void EnsureVisualizationResources()
    {
        if (visualizationShader == null)
        {
            visualizationShader = Instantiate(Resources.Load<ComputeShader>("Models/YOLO/InstanceSegmentationVisualizerShader"));
            visualizationKernel = visualizationShader.FindKernel("VisualizeSegmentation");
            visualizationShader.SetInt("TextureWidth", OutputWidth);
            visualizationShader.SetInt("TextureHeight", OutputHeight);
            visualizationShader.SetBool("ShowObjects", false);
        }
        if (visualizationTexture == null)
        {
            visualizationTexture = new RenderTexture(OutputWidth, OutputHeight, 0, RenderTextureFormat.ARGB32);
            visualizationTexture.enableRandomWrite = true;
            visualizationTexture.Create();
        }
    }

    private void CreateInstanceSegmentationMask()
    {
        if (numDetections == 0)
        {
            ClearInstanceMask();
            return;
        }
        
        instanceSegmentationShader.SetBuffer(instanceSegmentationKernel, "MaskLogits", ComputeTensorData.Pin(maskTensor).buffer);
        instanceSegmentationShader.SetBuffer(instanceSegmentationKernel, "BoundingBoxes", rawBoxBuffer);
        instanceSegmentationShader.SetBuffer(instanceSegmentationKernel, "LabelIDs", labelIDsOutputBuffer);
        instanceSegmentationShader.SetBuffer(instanceSegmentationKernel, "Scores", scoresOutputBuffer);
        instanceSegmentationShader.SetBuffer(instanceSegmentationKernel, "OutputBuffer", OutputBuffer);
        instanceSegmentationShader.SetInt("NumMasks", numDetections);
        
        instanceSegmentationShader.Dispatch(instanceSegmentationKernel, 
            Mathf.CeilToInt(OutputWidth / 8f), 
            Mathf.CeilToInt(OutputHeight / 8f), 
            1);

        if (PublishOutputToUI && OutputImage != null)
        {
            EnsureVisualizationResources();
            visualizationShader.SetBuffer(visualizationKernel, "InstanceBuffer", OutputBuffer);
            visualizationShader.SetTexture(visualizationKernel, "OutputTexture", visualizationTexture);
            visualizationShader.Dispatch(visualizationKernel, 
                Mathf.CeilToInt(OutputWidth / 8f), 
                Mathf.CeilToInt(OutputHeight / 8f), 
                1);
            OutputImage.texture = visualizationTexture;
        }
    }

    private void ClearInstanceMask()
    {
        instanceSegmentationShader.SetBuffer(clearMaskKernel, "OutputBuffer", OutputBuffer);
        instanceSegmentationShader.Dispatch(clearMaskKernel, Mathf.CeilToInt(OutputWidth / 8f), Mathf.CeilToInt(OutputHeight / 8f), 1);
        if (PublishOutputToUI && OutputImage != null)
        {
            EnsureVisualizationResources();
            var previous = RenderTexture.active;
            RenderTexture.active = visualizationTexture;
            GL.Clear(false, true, Color.clear);
            RenderTexture.active = previous;
            OutputImage.texture = visualizationTexture;
        }
    }

#endregion
    void OnDestroy()
    {
        // Complete our outstanding request before its buffer is released with the worker.
        if (candidatesPending) candidatesReadback.WaitForCompletion();
        worker?.Dispose();
        maskWorker?.Dispose();
        inputTensor?.Dispose();
        indicesTensor?.Dispose();
        bboxTensor?.Dispose();
        OutputBuffer?.Dispose();
        if (visualizationTexture != null)
        {
            visualizationTexture.Release();
            Destroy(visualizationTexture);
        }
        labelIDsOutputBuffer?.Dispose();
        scoresOutputBuffer?.Dispose();
        bboxOutputBuffer?.Dispose();
        rawBoxBuffer?.Dispose();
        if (instanceSegmentationShader != null) Destroy(instanceSegmentationShader);
        if (visualizationShader != null) Destroy(visualizationShader);
    }

    public override void DisposeOutput()
    {
        // PeekOutput tensors belong to the workers and remain valid until their next run.
    }

    private void OnValidate()
    {
        // Calculate aspect ratios
        float inputAspect = (float)InputWidth / InputHeight;
        float outputAspect = (float)OutputWidth / OutputHeight;

        // If aspect ratios don't match (with small float comparison tolerance)
        ClipPadding = !Mathf.Approximately(inputAspect, outputAspect);
    
        float imageAspect = (float) ImageWidth / ImageHeight;
        bool aspectMatch = Mathf.Approximately(imageAspect, outputAspect);
        if(ClipPadding && !aspectMatch) {
            Debug.LogWarning("YOLO: Output Aspect Ratio does not match the Image Aspect Ratio but will be clipped. This will result in a distorted output image" );
        } else if(aspectMatch) {
            Debug.LogWarning("YOLO: Output Aspect Ratio matches the Image Aspect Ratio! Image will be clipped correctly" );
        }
    }

}
