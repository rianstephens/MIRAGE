using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// Shared class/depth selection and mask preparation for inpainting backends.
/// Nothing is read back: <see cref="PixelBounds"/> come from the segmentation boxes on the CPU; segmentation pixels stay on GPU.
/// The textures and PixelBounds use bottom-left coordinates.
///
/// <see cref="HoleMask"/> is what the model fills, <see cref="AlphaMask"/> where the fill is shown (CreateMask.compute). They differ for
/// body parts (the whole person is filled from the background around it, only the selected part is shown) and for persons selected only
/// by bone/face-gradient opacity (shown where the field changes them). <see cref="PixelBounds"/> enclose the hole.
/// </summary>
public sealed class InpaintingMaskBuilder : IDisposable
{
    public RenderTexture RawMask { get; private set; }
    public RenderTexture AlphaMask { get; private set; }
    /// <summary>Unfeathered hole (1 = fill), a superset of <see cref="RawMask"/></summary>
    public RenderTexture RawHole { get; private set; }
    /// <summary>Hole after the same dilation and feathering as <see cref="AlphaMask"/>; covers every pixel where AlphaMask is above 0</summary>
    public RenderTexture HoleMask { get; private set; }
    /// <summary>Opacity DR above which a person selected only by bone/face-gradient opacity shows the fill (below 1/255 nothing visible changes)</summary>
    public const float DisplayFieldThreshold = 1f / 255f;
    public int MaskWidth { get; private set; }
    public int MaskHeight { get; private set; }
    public bool HasTargets => PixelBounds.Count != 0;
    public List<Rect> PixelBounds { get; } = new List<Rect>();

    private int capacity;
    private readonly ComputeShader validator;
    private readonly ComputeShader maskShader;
    private readonly ComputeShader processing;
    private ComputeBuffer validObjects;
    private ComputeBuffer boundsBuffer;
    private ComputeBuffer dummyDepth;
    private ComputeBuffer settingsBuffer;
    private ComputeBuffer holeObjects;
    private ComputeBuffer dummyField;
    private InpaintingSettingStruct[] settingsData;
    private RenderTexture scratch;
    private RenderTexture dilated;
    private readonly int validateKernel;
    private readonly int initBoundsKernel;
    private readonly int markHolesKernel;
    private readonly int maskKernel;
    private bool disposed;

    public InpaintingMaskBuilder(int maxObjects)
    {
        capacity = Mathf.Clamp(maxObjects, 1, 4096);
        validator = LoadShader("Models/MI-GAN/ObjectValidator");
        maskShader = LoadShader("Models/MI-GAN/CreateMask");
        processing = LoadShader("Models/MI-GAN/InpaintingProcessing");
        validateKernel = validator.FindKernel("ValidateObjects");
        initBoundsKernel = maskShader.FindKernel("InitBounds");
        markHolesKernel = maskShader.FindKernel("MarkHoleObjects");
        maskKernel = maskShader.FindKernel("CreateMask");
        AllocateBuffers(capacity);
    }

    /// <param name="displayField">
    /// Bone/face-gradient DR field of this frame (PoseRunner.FieldBuffer), or null. When set, persons selected only by that field's
    /// opacity show the fill only where the field changes them; pass null when the person class itself is selected for inpainting.
    /// </param>
    public IEnumerator Build(YOLOSegmentationRunner yolo, ComputeBuffer depth,
        InpaintingSetting[] settings, bool useDepthFilter, int dilationPixels, int featherPixels, ComputeBuffer displayField = null)
    {
        if (disposed) throw new ObjectDisposedException(nameof(InpaintingMaskBuilder));
        if (yolo == null || yolo.OutputWidth <= 0 || yolo.OutputHeight <= 0)
            throw new ArgumentException("A prepared segmentation runner is required.", nameof(yolo));
        EnsureTextures(yolo.OutputWidth, yolo.OutputHeight);
        PixelBounds.Clear();
        int count = Mathf.Max(0, yolo.NumObjDetected);
        if (count > 4096) throw new InvalidOperationException("Inpainting supports at most 4096 detected objects per frame.");
        // Other runners can use a larger detection capacity. Grow compact
        // metadata buffers instead of silently omitting their selected objects.
        if (count > capacity) AllocateBuffers(Mathf.Min(4096, Mathf.Max(count, capacity * 2)));
        if (count == 0 || settings == null || settings.Length == 0 || yolo.OutputBuffer == null ||
            yolo.ClassIdsBuffer == null || (useDepthFilter && (depth == null || depth.count < count)))
        {
            ClearTexture(RawMask);
            ClearTexture(AlphaMask);
            ClearTexture(RawHole);
            ClearTexture(HoleMask);
            yield break;
        }

        UpdateSettings(settings);
        validator.SetInt("NumObjects", count);
        validator.SetInt("MaxObjects", capacity);
        validator.SetInt("UseDepthFilter", useDepthFilter ? 1 : 0);
        validator.SetBuffer(validateKernel, "ClassIds", yolo.ClassIdsBuffer);
        validator.SetBuffer(validateKernel, "DepthBuffer", useDepthFilter ? depth : dummyDepth);
        validator.SetBuffer(validateKernel, "ValidObjects", validObjects);
        validator.Dispatch(validateKernel, Mathf.CeilToInt(capacity / 64f), 1, 1);

        maskShader.SetInt("MaskWidth", MaskWidth);
        maskShader.SetInt("MaskHeight", MaskHeight);
        maskShader.SetInt("NumObjects", count);
        maskShader.SetInt("MaxObjects", capacity);
        maskShader.SetBuffer(initBoundsKernel, "ObjectBounds", boundsBuffer);
        maskShader.SetBuffer(initBoundsKernel, "HoleObjects", holeObjects);
        maskShader.Dispatch(initBoundsKernel, Mathf.CeilToInt(capacity / 64f), 1, 1);
        maskShader.SetInt("NumSelectedClasses", settings.Length);
        maskShader.SetInt("UseDepthFilter", useDepthFilter ? 1 : 0);
        bool useField = displayField != null && displayField.count >= MaskWidth * MaskHeight;
        maskShader.SetInt("UseDisplayField", useField ? 1 : 0);
        maskShader.SetInt("PersonClass", BodyParts.PersonClassId);
        maskShader.SetFloat("DisplayFieldThreshold", DisplayFieldThreshold);
        // Includes body parts when the part parsing stage produced a result for this frame
        foreach (int kernel in new[] { markHolesKernel, maskKernel })
        {
            maskShader.SetBuffer(kernel, "YOLOMaskBuffer", yolo.ActiveOutputBuffer);
            maskShader.SetBuffer(kernel, "SelectedClasses", settingsBuffer);
            maskShader.SetBuffer(kernel, "DepthBuffer", useDepthFilter ? depth : dummyDepth);
            maskShader.SetBuffer(kernel, "HoleObjects", holeObjects);
        }
        maskShader.Dispatch(markHolesKernel, Mathf.CeilToInt(MaskWidth / 8f), Mathf.CeilToInt(MaskHeight / 8f), 1);
        maskShader.SetBuffer(maskKernel, "ValidObjects", validObjects);
        maskShader.SetBuffer(maskKernel, "ObjectBounds", boundsBuffer);
        maskShader.SetBuffer(maskKernel, "DisplayField", useField ? displayField : dummyField);
        maskShader.SetTexture(maskKernel, "RawMask", RawMask);
        maskShader.SetTexture(maskKernel, "RawHole", RawHole);
        maskShader.Dispatch(maskKernel, Mathf.CeilToInt(MaskWidth / 8f), Mathf.CeilToInt(MaskHeight / 8f), 1);

        // Snapshot the selected masks before yielding. Subsequent model updates
        // cannot change this run's mask or object bounds.
        int clampedDilation = Mathf.Clamp(dilationPixels, 0, 16);
        int clampedFeather = Mathf.Clamp(featherPixels, 0, 16);
        // Dilation and feathering only grow a mask, and the hole contains the shown mask, so HoleMask >= AlphaMask everywhere
        DilateAndFeather(RawMask, AlphaMask, clampedDilation, clampedFeather);
        DilateAndFeather(RawHole, HoleMask, clampedDilation, clampedFeather);

        // The hole of an object lies inside its segmentation box (the instance buffer only labels pixels in the box), so the boxes of
        // the selected classes, which the CPU already has, enclose the hole. Objects removed by the depth filter only widen the crop.
        // Reading the hole bounds back from the GPU would hold inpainting for at least one rendered frame.
        AddBoxBounds(yolo, settings, count);
        yield break;
    }

    /// <summary>
    /// <see cref="PixelBounds"/> from the segmentation boxes (<see cref="YOLOSegmentationRunner.BBoxes"/>, output pixels, top-left origin)
    /// of the objects whose class is selected, or that are persons when a body part is selected: the pixels the hole kernel can mark
    /// (InstanceSegmentationShader: floor/ceil of the box), in bottom-left coordinates.
    /// </summary>
    internal void AddBoxBounds(YOLOSegmentationRunner yolo, InpaintingSetting[] settings, int count)
    {
        var boxes = yolo.BBoxes;
        var labels = yolo.LabelIDs;
        for (int i = 0; i < count; i++)
        {
            if (!Selected(labels[i], settings)) continue;
            float cx = boxes[i * 4], cy = boxes[i * 4 + 1], halfW = 0.5f * boxes[i * 4 + 2], halfH = 0.5f * boxes[i * 4 + 3];
            int xMin = Mathf.Max(0, Mathf.FloorToInt(cx - halfW)), xMax = Mathf.Min(MaskWidth - 1, Mathf.CeilToInt(cx + halfW) - 1);
            int rowMin = Mathf.Max(0, Mathf.FloorToInt(cy - halfH)), rowMax = Mathf.Min(MaskHeight - 1, Mathf.CeilToInt(cy + halfH) - 1);
            if (xMax < xMin || rowMax < rowMin) continue;
            PixelBounds.Add(Rect.MinMaxRect(xMin, MaskHeight - 1 - rowMax, xMax + 1, MaskHeight - rowMin));
        }
    }

    private static bool Selected(int label, InpaintingSetting[] settings)
    {
        foreach (var setting in settings)
        {
            if (setting == null) continue;
            if (setting.ClassID == label || (label == BodyParts.PersonClassId && BodyParts.IsPartId(setting.ClassID))) return true;
        }
        return false;
    }

    private void DilateAndFeather(RenderTexture source, RenderTexture destination, int dilation, int feather)
    {
        RenderTexture afterDilation = source;
        if (dilation > 0)
        {
            ProcessMask("DilateHorizontal", source, scratch, dilation, source);
            ProcessMask("DilateVertical", scratch, dilated, dilation, source);
            afterDilation = dilated;
        }
        if (feather > 0)
        {
            ProcessMask("FeatherHorizontal", afterDilation, scratch, feather, source);
            ProcessMask("FeatherVertical", scratch, destination, feather, source);
        }
        else
        {
            Graphics.Blit(afterDilation, destination);
        }
    }

    private void UpdateSettings(InpaintingSetting[] settings)
    {
        bool changed = settingsData == null || settingsData.Length != settings.Length;
        if (changed)
        {
            settingsData = new InpaintingSettingStruct[settings.Length];
            settingsBuffer?.Release();
            settingsBuffer = new ComputeBuffer(settings.Length, sizeof(int) + sizeof(float) * 2);
        }
        for (int i = 0; i < settings.Length; i++)
        {
            var setting = settings[i] == null ? new InpaintingSettingStruct(-1, 0, 0) : settings[i].ToStruct();
            if (settingsData[i].ClassID != setting.ClassID ||
                !settingsData[i].MinRange.Equals(setting.MinRange) || !settingsData[i].MaxRange.Equals(setting.MaxRange))
                changed = true;
            settingsData[i] = setting;
        }
        if (changed) settingsBuffer.SetData(settingsData);
        validator.SetBuffer(validateKernel, "SelectedClasses", settingsBuffer);
        validator.SetInt("NumSelectedClasses", settings.Length);
    }

    private void AllocateBuffers(int count)
    {
        validObjects?.Release();
        boundsBuffer?.Release();
        dummyDepth?.Release();
        holeObjects?.Release();
        if (dummyField == null) dummyField = new ComputeBuffer(1, sizeof(float) * 4);
        capacity = count;
        validObjects = new ComputeBuffer(capacity, sizeof(uint));
        holeObjects = new ComputeBuffer(capacity, sizeof(uint));
        boundsBuffer = new ComputeBuffer(capacity * 5, sizeof(uint));
        dummyDepth = new ComputeBuffer(capacity, sizeof(float));
        dummyDepth.SetData(new float[capacity]);
    }

    private void EnsureTextures(int width, int height)
    {
        if (RawMask != null && width == MaskWidth && height == MaskHeight) return;
        ReleaseTextures();
        MaskWidth = width;
        MaskHeight = height;
        RawMask = CreateTexture(width, height, RenderTextureFormat.RFloat, "Inpainting selected mask");
        AlphaMask = CreateTexture(width, height, RenderTextureFormat.RFloat, "Inpainting feathered alpha");
        RawHole = CreateTexture(width, height, RenderTextureFormat.RFloat, "Inpainting hole");
        HoleMask = CreateTexture(width, height, RenderTextureFormat.RFloat, "Inpainting feathered hole");
        scratch = CreateTexture(width, height, RenderTextureFormat.RFloat, "Inpainting mask scratch");
        dilated = CreateTexture(width, height, RenderTextureFormat.RFloat, "Inpainting dilated mask");
    }

    private void ProcessMask(string name, RenderTexture source, RenderTexture destination, int radius, RenderTexture original)
    {
        int kernel = processing.FindKernel(name);
        processing.SetInt("Width", MaskWidth);
        processing.SetInt("Height", MaskHeight);
        processing.SetInt("Radius", radius);
        processing.SetTexture(kernel, "MaskSource", source);
        processing.SetTexture(kernel, "MaskResult", destination);
        if (name == "FeatherVertical") processing.SetTexture(kernel, "OriginalMask", original);
        processing.Dispatch(kernel, Mathf.CeilToInt(MaskWidth / 8f), Mathf.CeilToInt(MaskHeight / 8f), 1);
    }

    public static ComputeShader LoadShader(string path)
    {
        var asset = Resources.Load<ComputeShader>(path);
        if (asset == null) throw new InvalidOperationException("Missing inpainting compute shader: " + path);
        // Resources.Load returns a shared asset. Each runner needs private bindings.
        return UnityEngine.Object.Instantiate(asset);
    }

    public static RenderTexture CreateTexture(int width, int height, RenderTextureFormat format, string name)
    {
        var texture = new RenderTexture(width, height, 0, format, RenderTextureReadWrite.Linear)
        {
            name = name,
            enableRandomWrite = true,
            filterMode = FilterMode.Bilinear,
            wrapMode = TextureWrapMode.Clamp
        };
        texture.Create();
        ClearTexture(texture);
        return texture;
    }

    public static void ClearTexture(RenderTexture texture)
    {
        if (texture == null) return;
        var previous = RenderTexture.active;
        RenderTexture.active = texture;
        GL.Clear(false, true, Color.clear);
        RenderTexture.active = previous;
    }

    public static void ReleaseTexture(RenderTexture texture)
    {
        if (texture == null) return;
        texture.Release();
        DestroyObject(texture);
    }

    private static void DestroyObject(UnityEngine.Object value)
    {
        if (value == null) return;
        if (Application.isPlaying) UnityEngine.Object.Destroy(value);
        else UnityEngine.Object.DestroyImmediate(value);
    }

    private void ReleaseTextures()
    {
        ReleaseTexture(RawMask);
        ReleaseTexture(AlphaMask);
        ReleaseTexture(RawHole);
        ReleaseTexture(HoleMask);
        ReleaseTexture(scratch);
        ReleaseTexture(dilated);
        RawMask = AlphaMask = RawHole = HoleMask = scratch = dilated = null;
    }

    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        validObjects.Release();
        boundsBuffer.Release();
        dummyDepth.Release();
        holeObjects.Release();
        dummyField.Release();
        settingsBuffer?.Release();
        ReleaseTextures();
        DestroyObject(validator);
        DestroyObject(maskShader);
        DestroyObject(processing);
    }
}
