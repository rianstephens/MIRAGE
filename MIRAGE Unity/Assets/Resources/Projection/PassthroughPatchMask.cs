using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Shows only the parts of the DR video that the DR changed (patches), so the headset's own passthrough stays visible everywhere
/// else (<see cref="HeadsetView"/>, mode <see cref="HeadsetViewMode.Patches"/>). Sits on the <see cref="VideoProjectionSurface"/>
/// and passes a mask to its material (MIRAGE/FeatheredProjection: _MaskTex, _UseMask, _MaskScale) with a property block.
/// After each published frame the mask is rebuilt (<see cref="PatchMaskBuilder"/>) from the pipeline's output canvas: the camera
/// frame (<see cref="Pipeline.OutputImage"/>) and the RawImages drawn over it that cover the same rectangle (inpainting and effect
/// overlays). Margin and feather are given in degrees of the camera's horizontal field of view and measured as round distances
/// from the changed pixels, so a patch follows the outline of what the DR changed. With margin 0 and feather 0 a patch covers
/// exactly the changed pixels (at <see cref="BlockPixels"/> 1). Surfaces of the same pipeline (both eyes in stereo) share one
/// mask, built once per published frame. In a stereo frame (<see cref="StereoLayout"/>) the margin stays within each eye's image.
/// </summary>
[DisallowMultipleComponent]
[RequireComponent(typeof(VideoProjectionSurface))]
public class PassthroughPatchMask : MonoBehaviour
{
    [Tooltip("Pipeline whose output this surface shows; the scene's pipeline when empty")]
    public Pipeline Pipeline;

    [Tooltip("Fully covered distance around changed pixels, in degrees. 0 = only the changed pixels. A larger margin covers the " +
             "movement of people between capture and display (angular speed x pipeline latency).")]
    [Range(0f, 20f)] public float MarginDegrees = 0.5f;

    [Tooltip("Width of the fade from the patch to the passthrough beyond the margin, in degrees. 0 = hard edge.")]
    [Range(0f, 10f)] public float FeatherDegrees = 0.5f;

    [Tooltip("Largest colour difference (0..1 per channel) between DR output and camera frame that counts as unchanged")]
    [Range(0.001f, 0.25f)] public float Threshold = 0.01f;

    [Tooltip("Smallest number of frame pixels per mask texel along each axis (1 = the mask follows single pixels). Larger margins " +
             "use larger blocks so that the mask passes search at most PatchMaskGeometry.MaxRadiusTexels texels.")]
    [Range(1, PatchMaskGeometry.MaxBlockPixels)] public int BlockPixels = 1;

    private static readonly int MaskId = Shader.PropertyToID("_MaskTex");
    private static readonly int UseMaskId = Shader.PropertyToID("_UseMask");
    private static readonly int MaskScaleId = Shader.PropertyToID("_MaskScale");
    private static readonly Rect FullUv = new Rect(0f, 0f, 1f, 1f);

    /// <summary>One mask per pipeline, built once per published frame by its owner and shown by every surface of that pipeline</summary>
    private sealed class SharedMask
    {
        public PatchMaskBuilder Builder;
        public PassthroughPatchMask Owner;
        public long Frame = -1;
        public int Settings;
        public int Users;
    }

    private static readonly Dictionary<Pipeline, SharedMask> shared = new Dictionary<Pipeline, SharedMask>();
    private static readonly List<PassthroughPatchMask> all = new List<PassthroughPatchMask>();

    /// <summary>Every mask component in the loaded scenes, enabled or not (<see cref="HeadsetView"/> configures them)</summary>
    public static IReadOnlyList<PassthroughPatchMask> All => all;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStaticState()
    {
        all.Clear();
        shared.Clear();
    }

    private VideoProjectionSurface surface;
    private MeshRenderer meshRenderer;
    private MaterialPropertyBlock block;
    private SharedMask mask;
    private Pipeline maskPipeline;
    private bool warned;
    private readonly List<RawImage> layers = new List<RawImage>();
    private readonly List<Texture> layerTextures = new List<Texture>();
    private readonly List<Color> layerTints = new List<Color>();

    /// <summary>The current mask (null before the first build)</summary>
    public RenderTexture Mask => mask?.Builder?.Mask;
    /// <summary>Number of canvas layers compared with the camera frame in the last build</summary>
    public int LayerCount { get; private set; }

    private void Awake()
    {
        surface = GetComponent<VideoProjectionSurface>();
        meshRenderer = GetComponent<MeshRenderer>();
        all.Add(this);
    }

    // Masks created after HeadsetView started (the right eye's surface in stereo) get its current settings
    private void Start()
    {
        if (HeadsetView.Active != null) HeadsetView.Active.ConfigureMask(this);
    }

    private void OnEnable()
    {
        if (mask != null) mask.Frame = -1;
    }

    private void OnDisable() => SetUseMask(false);

    private void OnDestroy()
    {
        all.Remove(this);
        Release();
    }

    private void Acquire(Pipeline pipeline)
    {
        if (!shared.TryGetValue(pipeline, out mask))
        {
            mask = new SharedMask();
            shared[pipeline] = mask;
        }
        mask.Users++;
        maskPipeline = pipeline;
    }

    private void Release()
    {
        if (mask == null) return;
        if (mask.Owner == this) mask.Owner = null;
        if (--mask.Users <= 0)
        {
            mask.Builder?.Dispose();
            // ReferenceEquals: a destroyed pipeline compares equal to null but is still the key
            if (!ReferenceEquals(maskPipeline, null) && shared.TryGetValue(maskPipeline, out var entry) && entry == mask)
                shared.Remove(maskPipeline);
        }
        mask = null;
        maskPipeline = null;
    }

    private void LateUpdate()
    {
        if (Pipeline == null) Pipeline = FindAnyObjectByType<Pipeline>();
        var frameImage = Pipeline != null ? Pipeline.OutputImage : null;
        var frame = frameImage != null ? frameImage.texture : null;
        if (frame == null)
        {
            SetUseMask(false); // nothing to compare with: the whole video is shown
            return;
        }
        if (mask == null || !ReferenceEquals(maskPipeline, Pipeline))
        {
            Release();
            Acquire(Pipeline);
        }
        // The owner builds; the other surfaces of the pipeline (the other eye) show the same mask texture
        if (mask.Owner == null || !mask.Owner.isActiveAndEnabled) mask.Owner = this;
        if (mask.Owner != this)
        {
            SetUseMask(true);
            return;
        }

        // A stereo frame holds one image per eye (StereoLayout); patches stay within their eye's image
        int bands = StereoLayout.Bands(surface.UvRect.w);
        float pixelsPerDegree = frame.width / Mathf.Max(1f, surface.FieldOfViewDegrees);
        int blockPixels = PatchMaskGeometry.BlockPixels(BlockPixels, (MarginDegrees + FeatherDegrees) * pixelsPerDegree);
        int settings = Settings(blockPixels, bands, pixelsPerDegree);
        if (Pipeline.PublishedFrameCount == mask.Frame && settings == mask.Settings && Mask != null)
        {
            SetUseMask(true);
            return;
        }

        if (mask.Builder != null && mask.Builder.BlockPixels != blockPixels) { mask.Builder.Dispose(); mask.Builder = null; }
        if (mask.Builder == null) mask.Builder = PatchMaskBuilder.Create(blockPixels);
        if (mask.Builder == null)
        {
            Warn("Shader Resources/" + PatchMaskBuilder.ShaderPath + " is missing; the whole DR video is shown.");
            SetUseMask(false);
            return;
        }

        CollectLayers(frameImage, layers);
        layerTextures.Clear();
        layerTints.Clear();
        foreach (var layer in layers)
        {
            layerTextures.Add(layer.texture);
            layerTints.Add(layer.color);
        }
        LayerCount = layers.Count;
        float texelsPerDegree = pixelsPerDegree / blockPixels;
        // The splat person is part of the camera frame but not of the headset's passthrough: its pixels belong to the patches
        var splatCoverage = SplatPerson.Active != null ? SplatPerson.Active.CoverageFor(Pipeline.PublishedFrameId) : null;
        mask.Builder.Build(frame, layerTextures, layerTints, Threshold, MarginDegrees * texelsPerDegree, FeatherDegrees * texelsPerDegree, bands,
                           splatCoverage);
        mask.Frame = Pipeline.PublishedFrameCount;
        mask.Settings = settings;
        SetUseMask(true);
    }

    private int Settings(int blockPixels, int bands, float pixelsPerDegree)
    {
        unchecked
        {
            int hash = MarginDegrees.GetHashCode();
            hash = hash * 31 + FeatherDegrees.GetHashCode();
            hash = hash * 31 + Threshold.GetHashCode();
            hash = hash * 31 + blockPixels;
            hash = hash * 31 + bands;
            return hash * 31 + pixelsPerDegree.GetHashCode();
        }
    }

    /// <summary>
    /// The RawImages drawn over <paramref name="frameImage"/> in its canvas, bottom to top (hierarchy order is the UI draw order):
    /// active, with a texture, visible, the full UV rectangle and the same rectangle as the frame. Other images (e.g. labels of
    /// CPU effects) are not part of the mask. At most <see cref="PatchMaskBuilder.MaxLayers"/>; the topmost are dropped.
    /// </summary>
    public static void CollectLayers(RawImage frameImage, List<RawImage> result)
    {
        result.Clear();
        if (frameImage == null) return;
        var root = frameImage.canvas != null ? frameImage.canvas.rootCanvas.transform : frameImage.transform.root;
        var frameCorners = new Vector3[4];
        var corners = new Vector3[4];
        frameImage.rectTransform.GetWorldCorners(frameCorners);
        float tolerance = 1e-3f * Mathf.Max(Vector3.Distance(frameCorners[0], frameCorners[2]), 1e-6f);
        bool above = false;
        foreach (var image in root.GetComponentsInChildren<RawImage>(false))
        {
            if (image == frameImage) { above = true; continue; }
            if (!above || !image.enabled || image.texture == null || image.color.a <= 0f || image.uvRect != FullUv) continue;
            image.rectTransform.GetWorldCorners(corners);
            bool same = true;
            for (int i = 0; i < 4 && same; i++) same = Vector3.Distance(corners[i], frameCorners[i]) <= tolerance;
            if (!same) continue;
            if (result.Count == PatchMaskBuilder.MaxLayers) break;
            result.Add(image);
        }
    }

    private void SetUseMask(bool on)
    {
        if (meshRenderer == null) return;
        var builder = mask?.Builder;
        if (builder == null || builder.Mask == null) on = false;
        if (on && meshRenderer.sharedMaterial != null && !meshRenderer.sharedMaterial.HasProperty(UseMaskId))
        {
            Warn("Material '" + meshRenderer.sharedMaterial.name + "' has no _UseMask (needs MIRAGE/FeatheredProjection); " +
                 "the whole DR video is shown.");
            on = false;
        }
        if (block == null) block = new MaterialPropertyBlock();
        meshRenderer.GetPropertyBlock(block);
        block.SetFloat(UseMaskId, on ? 1f : 0f);
        if (on)
        {
            block.SetTexture(MaskId, builder.Mask);
            block.SetVector(MaskScaleId, builder.UvScale);
        }
        meshRenderer.SetPropertyBlock(block);
    }

    private void Warn(string message)
    {
        if (warned) return;
        warned = true;
        Debug.LogWarning("[MIRAGE VIEW] DR patches: " + message, this);
    }
}
