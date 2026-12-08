using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Builds the mask of <see cref="PassthroughPatchMask"/> on the GPU (PassthroughPatchMask.compute):
///  1. Changed: the layers of the output canvas are composited over the camera frame (straight alpha, canvas order). A mask texel
///     (a block of <see cref="BlockPixels"/> x <see cref="BlockPixels"/> frame pixels) is 1 where the composite differs from the
///     frame by more than the threshold in any channel, else 0.
///  2. Distance: per column, the distance to the nearest changed texel within margin + feather.
///  3. Coverage: per row, the Euclidean distance to the nearest changed texel; the mask is 1 up to the margin and falls linearly
///     to 0 over the feather width (<see cref="PatchMaskGeometry"/>, its CPU reference). The patch follows the outline of the
///     changed pixels at a constant distance; margin 0 and feather 0 cover exactly the changed texels.
/// The mask is in the UV space of the frame; <see cref="UvScale"/> maps frame UV to mask UV.
/// </summary>
public sealed class PatchMaskBuilder : IDisposable
{
    public const string ShaderPath = "Projection/PassthroughPatchMask";
    public const int MaxLayers = 4;

    private static readonly int BaseId = Shader.PropertyToID("_Base");
    private static readonly int[] LayerIds =
    {
        Shader.PropertyToID("_Layer0"), Shader.PropertyToID("_Layer1"), Shader.PropertyToID("_Layer2"), Shader.PropertyToID("_Layer3")
    };
    private static readonly int TintId = Shader.PropertyToID("_Tint");
    private static readonly int LayerCountId = Shader.PropertyToID("_LayerCount");
    private static readonly int ImageSizeId = Shader.PropertyToID("_ImageSize");
    private static readonly int MaskSizeId = Shader.PropertyToID("_MaskSize");
    private static readonly int BlockId = Shader.PropertyToID("_Block");
    private static readonly int ThresholdId = Shader.PropertyToID("_Threshold");
    private static readonly int InputId = Shader.PropertyToID("_Input");
    private static readonly int OutputId = Shader.PropertyToID("_Output");
    private static readonly int StepId = Shader.PropertyToID("_Step");
    private static readonly int RadiusId = Shader.PropertyToID("_Radius");
    private static readonly int MarginId = Shader.PropertyToID("_Margin");
    private static readonly int FeatherId = Shader.PropertyToID("_Feather");
    private static readonly int BandsId = Shader.PropertyToID("_Bands");
    private static readonly int CoverageId = Shader.PropertyToID("_Coverage");
    private static readonly int HasCoverageId = Shader.PropertyToID("_HasCoverage");

    private readonly ComputeShader shader;
    private readonly int changedKernel, distanceKernel, coverageKernel;
    private readonly Vector4[] tints = new Vector4[MaxLayers];
    private RenderTexture front, back;

    public int BlockPixels { get; }
    /// <summary>The last mask built (null before the first build)</summary>
    public RenderTexture Mask => front;
    /// <summary>Frame UV x this = mask UV (the last mask block can be cut off at the frame border)</summary>
    public Vector2 UvScale { get; private set; } = Vector2.one;

    public PatchMaskBuilder(ComputeShader shader, int blockPixels)
    {
        this.shader = shader != null ? shader : throw new ArgumentNullException(nameof(shader));
        BlockPixels = Mathf.Clamp(blockPixels, 1, PatchMaskGeometry.MaxBlockPixels);
        changedKernel = shader.FindKernel("Changed");
        distanceKernel = shader.FindKernel("Distance");
        coverageKernel = shader.FindKernel("Coverage");
    }

    /// <summary>Builder with the shader from Resources, or null if the shader is missing</summary>
    public static PatchMaskBuilder Create(int blockPixels)
    {
        var compute = Resources.Load<ComputeShader>(ShaderPath);
        return compute != null ? new PatchMaskBuilder(compute, blockPixels) : null;
    }

    /// <summary>Mask size for a frame size (one texel per block, rounded up)</summary>
    public static Vector2Int MaskSize(int frameWidth, int frameHeight, int blockPixels) =>
        new Vector2Int((frameWidth + blockPixels - 1) / blockPixels, (frameHeight + blockPixels - 1) / blockPixels);

    /// <param name="frame">The camera frame (bottom of the output canvas)</param>
    /// <param name="layers">Textures drawn over the frame, bottom to top; layers beyond <see cref="MaxLayers"/> are ignored</param>
    /// <param name="layerTints">Colour of each layer's RawImage (multiplies the texture, as the UI shader does)</param>
    /// <param name="threshold">Largest channel difference that counts as unchanged</param>
    /// <param name="marginTexels">Distance (mask texels) around changed texels that is fully covered</param>
    /// <param name="featherTexels">Width (mask texels) of the fade from 1 to 0 beyond the margin</param>
    /// <param name="bands">Eye images stacked in the frame (1 mono, 2 stereo); a patch does not spread into another band</param>
    /// <param name="coverage">Optional coverage (0..1, frame UVs) of content added to the frame before the pipeline (<see cref="SplatPerson"/>);
    /// pixels above 0.5 count as changed, because the headset's passthrough does not show that content</param>
    public RenderTexture Build(Texture frame, IReadOnlyList<Texture> layers, IReadOnlyList<Color> layerTints, float threshold,
        float marginTexels, float featherTexels, int bands = 1, Texture coverage = null)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        var size = MaskSize(frame.width, frame.height, BlockPixels);
        EnsureTextures(size);
        UvScale = new Vector2(frame.width / (float)(size.x * BlockPixels), frame.height / (float)(size.y * BlockPixels));

        int count = layers == null ? 0 : Mathf.Min(layers.Count, MaxLayers);
        for (int i = 0; i < MaxLayers; i++)
        {
            bool used = i < count && layers[i] != null;
            shader.SetTexture(changedKernel, LayerIds[i], used ? layers[i] : Texture2D.blackTexture);
            var tint = used && layerTints != null && i < layerTints.Count ? layerTints[i] : Color.white;
            tints[i] = used ? (Vector4)tint : Vector4.zero;
        }
        shader.SetTexture(changedKernel, BaseId, frame);
        shader.SetTexture(changedKernel, CoverageId, coverage != null ? coverage : Texture2D.blackTexture);
        shader.SetInt(HasCoverageId, coverage != null ? 1 : 0);
        shader.SetVectorArray(TintId, tints);
        shader.SetInt(LayerCountId, count);
        shader.SetInts(ImageSizeId, frame.width, frame.height);
        shader.SetInts(MaskSizeId, size.x, size.y);
        shader.SetInt(BlockId, BlockPixels);
        shader.SetFloat(ThresholdId, Mathf.Max(0f, threshold));
        shader.SetTexture(changedKernel, OutputId, front);
        Dispatch(changedKernel, size);

        float margin = Mathf.Max(0f, marginTexels), feather = Mathf.Max(0f, featherTexels);
        int radius = PatchMaskGeometry.RadiusTexels(margin, feather);
        if (radius == 0) return front; // margin and feather 0: the changed texels are the mask
        shader.SetInt(RadiusId, radius);
        shader.SetFloat(MarginId, margin);
        shader.SetFloat(FeatherId, feather);
        shader.SetInt(BandsId, Mathf.Max(1, bands));
        Pass(distanceKernel, front, back, 0, 1, size); // columns
        Pass(coverageKernel, back, front, 1, 0, size); // rows; the result ends in front
        return front;
    }

    private void Pass(int kernel, RenderTexture input, RenderTexture output, int stepX, int stepY, Vector2Int size)
    {
        shader.SetInts(StepId, stepX, stepY);
        shader.SetTexture(kernel, InputId, input);
        shader.SetTexture(kernel, OutputId, output);
        Dispatch(kernel, size);
    }

    private void Dispatch(int kernel, Vector2Int size) =>
        shader.Dispatch(kernel, (size.x + 7) / 8, (size.y + 7) / 8, 1);

    private void EnsureTextures(Vector2Int size)
    {
        if (front != null && front.width == size.x && front.height == size.y) return;
        Release();
        front = CreateTexture(size, "MIRAGE patch mask");
        back = CreateTexture(size, "MIRAGE patch mask (temp)");
    }

    private static RenderTexture CreateTexture(Vector2Int size, string name)
    {
        var texture = new RenderTexture(size.x, size.y, 0, RenderTextureFormat.RHalf, RenderTextureReadWrite.Linear)
        {
            name = name, enableRandomWrite = true, filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp
        };
        texture.Create();
        return texture;
    }

    private void Release()
    {
        foreach (var texture in new[] { front, back })
        {
            if (texture == null) continue;
            texture.Release();
            if (Application.isPlaying) UnityEngine.Object.Destroy(texture);
            else UnityEngine.Object.DestroyImmediate(texture);
        }
        front = back = null;
    }

    public void Dispose() => Release();
}
