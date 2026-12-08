using System.Collections;
using System.Collections.Generic;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.UI;
using System.Runtime.InteropServices;
using System.Linq;

/// <summary>
/// GPU PostProcessor class that handles the post-processing effects applied to the segmentation output.
/// 
/// This script uses the segmentation mask and depth estimation output.
/// 
/// See the <see cref="ColoredMaskSegmentationShader"/> for a shader code reference.
/// 
/// If the shader is supposed to manipulate the original input image, refer to the <see cref="ImagePostProcessor"/> 
/// 
/// Author: J-Britten
/// </summary>
public class PostProcessor : MonoBehaviour, IEffectHandler
{

#region Variables
    /// <summary>
    /// The post-processing shader
    /// </summary>
    public ComputeShader Shader;
    protected ComputeShader runtimeShader;
    protected ComputeShader ActiveShader => runtimeShader != null ? runtimeShader : Shader;

    /// <summary>
    /// The settings for the post-processing effect.
    /// </summary>
    public PostProcessorSetting[] ClassSettings = new PostProcessorSetting[] {};

    protected PostProcessorSettingStruct[] classSettingsStructs = new PostProcessorSettingStruct[] {};
    /// <summary>
    /// Shader kernel
    /// </summary>
    protected int kernelHandle;

    /// <summary>
    /// The segmentation runner that provides the segmentation output.
    /// </summary>
    protected SegmentationRunner segmentationRunner;

    /// <summary>
    /// The depth estimation runner that provides the depth estimation output.
    /// </summary>

    protected DepthEstimationRunner depthEstimationRunner;

    /// <summary>
    /// The compute buffer that stores the selected classes for the post-processing effect.
    /// </summary>
    protected ComputeBuffer classSettingsBuffer;

    [SerializeField]
    protected EffectType m_EffectType;
    public EffectType EffectType { get => m_EffectType;}

    public bool IsRunning = false;

    /// <summary>
    /// True if the bone-gradient DR (pose model, see <see cref="PoseRunner"/>) uses this effect. The effect then also runs without class
    /// settings, reads the bone DR field and combines it with its class settings (the stronger DR wins). Set by the UI.
    /// </summary>
    public bool BoneDrRequested { get; private set; }
    private float boneOutlinePx;
    private ComputeBuffer emptyBoneField;

#endregion
#region Effect Initialization
    protected void EnsureRuntimeShader() {
        if (runtimeShader != null) {
            Destroy(runtimeShader);
            runtimeShader = null;
        }
        if (Shader != null) {
            runtimeShader = Instantiate(Shader);
        }
    }

    public virtual void Initialize(SegmentationRunner s, DepthEstimationRunner d, RenderTexture Output) {
        segmentationRunner = s;
        depthEstimationRunner = d;

        int outputWidth = segmentationRunner.OutputWidth;
        int outputHeight = segmentationRunner.OutputHeight;

        EnsureRuntimeShader();
        var activeShader = ActiveShader;
        if (activeShader == null) return;

        // Set up the compute shader on an isolated runtime instance so multiple viewpoints do not collide
        kernelHandle = activeShader.FindKernel("CSMain");
        activeShader.SetTexture(kernelHandle, "Result", Output);
        // Frame colours written to an sRGB overlay must be encoded (SegmentationCommon.hlsl, OutputColor)
        activeShader.SetInt("_OutputIsSrgb", Output != null && Output.sRGB ? 1 : 0);
        activeShader.SetInt("width", outputWidth);
        activeShader.SetInt("height", outputHeight);
        InitializeDistancePasses(activeShader, outputWidth, outputHeight);

        UpdateClasses();
    }
    public virtual void UpdateClasses() {
        IsRunning = ClassSettings.Length > 0 || BoneDrRequested;
        if(ClassSettings.Length == 0) //We have this in here to ensure that the buffer is initialized and this doesnt crash
        {              
            classSettingsStructs = new PostProcessorSettingStruct[] {new PostProcessorSetting(-2, Color.black).ToStruct()};
        } else {
            classSettingsStructs = ClassSettings.Select(x => x.ToStruct()).ToArray();
        }
   
        if(classSettingsBuffer != null) {
            classSettingsBuffer.Release();
            classSettingsBuffer = null;
        }

        int stride = sizeof(int) + 2 * sizeof(float) + 4 * sizeof(float) + sizeof(float); // classId, range, color, width
        classSettingsBuffer = new ComputeBuffer(classSettingsStructs.Length, stride);
        classSettingsBuffer.SetData(classSettingsStructs);

        var activeShader = ActiveShader;
        if (activeShader != null) {
            activeShader.SetInt("selectedClassesCount", classSettingsStructs.Length);
            activeShader.SetBuffer(kernelHandle, "selectedClasses", classSettingsBuffer);
        }
    }

    // Optional distance search (used by the Outline shader for outlines wider than the fixed thin edge):
    // shaders that define the kernels WidthMap and Search get two scratch buffers and these run before CSMain.
    private int widthMapKernel = -1, searchKernel = -1;
    private ComputeBuffer widthMapBuffer, rowDistanceBuffer;

    private void InitializeDistancePasses(ComputeShader activeShader, int outputWidth, int outputHeight) {
        ReleaseDistanceBuffers();
        widthMapKernel = searchKernel = -1;
        if (!activeShader.HasKernel("WidthMap") || !activeShader.HasKernel("Search")) return;
        widthMapKernel = activeShader.FindKernel("WidthMap");
        searchKernel = activeShader.FindKernel("Search");
        widthMapBuffer = new ComputeBuffer(outputWidth * outputHeight, sizeof(float));
        rowDistanceBuffer = new ComputeBuffer(outputWidth * outputHeight, sizeof(int));
        foreach (int kernel in new[] { widthMapKernel, searchKernel, kernelHandle }) {
            activeShader.SetBuffer(kernel, "widthMap", widthMapBuffer);
            activeShader.SetBuffer(kernel, "rowDistance", rowDistanceBuffer);
        }
    }

    private void ReleaseDistanceBuffers() {
        widthMapBuffer?.Release();
        rowDistanceBuffer?.Release();
        widthMapBuffer = rowDistanceBuffer = null;
    }

    /// <summary>Largest effect width in pixels over all settings (limits the distance search), 0 if none uses a width</summary>
    private int MaxSettingWidth() {
        float max = 0;
        foreach (var setting in ClassSettings) max = Mathf.Max(max, setting.Width);
        return Mathf.Clamp(Mathf.CeilToInt(max), 0, 100);
    }

    private void RunDistancePasses(ComputeShader activeShader) {
        int radius = widthMapBuffer != null ? MaxSettingWidth() : 0;
        if (widthMapBuffer != null && BoneDrRequested) radius = Mathf.Max(radius, Mathf.Clamp(Mathf.CeilToInt(boneOutlinePx), 0, 100));
        activeShader.SetInt("searchRadius", radius);
        if (radius <= 0) return;
        int groupsX = Mathf.CeilToInt(segmentationRunner.OutputWidth / 8f);
        int groupsY = Mathf.CeilToInt(segmentationRunner.OutputHeight / 8f);
        activeShader.SetBuffer(widthMapKernel, "outputArray", segmentationRunner.ActiveOutputBuffer);
        activeShader.SetBuffer(widthMapKernel, "objectDepths", depthEstimationRunner.ObjectDepthBuffer);
        activeShader.SetBuffer(widthMapKernel, "selectedClasses", classSettingsBuffer);
        BindBoneField(activeShader, widthMapKernel);
        activeShader.Dispatch(widthMapKernel, groupsX, groupsY, 1);
        activeShader.SetBuffer(searchKernel, "outputArray", segmentationRunner.ActiveOutputBuffer);
        activeShader.Dispatch(searchKernel, groupsX, groupsY, 1);
    }

    public void UpdateClasses(List<EffectSetting> classes)
    {
        ClassSettings = classes.Cast<PostProcessorSetting>().ToArray();

        UpdateClasses();
    }

    /// <summary>
    /// Enables or disables the bone-gradient DR for this effect (only Opacity, GaussianBlur and Outline read the bone field).
    /// </summary>
    /// <param name="maxOutlinePx">Largest bone outline width, limits the distance search of the Outline effect</param>
    public void SetBoneDr(bool requested, float maxOutlinePx = 0f) {
        BoneDrRequested = requested && ReadsBoneField(EffectType);
        boneOutlinePx = BoneDrRequested ? Mathf.Max(0f, maxOutlinePx) : 0f;
        IsRunning = ClassSettings.Length > 0 || BoneDrRequested;
    }

    /// <summary>Effects whose shaders read the bone field (_BoneDrField in SegmentationCommon.hlsl)</summary>
    public static bool ReadsBoneField(EffectType type) {
        return type == EffectType.Opacity || type == EffectType.GaussianBlur || type == EffectType.Outline;
    }

    /// <summary>
    /// Binds the bone field to a kernel of a shader that reads it. Kernels of these effects always declare the buffer, so an empty one
    /// is bound while no field exists; _BoneDrActive keeps them from reading it.
    /// </summary>
    protected void BindBoneField(ComputeShader shader, int kernel) {
        if (shader == null || !ReadsBoneField(EffectType)) return;
        ComputeBuffer field = segmentationRunner != null ? segmentationRunner.BoneDrField : null;
        shader.SetInt("_BoneDrActive", BoneDrRequested && field != null ? 1 : 0);
        if (field == null) {
            if (emptyBoneField == null) emptyBoneField = new ComputeBuffer(1, sizeof(float) * 4);
            field = emptyBoneField;
        }
        shader.SetBuffer(kernel, "_BoneDrField", field);
    }

#endregion

#region Shader Execution
    public void ExecuteShader() {
        if(!IsRunning) return;
        if(depthEstimationRunner.ObjectDepthBuffer == null) return;
        var activeShader = ActiveShader;
        if(activeShader == null) return;
        activeShader.SetInt("_UseDepthFilter", depthEstimationRunner.IsDepthFilteringActive ? 1 : 0);
        activeShader.SetInt("_DepthObjectCapacity", depthEstimationRunner.MaxObjects);
        activeShader.SetBuffer(kernelHandle, "outputArray", segmentationRunner.ActiveOutputBuffer);
        activeShader.SetBuffer(kernelHandle, "objectDepths", depthEstimationRunner.ObjectDepthBuffer);
        BindBoneField(activeShader, kernelHandle);
        RunDistancePasses(activeShader);
        activeShader.Dispatch(kernelHandle, Mathf.CeilToInt(segmentationRunner.OutputWidth / 8f), Mathf.CeilToInt(segmentationRunner.OutputHeight / 8f), 1);
    }

#endregion
    protected virtual void OnDestroy() {
        ReleaseDistanceBuffers();
        emptyBoneField?.Release();
        emptyBoneField = null;
        if (classSettingsBuffer != null) {
            classSettingsBuffer.Release();
            classSettingsBuffer = null;
        }
        if (runtimeShader != null) {
            Destroy(runtimeShader);
            runtimeShader = null;
        }
    }

}

