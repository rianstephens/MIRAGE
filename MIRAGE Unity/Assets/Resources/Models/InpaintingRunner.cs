using System.Collections;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Abstract class for Inpainting Models
/// 
/// Author: J-Britten
/// </summary>
public abstract class InpaintingRunner : ModelRunner
{
    // Disabled depth estimation means class-only effect selection.
    public bool UseDepthFilter { get; set; } = true;

    /// <summary>False when no classes are currently selected for inpainting, allowing Pipeline to skip per-frame setup/clears.</summary>
    public virtual bool HasActiveSelection => true;

    /// <summary>Discard cached fills when switching input, seeking, or changing models.</summary>
    public virtual void ResetHistory() { }

    /// <summary>
    /// True when the person class is inpainted only for bone/face-gradient opacity (PipelineUIHandler). The fill is then shown only where
    /// <see cref="FieldBuffer"/> changes a person, so unchanged parts of the person keep the camera image and stay out of DR patches.
    /// </summary>
    public bool PersonOnlyForFieldOpacity { get; set; }

    /// <summary>Bone/face DR field of the frame being inpainted (PoseRunner.FieldBuffer, set by Pipeline), or null</summary>
    public ComputeBuffer FieldBuffer { get; set; }

    /// <summary>
    /// Run the model with the given input and mask as a buffer
    /// </summary>
    /// <param name="input"></param>
    /// <param name="mask"></param>
    /// <param name="depthBuffer"></param>
    /// <returns></returns>
    public abstract IEnumerator RunModel(Texture input, ComputeBuffer mask, ComputeBuffer depthBuffer);

    public abstract IEnumerator RunModel(Texture input, YOLOSegmentationRunner yolo, ComputeBuffer depthBuffer);
}
