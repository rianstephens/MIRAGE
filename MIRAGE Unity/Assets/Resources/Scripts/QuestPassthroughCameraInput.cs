using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using Mirage.Diagnostics;
using UnityEngine;
using UnityEngine.Assemblies;
using Debug = UnityEngine.Debug;

/// <summary>
/// Feeds the RGB cameras of a Meta Quest 3 / 3S into MIRAGE through the Passthrough Camera API (PCA), for a headset tethered
/// to the PC with Meta Horizon Link. Uses the PassthroughCameraAccess component of the Mixed Reality Utility Kit (MRUK,
/// package com.meta.xr.mrutilitykit, v81+). Docs: https://developers.meta.com/horizon/documentation/unity/unity-pca-overview/
///
/// The MRUK type is resolved by reflection, so the project still compiles (and the other inputs keep working) if the Meta
/// packages are missing or fail to resolve; this component then only reports the problem.
///
/// Setup: see README, section "Meta Quest 3 / 3S passthrough camera (tethered)". Requirements in short: Meta Horizon Link
/// v2.1+ with "Developer Runtime Features" and "Passthrough over Meta Quest Link" enabled (Link app > Settings > Beta),
/// Horizon OS v74+, an OVRManager in the scene with Passthrough Camera Access enabled. Link support for camera access is
/// documented by Meta since late 2026 but was unsupported before; verify it on your setup.
///
/// Alignment: MIRAGE needs several frames per result, so the camera pose of every submitted frame is stored and the pose of the
/// frame that is currently displayed (<see cref="Pipeline.PublishedFrameId"/>) is applied to <see cref="ProjectionAnchor"/>.
/// The projection then stays registered to the world while the head moves, instead of swimming with the latency.
///
/// Registration with the headset's passthrough (needed for the DR patches view):
///  - Camera poses from MRUK are in the XR tracking space; they are converted to world space with <see cref="TrackingSpace"/>
///    (the parent of the XR camera), so an XR rig that is moved or offset in the scene does not shift the projection.
///  - The projection is a grid of camera rays from MRUK's lens model (focal length, principal point, sensor crop and MIRAGE's
///    centre crop) instead of a sphere (<see cref="VideoProjectionSurface.ConfigureCameraRays"/>).
///  - With <see cref="AlignToDepth"/>, every ray is cast against Meta's environment depth when the frame arrives
///    (<see cref="EnvironmentDepthRays"/>), and the grid vertex is placed at that distance. Near objects (an arm) then line up for
///    both eyes; on a surface at a fixed distance they are shifted by the parallax between camera and eye.
///
/// Mono (default): one camera (<see cref="Camera"/>) feeds one surface that both eyes see. It lines up exactly only for the eye
/// next to that camera; the other eye sees it shifted by the parallax of its 6 cm baseline wherever the depth is inaccurate.
/// Stereo (<see cref="MirageResolution.Stereo"/>, Mono/Stereo in the headset options): both cameras run, their images are stacked in
/// one frame (<see cref="StereoLayout"/>, StereoCompose.compute) that the pipeline processes once, and each eye gets its own surface
/// (<see cref="VideoProjectionSurface.CreateEyeCopy"/>) placed by its own camera's pose, lens model and depth. Each eye then sees the
/// image of the camera in front of it, as the headset's own passthrough does. Cost: models with a fixed input size (YOLO, depth)
/// run once on the stacked frame, so each eye gets less of their input resolution; per-person models, the image passes and the
/// depth rays run for both images.
///
/// Splat person (<see cref="SplatPerson"/>, Splat in the headset options): while it is on, the person is rendered from each camera's
/// capture pose and lens (frustum of the corner rays of <see cref="BuildGridRays"/>) and composited into that camera's image before
/// the pipeline (ComposeSplat in StereoCompose.compute, mono and stereo). Its coverage is kept per frame for the DR patch mask, and its
/// distance enters the depth of the grid rays, so its pixels are projected where it stands.
/// </summary>
public class QuestPassthroughCameraInput : MonoBehaviour
{
    public enum Eye { Left, Right }

    private const string AccessTypeName = "Meta.XR.PassthroughCameraAccess";
    private const string StereoShaderPath = "Projection/StereoCompose";
    private const int PoseHistory = 240;
    private static readonly int LeftId = Shader.PropertyToID("_Left"), RightId = Shader.PropertyToID("_Right"),
        OutputId = Shader.PropertyToID("_Output"), CropId = Shader.PropertyToID("_Crop"), EyeSizeId = Shader.PropertyToID("_EyeSize"),
        LeftSplatId = Shader.PropertyToID("_LeftSplat"), RightSplatId = Shader.PropertyToID("_RightSplat"),
        CoverageId = Shader.PropertyToID("_Coverage"), StereoId = Shader.PropertyToID("_Stereo");

    [Tooltip("MIRAGE input that receives the camera frames. Found automatically if empty.")]
    public CameraInput Target;

    [Tooltip("Which headset camera to use in mono. Stereo (MirageResolution) uses both.")]
    public Eye Camera = Eye.Left;

    [Tooltip("Requested image size. Supported (Horizon OS v209+): 320x240 ... 1280x960, 1280x1280, 1728x1728. " +
             "Larger is slower in every model; 1280x960 matches MIRAGE's default load.")]
    public Vector2Int RequestedResolution = new Vector2Int(1280, 960);

    [Tooltip("Camera frame rate cap. MIRAGE processes about 30 fps at best, a higher rate only costs bandwidth over Link.")]
    [Range(1, 60)]
    public int MaxFramerate = 30;

    [Tooltip("Optional: transform moved to the camera pose of the frame MIRAGE currently displays (e.g. the viewer transform " +
             "of a VideoProjectionSurface). Leave empty to not move anything.")]
    public Transform ProjectionAnchor;

    [Tooltip("Optional: projection surface that gets the camera field of view and aspect ratio from the camera intrinsics.")]
    public VideoProjectionSurface ProjectionSurface;

    [Tooltip("Seconds without a camera image before setup hints are logged")]
    public float StartupTimeout = 10f;

    [Tooltip("Stereo: longest wait (s) for the right camera's image after the left camera delivered one. Both run at the same rate; " +
             "after the wait the right camera's previous image is used with its own pose, so a late right image never stalls the pipeline.")]
    [Range(0f, 0.1f)] public float StereoWaitSeconds = 0.03f;

    [Tooltip("Centre-crop the camera image (4:3 or 1:1) to the aspect ratio of the segmentation input (e.g. 16:9). Without the crop " +
             "the pipeline stretches the image, so persons appear squashed to the models. The projection gets the field of view of the crop.")]
    public bool CropToPipelineAspect = true;

    [Header("Registration with the headset's passthrough")]
    [Tooltip("Space of the headset poses: the parent of the XR camera (e.g. Camera Offset of the XR rig). Found automatically if empty. " +
             "Camera poses are in this space; without the conversion the projection is shifted by the position of the XR rig.")]
    public Transform TrackingSpace;

    [Tooltip("Place each part of the camera image at the distance where the camera saw it (Meta environment raycasting on the Depth " +
             "API), so near objects such as an arm line up with the passthrough for both eyes. Used in the Passthrough and DR patches " +
             "views. Over Link: 'Spatial Data over Meta Quest Link' in the Link app. Without depth the image lies at the projection " +
             "surface's viewing distance.")]
    public bool AlignToDepth = true;

    [Tooltip("Columns of the projection grid (rows follow the aspect ratio). Each grid vertex is one depth ray per camera frame: more " +
             "columns follow depth edges (an arm in front of a wall) more closely and cost more CPU time.")]
    [Range(4, 96)] public int GridColumns = 32;

    [Tooltip("Longest measured distance (m). Rays without a surface within it take the distance of their nearest measured neighbour.")]
    [Min(0.5f)] public float MaxDepthMeters = 8f;

    /// <summary>Human readable state for UI and logs</summary>
    public string Status { get; private set; } = "Not started";
    public bool IsReceiving { get; private set; }
    /// <summary>Horizontal field of view in degrees from the camera intrinsics, 0 if unknown</summary>
    public float HorizontalFieldOfView { get; private set; }
    /// <summary>Camera pixels per degree of the delivered (cropped) image, averaged over its width; 0 if unknown</summary>
    public float CameraPixelsPerDegree { get; private set; }
    /// <summary>Eye buffer pixels per degree (what is rendered and sent over Link), averaged over its width; 0 if unknown</summary>
    public float EyePixelsPerDegree { get; private set; }
    /// <summary>How the projection is registered with the passthrough (lens model, depth), per camera in stereo, for UI and logs</summary>
    public string AlignmentStatus => streams.Count > 1 && streams[1].Configured
        ? "L: " + streams[0].Alignment + " | R: " + streams[1].Alignment
        : streams.Count > 0 ? streams[0].Alignment : "";
    /// <summary>Both cameras run, one per eye (decided at start from <see cref="MirageResolution.Stereo"/>)</summary>
    public bool StereoActive => stereoActive;
    /// <summary>Mean distance (m) between the camera pose in world space and the XR camera over the first frames; a few cm expected</summary>
    public float PoseGapMeters { get; private set; }

    /// <summary>World pose of the camera and distance along each grid ray (null = viewing distance) when a frame was captured</summary>
    private struct FrameGeometry { public Pose Pose; public float[] Distances; }

    /// <summary>One headset camera: its MRUK component, latest image and pose, projection surface and per-frame geometry</summary>
    private sealed class Stream
    {
        public Eye Eye;
        public int Index; // 0 = the mono camera or, in stereo, the left camera (bottom half of the frame); 1 = the right camera
        public Component Access;
        public object LastTimestamp;
        public Texture Texture;
        public bool Fresh, Receiving, Configured, HasPose;
        public float FreshAt;
        public Pose Pose;
        public Transform Anchor;
        public VideoProjectionSurface Surface;
        public bool OwnsSurface;
        public Vector3[] GridRays;
        public int Columns, Rows;
        public float[] RawDistances;
        public bool[] Measured;
        public float[] SplatDistances; // per grid vertex, SplatPerson.SurfaceDistances
        public readonly Dictionary<long, FrameGeometry> Frames = new Dictionary<long, FrameGeometry>();
        public readonly Queue<long> Order = new Queue<long>();
        public readonly Stack<float[]> Pool = new Stack<float[]>();
        public long AppliedFrame = -1;
        public string Alignment = "";
        /// <summary>Frustum tangents (left, right, bottom, top) of the cropped image, from the corner rays; valid with GridRays</summary>
        public Vector4 Tangents;
        /// <summary>The splat person as this camera saw it in its latest image (premultiplied, coverage in alpha)</summary>
        public RenderTexture SplatView;
    }

    private readonly List<Stream> streams = new List<Stream>();
    private bool stereoActive;
    private Type accessType;
    // Keep the native callbacks alive for as long as the runtime may call them
    private static Delegate mrukOpenXrEventHandler, mrukShutdownHandler;
    private MemberInfo isPlayingMember, timestampMember, intrinsicsMember;
    private MethodInfo getTexture, getCameraPose, viewportPointToRay;
    private float startedAt;
    private bool warnedTimeout, warnedSecond;
    private Pipeline pipeline;
    private readonly EnvironmentDepthRays depth = new EnvironmentDepthRays();
    private bool depthStarted;
    // Head tracking and camera poses settle after start; the check skips the first frames and reports the median
    private const int PoseCheckSkipFrames = 90, PoseCheckFrames = 30;
    private const float PoseGapWarning = 0.2f;
    private int poseChecks;
    private readonly float[] poseGaps = new float[PoseCheckFrames];
    private RenderTexture cropped, stacked, splatCoverage;
    private ComputeShader stereoShader;
    private int composeKernel, composeSplatKernel;
    private SplatPerson splatPerson;
    /// <summary>The frame being submitted contains the splat person (its rays then take the person's distance)</summary>
    private bool splatInFrame;
    private YOLOSegmentationRunner segmentation;
    /// <summary>Part of the camera image kept by the crop (x, y), 1 = full</summary>
    private Vector2 cropFraction = Vector2.one;
    /// <summary>Size of one camera's (cropped) image in the frame given to the pipeline</summary>
    private Vector2Int eyeSize;

    private void OnEnable()
    {
        if (Target == null) Target = CameraInput.Instance != null ? CameraInput.Instance : FindAnyObjectByType<CameraInput>();
        pipeline = FindAnyObjectByType<Pipeline>();
        if (Target == null) { Fail("No CameraInput in the scene."); return; }

        Type type = CurrentAssemblies.GetLoadedAssemblies()
            .Select(assembly => assembly.GetType(AccessTypeName, false)).FirstOrDefault(found => found != null);
        if (type == null)
        {
            Fail("PassthroughCameraAccess not found. Install com.meta.xr.mrutilitykit (v81+) and com.meta.xr.sdk.core, see README.");
            return;
        }
        if (FindTypeByName("OVRManager") is Type ovrManager && FindAnyObjectByType(ovrManager) == null)
            Debug.LogWarning("[MIRAGE QUEST_CAMERA] No OVRManager in the scene. Add one (Meta > Tools > Building Blocks > " +
                             "Passthrough Camera Access) and enable Passthrough Camera Access on it, otherwise the camera stays black.", this);

        accessType = type;
        startedAt = Time.realtimeSinceStartup;
        Status = "Waiting for XR session";
        splatPerson = SplatPerson.Ensure(gameObject);
    }

    /// <summary>
    /// Creates the PassthroughCameraAccess component. Called from Update once MRUK is connected to the OpenXR session:
    /// MRUK connects only once, very early in Play mode (BeforeSplashScreen). In this project the XR session starts later,
    /// so MRUK finds no session and falls back to a mock camera ("OpenXR is not available" in the log). See EnsureMrukOpenXr.
    /// </summary>
    private void StartCamera()
    {
        Type type = accessType;
        isPlayingMember = Member(type, "IsPlaying");
        timestampMember = Member(type, "Timestamp");
        intrinsicsMember = Member(type, "Intrinsics");
        getTexture = type.GetMethod("GetTexture", Type.EmptyTypes);
        getCameraPose = type.GetMethod("GetCameraPose", Type.EmptyTypes);
        viewportPointToRay = type.GetMethod("ViewportPointToRay", new[] { typeof(Vector2), typeof(Pose?) });
        if (getTexture == null)
        {
            Fail("PassthroughCameraAccess.GetTexture() not found; this MRUK version is not supported.");
            return;
        }

        stereoActive = MirageResolution.Active != null && MirageResolution.Active.Stereo;
        streams.Clear();
        if (stereoActive)
        {
            streams.Add(CreateStream(Eye.Left, 0));
            streams.Add(CreateStream(Eye.Right, 1));
        }
        else streams.Add(CreateStream(Camera, 0));

        Target.AutoPollExternalTexture = false; // frames are submitted only when the camera delivered a new one
        foreach (var stream in streams)
        {
            stream.Access.gameObject.SetActive(true);
            ((Behaviour)stream.Access).enabled = true;
        }
        startedAt = Time.realtimeSinceStartup;
        warnedTimeout = warnedSecond = false;
        IsReceiving = false;
        Status = "Waiting for camera";
        MirageDiagnostics.Record("input.quest_camera.started", "Quest passthrough camera input started.",
            new { camera = stereoActive ? "Left+Right" : Camera.ToString(), stereo = stereoActive });
    }

    /// <summary>A PassthroughCameraAccess for <paramref name="eye"/>, configured on an inactive object so the settings are in place before its OnEnable runs</summary>
    private Stream CreateStream(Eye eye, int index)
    {
        var holder = new GameObject("Passthrough Camera Access (" + eye + ")");
        holder.SetActive(false);
        holder.transform.SetParent(transform, false);
        var access = holder.AddComponent(accessType);
        // PassthroughCameraAccess rejects some settings (e.g. MaxFramerate) while the component is enabled, even on an inactive object
        ((Behaviour)access).enabled = false;
        if (!TrySet(access, "CameraPosition", eye.ToString()) | !TrySet(access, "RequestedResolution", RequestedResolution) |
            !TrySet(access, "MaxFramerate", MaxFramerate))
            Debug.LogWarning("[MIRAGE QUEST_CAMERA] Some PassthroughCameraAccess settings could not be applied (API changed?); defaults are used.", this);
        return new Stream
        {
            Eye = eye, Index = index, Access = access,
            Anchor = index == 0 ? ProjectionAnchor : null,
            Surface = index == 0 ? ProjectionSurface : null,
        };
    }

    private void OnDisable()
    {
        foreach (var stream in streams)
        {
            Release(ref stream.SplatView);
            if (stream.Access != null) Destroy(stream.Access.gameObject);
            if (stream.OwnsSurface)
            {
                if (stream.Surface != null) Destroy(stream.Surface.gameObject);
                if (stream.Anchor != null) Destroy(stream.Anchor.gameObject);
            }
        }
        streams.Clear();
        if (ProjectionSurface != null) ProjectionSurface.SetEyeView(StereoLayout.BothEyes, new Vector4(0f, 0f, 1f, 1f));
        accessType = null;
        IsReceiving = false;
        depth.Stop();
        depthStarted = false;
        poseChecks = 0;
        if (Target != null && Target.UseExternalTextureInput) Target.StopInput();
        Release(ref cropped);
        Release(ref stacked);
        Release(ref splatCoverage);
        Status = "Stopped";
    }

    private static void Release(ref RenderTexture texture)
    {
        if (texture == null) return;
        texture.Release();
        Destroy(texture);
        texture = null;
    }

    /// <summary>
    /// Sets <see cref="cropFraction"/> (the centre part of a camera image of <paramref name="texture"/>'s size with the aspect ratio of
    /// one eye's image in the segmentation input, see <see cref="CropToPipelineAspect"/>) and <see cref="eyeSize"/>.
    /// </summary>
    private void UpdateCrop(Texture texture)
    {
        cropFraction = Vector2.one;
        if (segmentation == null) segmentation = FindAnyObjectByType<YOLOSegmentationRunner>();
        int eyeHeight = segmentation != null ? StereoLayout.EyeHeight(segmentation.ImageHeight, stereoActive) : 0;
        if (CropToPipelineAspect && segmentation != null && segmentation.ImageWidth > 0 && eyeHeight > 0)
        {
            float target = segmentation.ImageWidth / (float)eyeHeight;
            float source = texture.width / (float)texture.height;
            if (Mathf.Abs(source - target) >= 1e-3f)
                cropFraction = source > target ? new Vector2(target / source, 1f) : new Vector2(1f, source / target);
        }
        eyeSize = new Vector2Int(Mathf.Max(1, Mathf.RoundToInt(texture.width * cropFraction.x)),
                                 Mathf.Max(1, Mathf.RoundToInt(texture.height * cropFraction.y)));
    }

    /// <summary>The camera image, centre-cropped to the aspect ratio of the segmentation input (mono)</summary>
    private Texture PrepareFrame(Texture texture)
    {
        UpdateCrop(texture);
        if (cropFraction == Vector2.one) return texture;
        if (cropped == null || cropped.width != eyeSize.x || cropped.height != eyeSize.y)
        {
            Release(ref cropped);
            cropped = new RenderTexture(eyeSize.x, eyeSize.y, 0, RenderTextureFormat.ARGB32) { name = "MIRAGE Quest camera (cropped)" };
            cropped.Create();
        }
        Graphics.Blit(texture, cropped, cropFraction, (Vector2.one - cropFraction) * 0.5f);
        return cropped;
    }

    /// <summary>Both camera images, centre-cropped like <see cref="PrepareFrame"/>, stacked in one frame (<see cref="StereoLayout"/>)</summary>
    private Texture ComposeStereo(Texture left, Texture right)
    {
        UpdateCrop(left);
        if (!EnsureStereoShader())
        {
            Fail("Shader Resources/" + StereoShaderPath + " is missing; stereo needs it. Choose Mono or restore the file.");
            return null;
        }
        int frameHeight = StereoLayout.FrameHeight(eyeSize.y, true);
        var output = EnsureComputedFrame(frameHeight);
        stereoShader.SetTexture(composeKernel, LeftId, left);
        stereoShader.SetTexture(composeKernel, RightId, right);
        stereoShader.SetTexture(composeKernel, OutputId, output);
        stereoShader.SetVector(CropId, cropFraction);
        stereoShader.SetInts(EyeSizeId, eyeSize.x, eyeSize.y);
        stereoShader.Dispatch(composeKernel, (eyeSize.x + 7) / 8, (frameHeight + 7) / 8, 1);
        return output;
    }

    /// <summary>
    /// The frame of <see cref="PrepareFrame"/> (mono, <paramref name="right"/> null) or <see cref="ComposeStereo"/> with the splat person
    /// composited into each camera image from that camera's <see cref="Stream.SplatView"/>; its coverage goes to <see cref="splatCoverage"/>.
    /// </summary>
    private Texture ComposeWithSplat(Stream left, Stream right)
    {
        if (!EnsureStereoShader()) return null;
        bool stereo = right != null;
        right ??= left;
        int frameHeight = StereoLayout.FrameHeight(eyeSize.y, stereo);
        var output = EnsureComputedFrame(frameHeight);
        if (splatCoverage == null || splatCoverage.width != eyeSize.x || splatCoverage.height != frameHeight)
        {
            Release(ref splatCoverage);
            splatCoverage = new RenderTexture(eyeSize.x, frameHeight, 0, RenderTextureFormat.RHalf, RenderTextureReadWrite.Linear)
            {
                name = "MIRAGE splat coverage (frame)",
                enableRandomWrite = true,
            };
            splatCoverage.Create();
        }
        stereoShader.SetTexture(composeSplatKernel, LeftId, left.Texture);
        stereoShader.SetTexture(composeSplatKernel, RightId, right.Texture);
        stereoShader.SetTexture(composeSplatKernel, LeftSplatId, left.SplatView);
        stereoShader.SetTexture(composeSplatKernel, RightSplatId, right.SplatView);
        stereoShader.SetTexture(composeSplatKernel, OutputId, output);
        stereoShader.SetTexture(composeSplatKernel, CoverageId, splatCoverage);
        stereoShader.SetVector(CropId, cropFraction);
        stereoShader.SetInts(EyeSizeId, eyeSize.x, eyeSize.y);
        stereoShader.SetInt(StereoId, stereo ? 1 : 0);
        stereoShader.Dispatch(composeSplatKernel, (eyeSize.x + 7) / 8, (frameHeight + 7) / 8, 1);
        return output;
    }

    private bool EnsureStereoShader()
    {
        if (stereoShader != null) return true;
        stereoShader = Resources.Load<ComputeShader>(StereoShaderPath);
        if (stereoShader == null) return false;
        composeKernel = stereoShader.FindKernel("Compose");
        composeSplatKernel = stereoShader.FindKernel("ComposeSplat");
        return true;
    }

    /// <summary>The frame written by StereoCompose.compute, <see cref="eyeSize"/> wide and <paramref name="height"/> high</summary>
    private RenderTexture EnsureComputedFrame(int height)
    {
        if (stacked != null && stacked.width == eyeSize.x && stacked.height == height) return stacked;
        Release(ref stacked);
        // Linear half floats: writable by compute shaders everywhere; sampling returns the same values as the sRGB mono frame
        stacked = new RenderTexture(eyeSize.x, height, 0, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear)
        {
            name = "MIRAGE Quest camera frame (computed)",
            enableRandomWrite = true,
        };
        stacked.Create();
        return stacked;
    }

    /// <summary>
    /// Renders the splat person into <see cref="Stream.SplatView"/> of the left and (stereo, a different stream) right camera from
    /// their latest image's pose. False if the person is off or a camera has no pose or lens model yet; the frame then has no splat.
    /// </summary>
    private bool RenderSplatViews(Stream left, Stream right)
    {
        if (splatPerson == null || !splatPerson.ReadyToRender) return false;
        UpdateCrop(left.Texture);
        return RenderSplatView(left) && (right == null || right == left || RenderSplatView(right));
    }

    private bool RenderSplatView(Stream stream)
    {
        if (!stream.HasPose || stream.GridRays == null || stream.Tangents.y <= stream.Tangents.x) return false;
        if (stream.SplatView == null || stream.SplatView.width != eyeSize.x || stream.SplatView.height != eyeSize.y)
        {
            Release(ref stream.SplatView);
            stream.SplatView = new RenderTexture(eyeSize.x, eyeSize.y, 24, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear)
            {
                name = "MIRAGE splat person (" + stream.Eye + " camera)",
            };
            stream.SplatView.Create();
        }
        return splatPerson.RenderView(stream.Pose, stream.Tangents, stream.SplatView);
    }

    private void Update()
    {
        if (streams.Count == 0)
        {
            if (accessType == null) return;
            // Wait for the XR session, then connect MRUK to it; start anyway after the timeout so the hints below are logged
            bool ready = EnsureMrukOpenXr(out string problem);
            if (!ready && Time.realtimeSinceStartup - startedAt < StartupTimeout) return;
            if (!ready)
                Debug.LogWarning("[MIRAGE QUEST_CAMERA] MRUK is not connected to the XR session (" + problem + "); " +
                                 "the camera will use MRUK's mock fallback. Is the headset in Link and XR initialized?", this);
            StartCamera();
            if (streams.Count == 0) return;
        }
        foreach (var stream in streams) Poll(stream);
        var primary = streams[0];
        var second = streams.Count > 1 ? streams[1] : null;
        CheckStartup(primary, second);
        bool waitForSecond = second != null && second.Receiving && !second.Fresh &&
                             Time.realtimeSinceStartup - primary.FreshAt < StereoWaitSeconds;
        if (!primary.Fresh || waitForSecond)
        {
            UpdateAnchors();
            return;
        }

        // Until the right camera delivers, its half of the frame repeats the left image and both eyes see the left surface
        var right = second == null ? null : second.Receiving ? second : primary;
        splatInFrame = RenderSplatViews(primary, right);
        var frame = splatInFrame ? ComposeWithSplat(primary, right)
                  : right == null ? PrepareFrame(primary.Texture)
                  : ComposeStereo(primary.Texture, right.Texture);
        if (frame == null) return;
        if (!IsReceiving)
        {
            IsReceiving = true;
            Status = "Receiving " + primary.Texture.width + "x" + primary.Texture.height +
                     (cropFraction != Vector2.one ? " (cropped to " + eyeSize.x + "x" + eyeSize.y + ")" : "") +
                     (second != null ? " per camera, stereo" : "");
            Target.StartExternalTexture(frame);
        }
        foreach (var stream in streams)
            if (stream.Receiving && !stream.Configured) ConfigureProjection(stream);
        Target.SubmitExternalFrame(frame);
        if (splatInFrame) splatPerson.StoreCoverage(Target.FrameId, splatCoverage);
        foreach (var stream in streams)
        {
            if (stream.Receiving) RememberFrame(stream, Target.FrameId);
            stream.Fresh = false;
        }
        UpdateAnchors();
    }

    /// <summary>Takes the camera's image and pose if it delivered a new image since the last poll</summary>
    private void Poll(Stream stream)
    {
        bool playing = isPlayingMember == null || Get<bool>(isPlayingMember, stream.Access);
        var texture = playing ? getTexture.Invoke(stream.Access, null) as Texture : null;
        object timestamp = timestampMember != null ? GetValue(timestampMember, stream.Access) : Time.frameCount;
        if (texture == null || texture.width <= 16 || !playing || Equals(timestamp, stream.LastTimestamp)) return;
        stream.LastTimestamp = timestamp;
        stream.Texture = texture;
        if (!stream.Fresh) stream.FreshAt = Time.realtimeSinceStartup;
        stream.Fresh = true;
        stream.Receiving = true;
        // The pose of the image just taken; a later image of the same camera replaces both
        stream.HasPose = false;
        if (getCameraPose != null && getCameraPose.Invoke(stream.Access, null) is Pose trackingPose)
        {
            stream.Pose = ToWorld(trackingPose);
            stream.HasPose = true;
        }
    }

    /// <summary>Logs setup hints when no camera image arrives, and once if the right camera stays dark in stereo</summary>
    private void CheckStartup(Stream primary, Stream second)
    {
        float elapsed = Time.realtimeSinceStartup - startedAt;
        if (!primary.Receiving && !warnedTimeout && elapsed > StartupTimeout)
        {
            warnedTimeout = true;
            Status = "No camera image";
            Debug.LogWarning("[MIRAGE QUEST_CAMERA] No passthrough camera image after " + StartupTimeout + " s. Check: Quest 3/3S on " +
                "Horizon OS v74+, Meta Horizon Link v2.1+, Link app Settings > Beta: 'Developer Runtime Features' and 'Passthrough over " +
                "Meta Quest Link' on (restart Unity after changing), OVRManager with Passthrough Camera Access enabled, " +
                "Meta Quest Link set as the active OpenXR runtime. If it worked earlier in this Link session and the log shows " +
                "'xrStartPassthroughCameraProviderMETAX1 failed with error XR_ERROR_RUNTIME_FAILURE', another process still holds the " +
                "camera: quit Unity, restart the Meta Horizon Link app (or reconnect Link on the headset), then press Play again.", this);
            MirageDiagnostics.Record("input.quest_camera.no_image", "No passthrough camera image.", null, "error");
        }
        if (second != null && primary.Receiving && !second.Receiving && !warnedSecond && elapsed > StartupTimeout)
        {
            warnedSecond = true;
            const string message = "Stereo: the right camera delivers no image; both eyes see the left camera (mono). Does this " +
                                   "Link/Horizon OS version allow two camera streams? Choose Mono in the headset options to save the work.";
            Status += " (right camera missing)";
            Debug.LogWarning("[MIRAGE QUEST_CAMERA] " + message, this);
            MirageDiagnostics.Record("input.quest_camera.no_right_image", message, null, "warning");
        }
    }

    /// <summary>Stores the camera pose (world space) and, with depth, the distance along every grid ray for a submitted frame</summary>
    private void RememberFrame(Stream stream, long frameId)
    {
        if (!stream.HasPose) return;
        if (stream.Index == 0) CheckPose(stream.Pose);
        stream.Frames[frameId] = new FrameGeometry { Pose = stream.Pose, Distances = MeasureDistances(stream) };
        stream.Order.Enqueue(frameId);
        while (stream.Order.Count > PoseHistory)
        {
            long oldest = stream.Order.Dequeue();
            if (stream.Frames.TryGetValue(oldest, out var old) && old.Distances != null) stream.Pool.Push(old.Distances);
            stream.Frames.Remove(oldest);
        }
    }

    /// <summary>The parent of the XR camera: MRUK poses (OpenXR app space) are the XR camera's local poses</summary>
    private Transform ResolveTrackingSpace()
    {
        if (TrackingSpace == null && UnityEngine.Camera.main != null) TrackingSpace = UnityEngine.Camera.main.transform.parent;
        return TrackingSpace;
    }

    private Pose ToWorld(Pose pose)
    {
        var space = ResolveTrackingSpace();
        return space == null ? pose : new Pose(space.TransformPoint(pose.position), space.rotation * pose.rotation);
    }

    /// <summary>
    /// The camera sits a few cm from the eyes, so its world pose must be close to the XR camera. A gap of decimetres means the
    /// camera poses and the XR camera use different tracking spaces, and the projection cannot line up with the passthrough.
    /// </summary>
    private void CheckPose(Pose cameraPose)
    {
        var eye = UnityEngine.Camera.main;
        if (eye == null || poseChecks >= PoseCheckSkipFrames + PoseCheckFrames) return;
        int index = poseChecks++ - PoseCheckSkipFrames;
        if (index < 0) return;
        poseGaps[index] = Vector3.Distance(cameraPose.position, eye.transform.position);
        if (index < PoseCheckFrames - 1) return;
        var sorted = (float[])poseGaps.Clone();
        Array.Sort(sorted);
        PoseGapMeters = sorted[PoseCheckFrames / 2];
        string message = $"Camera pose vs XR camera: {PoseGapMeters * 100f:0.0} cm median over {PoseCheckFrames} frames after the first " +
                         $"{PoseCheckSkipFrames} (range {sorted[0] * 100f:0.0} to {sorted[PoseCheckFrames - 1] * 100f:0.0} cm)";
        if (PoseGapMeters > PoseGapWarning)
        {
            message += " (expected a few cm). The camera poses are in another space than the XR camera: set " + nameof(TrackingSpace) +
                       " to the transform whose local space holds the headset poses. The projection is shifted until then.";
            Debug.LogWarning("[MIRAGE QUEST_CAMERA] " + message, this);
        }
        else Debug.Log("[MIRAGE QUEST_CAMERA] " + message, this);
        MirageDiagnostics.Record("input.quest_camera.pose_check", message,
            new { gap_m = PoseGapMeters, tracking_space = TrackingSpace != null ? TrackingSpace.name : "none" },
            PoseGapMeters > PoseGapWarning ? "warning" : "info");
    }

    /// <summary>Depth is measured in the views that show the passthrough (or without a HeadsetView)</summary>
    private bool WantsDepth(Stream stream) => AlignToDepth && stream.GridRays != null &&
                                             (HeadsetView.Active == null || HeadsetView.Active.EffectiveMode != HeadsetViewMode.Black);

    /// <summary>Distance along every grid ray of <paramref name="stream"/> from its camera pose to the real surroundings, or null (viewing distance)</summary>
    private float[] MeasureDistances(Stream stream)
    {
        var rays = stream.GridRays;
        if (rays == null) return null;
        float fallback = stream.Surface != null ? stream.Surface.ViewingDistanceMeters : 1f;
        string fixedDistance = "fixed distance " + fallback.ToString("0.0") + " m";
        if (!WantsDepth(stream))
        {
            stream.Alignment = "Lens model, " + fixedDistance + (AlignToDepth ? " (depth only in passthrough views)" : "");
            return SplatOnlyDistances(stream, fallback);
        }
        if (!depthStarted)
        {
            depthStarted = true;
            depth.Start(transform, ResolveTrackingSpace());
        }
        if (!depth.IsActive) { stream.Alignment = depth.Status + "; " + fixedDistance; return SplatOnlyDistances(stream, fallback); }

        var watch = Stopwatch.StartNew();
        for (int i = 0; i < rays.Length; i++)
        {
            var result = depth.Cast(stream.Pose.position, stream.Pose.rotation * rays[i], MaxDepthMeters, out stream.RawDistances[i]);
            if (result == EnvironmentDepthRays.Result.NotReady)
            {
                stream.Alignment = "Depth: waiting for the raycaster; " + fixedDistance;
                return SplatOnlyDistances(stream, fallback);
            }
            stream.Measured[i] = result == EnvironmentDepthRays.Result.Hit;
        }
        int splatRays = AddSplatDepth(stream);
        int hits = CameraRayGeometry.FillHoles(stream.RawDistances, stream.Measured, stream.Columns, stream.Rows, fallback);
        if (hits == 0)
        {
            stream.Alignment = "Depth: no surface hit; " + fixedDistance;
            return null;
        }
        var distances = TakeDistances(stream);
        CameraRayGeometry.DilateNear(stream.RawDistances, distances, stream.Columns, stream.Rows);
        stream.Alignment = $"Depth-aligned: {hits}/{rays.Length} rays hit" + (splatRays > 0 ? $" ({splatRays} on the splat person)" : "") +
                           $", {watch.Elapsed.TotalMilliseconds:0.0} ms";
        depth.Report(AlignmentStatus);
        return distances;
    }

    /// <summary>A pooled distance array of the grid's size</summary>
    private static float[] TakeDistances(Stream stream)
    {
        int length = stream.GridRays.Length;
        while (stream.Pool.Count > 0 && stream.Pool.Peek().Length != length) stream.Pool.Pop();
        return stream.Pool.Count > 0 ? stream.Pool.Pop() : new float[length];
    }

    /// <summary>
    /// Where the frame shows the splat person (<see cref="splatInFrame"/>) and it is nearer than the measured surroundings, the ray takes
    /// the distance to the person's surface (<see cref="SplatPerson.SurfaceDistances"/>; the cylinder around the person without splat
    /// centres). Returns the number of such rays.
    /// </summary>
    private int AddSplatDepth(Stream stream)
    {
        if (!splatInFrame || splatPerson == null) return 0;
        bool surface = splatPerson.SurfaceDistances(stream.Pose, stream.Tangents, stream.Columns, stream.Rows, stream.SplatDistances);
        int count = 0;
        for (int i = 0; i < stream.GridRays.Length; i++)
        {
            float distance = surface ? stream.SplatDistances[i]
                           : splatPerson.RayDistance(stream.Pose.position, stream.Pose.rotation * stream.GridRays[i]);
            if (float.IsPositiveInfinity(distance) || (stream.Measured[i] && stream.RawDistances[i] <= distance)) continue;
            stream.RawDistances[i] = distance;
            stream.Measured[i] = true;
            count++;
        }
        return count;
    }

    /// <summary>Without measured depth: the viewing distance everywhere except on the splat person (null if the frame has none)</summary>
    private float[] SplatOnlyDistances(Stream stream, float fallback)
    {
        Array.Clear(stream.Measured, 0, stream.Measured.Length);
        int count = AddSplatDepth(stream);
        if (count == 0) return null;
        for (int i = 0; i < stream.RawDistances.Length; i++)
            if (!stream.Measured[i]) stream.RawDistances[i] = fallback;
        var distances = TakeDistances(stream);
        CameraRayGeometry.DilateNear(stream.RawDistances, distances, stream.Columns, stream.Rows);
        stream.Alignment += $" (splat person on {count} rays)";
        return distances;
    }

    /// <summary>Moves each camera's anchor to where it was when the displayed frame was captured, with that frame's distances</summary>
    private void UpdateAnchors()
    {
        if (pipeline == null) return;
        long published = pipeline.PublishedFrameId;
        foreach (var stream in streams)
        {
            if (stream.Anchor == null || !stream.Frames.TryGetValue(published, out var frame)) continue;
            stream.Anchor.SetPositionAndRotation(frame.Pose.position, frame.Pose.rotation);
            var surface = stream.Surface;
            if (surface == null) continue;
            if (published != stream.AppliedFrame && surface.UsesCameraRays) surface.SetRayDistances(frame.Distances);
            stream.AppliedFrame = published;
            surface.UpdateProjectionTransform();
        }
    }

    /// <summary>
    /// Unit ray of every grid vertex in <paramref name="stream"/>'s camera frame, from MRUK's lens model (ViewportPointToRay with an
    /// identity pose) and MIRAGE's centre crop. False if MRUK cannot provide rays.
    /// </summary>
    private bool BuildGridRays(Stream stream)
    {
        stream.GridRays = null;
        if (viewportPointToRay == null || stream.Access == null) return false;
        int columns = Mathf.Max(1, GridColumns), rows = CameraRayGeometry.Rows(columns, eyeSize.x / (float)eyeSize.y);
        var rays = new Vector3[(columns + 1) * (rows + 1)];
        var arguments = new object[] { null, (Pose?)Pose.identity };
        for (int y = 0; y <= rows; y++)
        for (int x = 0; x <= columns; x++)
        {
            CameraRayGeometry.VertexUv(x, y, columns, rows, out float u, out float v);
            CameraRayGeometry.CropToViewport(u, v, cropFraction.x, cropFraction.y, out float viewportX, out float viewportY);
            arguments[0] = new Vector2(viewportX, viewportY);
            var direction = ((Ray)viewportPointToRay.Invoke(stream.Access, arguments)).direction;
            if (direction.sqrMagnitude < 1e-8f) return false; // MRUK returns default(Ray) when the camera is not playing
            rays[y * (columns + 1) + x] = direction.normalized;
        }
        stream.GridRays = rays;
        stream.Columns = columns;
        stream.Rows = rows;
        // Frustum of the cropped image for rendering the splat person (pinhole: the corner rays define it)
        var bottomLeft = rays[0];
        var topRight = rays[rays.Length - 1];
        stream.Tangents = SplatPlacement.Frustum(bottomLeft.x, bottomLeft.y, bottomLeft.z, topRight.x, topRight.y, topRight.z,
                                                 out float left, out float right, out float bottom, out float top)
            ? new Vector4(left, right, bottom, top) : Vector4.zero;
        stream.RawDistances = new float[rays.Length];
        stream.Measured = new bool[rays.Length];
        stream.SplatDistances = new float[rays.Length];
        stream.Pool.Clear();
        return true;
    }

    /// <summary>The right camera's surface in stereo: a copy of <see cref="ProjectionSurface"/> placed by its own anchor</summary>
    private void EnsureEyeSurface(Stream stream)
    {
        if (stream.Surface != null || ProjectionSurface == null) return;
        stream.Anchor = new GameObject("MIRAGE projection anchor (" + stream.Eye + " camera)").transform;
        stream.Surface = ProjectionSurface.CreateEyeCopy(ProjectionSurface.name + " (" + stream.Eye + " eye)", stream.Anchor);
        stream.OwnsSurface = true;
    }

    /// <summary>
    /// Mono: the surface shows the whole frame to both eyes. Stereo: each surface shows its camera's half of the frame to its eye;
    /// until the right camera's surface exists, the left surface is shown to both eyes.
    /// </summary>
    private void ApplyEyeViews()
    {
        bool split = stereoActive && streams.Count > 1 && streams[1].Configured && streams[1].Surface != null;
        foreach (var stream in streams)
        {
            if (stream.Surface == null) continue;
            int rectEye = stereoActive ? stream.Index : StereoLayout.BothEyes;
            StereoLayout.EyeRect(rectEye, stereoActive, out float x, out float y, out float width, out float height);
            int eye = !stereoActive || (stream.Index == 0 && !split) ? StereoLayout.BothEyes : stream.Index;
            stream.Surface.SetEyeView(eye, new Vector4(x, y, width, height));
        }
    }

    private void ConfigureProjection(Stream stream)
    {
        stream.Configured = true;
        float fieldOfView = 0f;
        object intrinsics = intrinsicsMember != null ? GetValue(intrinsicsMember, stream.Access) : null;
        if (intrinsics != null)
        {
            // Assumes the image covers the full sensor width (true for the listed resolutions per Meta's samples; verify for crops)
            var focal = GetValue(intrinsics, "FocalLength");
            var sensor = GetValue(intrinsics, "SensorResolution");
            if (focal is Vector2 f && sensor is Vector2Int s && f.x > 0)
                // A centre crop keeps the optical axis; it narrows the field of view by the kept fraction of the image width
                fieldOfView = 2f * Mathf.Atan(cropFraction.x * s.x * 0.5f / f.x) * Mathf.Rad2Deg;
        }
        if (stream.Index > 0) EnsureEyeSurface(stream);
        var surface = stream.Surface;
        if (surface != null)
        {
            if (BuildGridRays(stream)) surface.ConfigureCameraRays(stream.GridRays, stream.Columns, stream.Rows);
            else if (fieldOfView > 0) surface.Configure(fieldOfView, eyeSize.x / (float)eyeSize.y);
            stream.Alignment = stream.GridRays != null ? "Lens model (" + (stream.Columns + 1) + "x" + (stream.Rows + 1) + " rays)" : "Sphere (no MRUK lens model)";
        }
        ApplyEyeViews();
        RecordLens(stream, intrinsics);
        if (stream.Index > 0)
        {
            Debug.Log($"[MIRAGE QUEST_CAMERA] {stream.Eye} camera: {fieldOfView:0}° FOV, own surface for the {stream.Eye.ToString().ToLowerInvariant()} eye", this);
            return;
        }

        // Sharpness readout: below the eye buffer density the camera image is magnified and looks soft or blocky
        HorizontalFieldOfView = fieldOfView;
        CameraPixelsPerDegree = fieldOfView > 0 ? eyeSize.x / fieldOfView : 0f;
        EyePixelsPerDegree = EyeBufferPixelsPerDegree();
        if (CameraPixelsPerDegree > 0)
            Status += $", {HorizontalFieldOfView:0}° FOV, {CameraPixelsPerDegree:0.0} px/°" + (EyePixelsPerDegree > 0 ? $" (eye buffer {EyePixelsPerDegree:0.0})" : "");
        Debug.Log("[MIRAGE QUEST_CAMERA] " + Status, this);
        MirageDiagnostics.Record("input.quest_camera.density", Status,
            new { width = eyeSize.x, height = eyeSize.y, fov = HorizontalFieldOfView, camera_ppd = CameraPixelsPerDegree, eye_ppd = EyePixelsPerDegree, stereo = stereoActive });
    }

    /// <summary>Lens model and position of the camera relative to the head, for checking the registration with the passthrough</summary>
    private void RecordLens(Stream stream, object intrinsics)
    {
        if (intrinsics == null) return;
        var lens = GetValue(intrinsics, "LensOffset") is Pose offset ? offset : Pose.identity;
        MirageDiagnostics.Record("input.quest_camera.lens", stream.Alignment, new
        {
            camera = stream.Eye.ToString(),
            focal = GetValue(intrinsics, "FocalLength")?.ToString(),
            principal_point = GetValue(intrinsics, "PrincipalPoint")?.ToString(),
            sensor = GetValue(intrinsics, "SensorResolution")?.ToString(),
            crop = cropFraction.ToString("0.000"),
            lens_offset_m = lens.position.ToString("0.000"),
            lens_rotation_deg = lens.rotation.eulerAngles.ToString("0.0"),
        });
    }

    /// <summary>Average horizontal pixels per degree of the left eye buffer, from its width and the stereo projection</summary>
    private static float EyeBufferPixelsPerDegree()
    {
        var eye = UnityEngine.Camera.main;
        int width = UnityEngine.XR.XRSettings.eyeTextureWidth;
        if (eye == null || !eye.stereoEnabled || width <= 0) return 0f;
        var projection = eye.GetStereoProjectionMatrix(UnityEngine.Camera.StereoscopicEye.Left);
        if (Mathf.Abs(projection.m00) < 1e-6f) return 0f;
        // Frustum edges as tangents: m00 = 2 / (right - left), m02 = (right + left) / (right - left)
        float right = (1f + projection.m02) / projection.m00, left = (projection.m02 - 1f) / projection.m00;
        float fieldOfView = (Mathf.Atan(right) - Mathf.Atan(left)) * Mathf.Rad2Deg;
        return fieldOfView > 0f ? width / fieldOfView : 0f;
    }

    private void Fail(string message)
    {
        Status = message;
        Debug.LogError("[MIRAGE QUEST_CAMERA] " + message, this);
        MirageDiagnostics.Record("input.quest_camera.failed", message, null, "error");
        enabled = false;
    }

    /// <summary>
    /// Does what MRUK.InitializeSharedLibrary (MRUK.Shared.cs) does when OpenXR is available at startup, once the session exists:
    /// MRUKNativeFuncs.InitOpenXr with OVRPlugin's instance/session/app space, plus MRUK's OpenXR event and shutdown handlers.
    /// All members are internal/private in MRUK 207.0.1, hence reflection; returns false (and keeps waiting) until OVRPlugin runs.
    /// Remove once MRUK initializes after the XR session itself.
    /// </summary>
    private static bool EnsureMrukOpenXr(out string problem)
    {
        problem = null;
        const BindingFlags any = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static;
        Type mruk = FindTypeByName("Meta.XR.MRUtilityKit.MRUK"), native = FindTypeByName("Meta.XR.MRUtilityKit.MRUKNativeFuncs"),
             ovr = FindTypeByName("OVRPlugin");
        var initialisedField = mruk?.GetField("_openXrInitialised", any);
        var appSpaceField = mruk?.GetField("_currentAppSpace", any);
        var initOpenXr = native?.GetField("InitOpenXr", any)?.GetValue(null) as Delegate;
        if (initialisedField == null || ovr == null || initOpenXr == null) { problem = "MRUK/OVRPlugin API not found"; return false; }
        if ((bool)initialisedField.GetValue(null)) return true;
        if (!(ovr.GetProperty("initialized", any)?.GetValue(null) is bool running && running)) { problem = "OVRPlugin not initialized"; return false; }

        ulong instance = (ulong)ovr.GetMethod("GetNativeOpenXRInstance", any).Invoke(null, null);
        ulong session = (ulong)ovr.GetMethod("GetNativeOpenXRSession", any).Invoke(null, null);
        var procAddr = (IntPtr)ovr.GetMethod("GetOpenXRInstanceProcAddrFunc", any).Invoke(null, null);
        ulong appSpace = (ulong)ovr.GetMethod("GetAppSpace", any).Invoke(null, null);
        if (instance == 0 || session == 0 || procAddr == IntPtr.Zero) { problem = "no OpenXR session yet"; return false; }

        object result = initOpenXr.DynamicInvoke(instance, session, procAddr, appSpace, null, 0u);
        if (result == null || result.ToString() != "Success") { problem = "InitOpenXr returned " + result; return false; }
        initialisedField.SetValue(null, true);
        appSpaceField?.SetValue(null, appSpace);

        RegisterMrukHandler(ovr, mruk, "OpenXREventDelegateType", "OnOpenXrEvent", "RegisterOpenXREventHandler", ref mrukOpenXrEventHandler);
        RegisterMrukHandler(ovr, mruk, "ShutdownEventDelegateType", "OnShutdownEvent", "RegisterShutdownEventHandler", ref mrukShutdownHandler);
        Debug.Log("[MIRAGE QUEST_CAMERA] Connected MRUK to the OpenXR session after XR startup.");
        return true;
    }

    private static void RegisterMrukHandler(Type ovr, Type mruk, string delegateTypeName, string methodName, string registerName, ref Delegate keepAlive)
    {
        const BindingFlags any = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static;
        var delegateType = ovr.GetNestedType(delegateTypeName, any);
        var method = mruk.GetMethod(methodName, any);
        var register = ovr.GetMethod(registerName, any);
        if (delegateType == null || method == null || register == null)
        {
            Debug.LogWarning("[MIRAGE QUEST_CAMERA] Could not register MRUK " + methodName + " (API changed?).");
            return;
        }
        keepAlive = Delegate.CreateDelegate(delegateType, method);
        register.Invoke(null, new object[] { keepAlive });
    }

    // ---- reflection helpers (MRUK is an optional dependency) ----
    private static Type FindTypeByName(string fullName) => CurrentAssemblies.GetLoadedAssemblies()
        .Select(assembly => assembly.GetType(fullName, false)).FirstOrDefault(found => found != null);

    private static MemberInfo Member(Type type, string name) =>
        (MemberInfo)type.GetProperty(name, BindingFlags.Public | BindingFlags.Instance) ?? type.GetField(name, BindingFlags.Public | BindingFlags.Instance);

    private static object GetValue(MemberInfo member, object target) =>
        member is PropertyInfo p ? p.GetValue(target) : ((FieldInfo)member).GetValue(target);

    private static T Get<T>(MemberInfo member, object target) => GetValue(member, target) is T value ? value : default;

    private static object GetValue(object target, string name)
    {
        var type = target.GetType();
        var member = Member(type, name);
        return member is PropertyInfo p ? p.GetValue(target) : member is FieldInfo f ? f.GetValue(target) : null;
    }

    private static bool TrySet(object target, string name, object value)
    {
        var member = Member(target.GetType(), name);
        Type memberType = member is PropertyInfo p && p.CanWrite ? p.PropertyType : member is FieldInfo f ? f.FieldType : null;
        if (memberType == null) return false;
        try
        {
            object converted = memberType.IsEnum ? Enum.Parse(memberType, value.ToString())
                : memberType.IsInstanceOfType(value) ? value : Convert.ChangeType(value, memberType);
            if (member is PropertyInfo property) property.SetValue(target, converted);
            else ((FieldInfo)member).SetValue(target, converted);
            return true;
        }
        catch (Exception exception) when (exception is ArgumentException || exception is InvalidCastException || exception is FormatException)
        {
            return false;
        }
    }
}
