using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using GaussianSplatting.Runtime;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR;

/// <summary>
/// A Gaussian splat of a person (3DGS .ply or .spz) standing still on the floor in front of the viewer, to test the DR effects on a
/// virtual person and on physical people with the same processing.
///
/// The headset never draws the splat. <see cref="QuestPassthroughCameraInput"/> renders it from each passthrough camera's capture pose and
/// lens (<see cref="RenderView"/>) and composites it into that camera's image before the pipeline. Segmentation, body parts, poses, faces,
/// depth and every effect then treat it like a person in the room, with the camera's latency and resolution. The DR patch mask counts its
/// pixels as changed (<see cref="CoverageFor"/>), so it is visible in the DR patches view, and the projection places its pixels at its
/// distance: the nearest splat centre at every vertex of the camera's ray grid (<see cref="SurfaceDistances"/>, .ply), or a vertical
/// cylinder around the person (<see cref="RayDistance"/>, .spz). The surface keeps the person still on the floor when the viewer moves:
/// the cylinder's front lies up to its radius in front of the body and feet, and that depth error moves the projected person against the
/// room with every change of viewpoint.
///
/// The person is placed <see cref="DistanceMeters"/> in front of the viewer, on the floor of the tracking space (floor-level tracking
/// origin), turned toward the viewer, when it is switched on or moved (<see cref="Place"/>). It is a child of the tracking space and
/// stays there while the viewer walks around it. Rendering uses aras-p/UnityGaussianSplatting (MIT), which needs Direct3D 12 or Vulkan;
/// its scene render entry point is internal, so it is called by reflection (checked by MIRAGE > Validate > Splat person checks).
///
/// Pair mode (<see cref="SetPair"/>, the preference study <see cref="PreferenceStudy"/>) shows two copies of the person side by side,
/// <see cref="PairSpacingMeters"/> apart and <see cref="PairDistanceMeters"/> in front of the viewer. For every rendered camera frame it
/// keeps the horizontal image position of each copy (<see cref="TryGetCopyPositions"/>), so that each detected person can be matched
/// to its copy. <see cref="Suppressed"/> hides the person without moving it (blank between trials).
/// </summary>
public class SplatPerson : MonoBehaviour
{
    public const string PrefKey = "MIRAGE.Splat";
    private const string SettingsSuffix = ".mirage.json";
    private const float Near = 0.05f, Far = 50f;
    // Splat centres for SurfaceDistances: enough for several per grid cell on the person, few enough for every camera frame
    private const int SurfacePointCount = 32768;
    private const float SurfaceMinOpacity = 0.5f;

    /// <summary>The splat person of the scene, or null (created by <see cref="QuestPassthroughCameraInput"/>)</summary>
    public static SplatPerson Active { get; private set; }

    [Tooltip("Splat file (.ply or .spz): a path relative to StreamingAssets or absolute, or a folder (relative to StreamingAssets or absolute) " +
             "whose first .ply/.spz by name is used. Settings of a file are read from '<file>" + SettingsSuffix + "' next to it.")]
    public string Source = "Splats";
    [Tooltip("Horizontal distance from the viewer to the person's feet when placed (m)")]
    public float DistanceMeters = 1.5f;
    [Tooltip("Scale of the file's axes. (1, -1, 1) turns the camera convention of most 3DGS captures (right-handed, y down) into Unity's " +
             "(left-handed, y up) without mirroring. Overridden by importScale in the settings file.")]
    public Vector3 ImportScale = new Vector3(1f, -1f, 1f);
    [Tooltip("Turn about the vertical axis after import (degrees) that brings the person's front to +z of this object, which faces the " +
             "viewer when placed. Overridden by frontYawDegrees in the settings file.")]
    public float FrontYawDegrees;
    [Tooltip("Splats lower than this above the scan's lowest splat are removed (.ply only): the floor captured with the person. The feet " +
             "then stand on the floor of the room. 0 keeps all splats. Overridden by floorCropMeters in the settings file.")]
    public float FloorCropMeters;
    [Tooltip("Shown when the scene starts if no choice is remembered (PlayerPrefs " + PrefKey + ")")]
    public bool DefaultVisible;
    [Tooltip("Frames whose splat coverage is kept for the DR patch mask; the pipeline publishes a frame some frames after it was taken")]
    public int CoverageHistory = 16;
    [Tooltip("Pair mode: distance between the centres of the two copies (m)")]
    public float PairSpacingMeters = 1.2f;
    [Tooltip("Pair mode: horizontal distance from the viewer to the pair (m); far enough to see both persons from head to feet")]
    public float PairDistanceMeters = 2.5f;

    /// <summary>Optional per-file settings, '&lt;file&gt;.mirage.json' next to the splat file</summary>
    [Serializable]
    private class FileSettings
    {
        public float frontYawDegrees;
        public Vector3 importScale = new Vector3(1f, -1f, 1f);
        public float floorCropMeters;
    }

    public bool Visible { get; private set; }
    public bool Placed { get; private set; }
    /// <summary>The placement on the floor (pair: the pair's centre); its +z faces the viewer. Null before the splat is set up.</summary>
    public Transform PlacementRoot => pose;
    public string Status { get; private set; } = "Off";
    /// <summary>Height and radius of the cylinder around the person (m), from the splat bounds</summary>
    public float HeightMeters { get; private set; }
    public float RadiusMeters { get; private set; }
    /// <summary>The splat file in use, or empty</summary>
    public string FilePath { get; private set; } = "";
    /// <summary>True when the splat is visible, placed and loaded, and the graphics API can render it</summary>
    public bool ReadyToRender => Visible && Placed && loaded && renderSystem != null && !Suppressed && (!PairMode || pairLoaded);
    /// <summary>Two copies side by side (<see cref="SetPair"/>)</summary>
    public bool PairMode { get; private set; }
    /// <summary>While true the person is not rendered and has no depth; its placement is kept</summary>
    public bool Suppressed { get; set; }
    /// <summary>The file is loaded (in pair mode both copies)</summary>
    public bool Loaded => loaded && (!PairMode || pairLoaded);
    /// <summary>Copies shown: 2 in pair mode, else 1</summary>
    public int Copies => PairMode ? 2 : 1;
    /// <summary>While true, pulling the trigger of a controller that points at the floor puts the person (the pair) there
    /// (<see cref="PlaceOnFloor"/>); the person keeps that spot until <see cref="ClearFloorPlacement"/></summary>
    public bool PlacingOnFloor { get; set; }
    /// <summary>True when the person stands on a floor point chosen with <see cref="PlaceOnFloor"/> instead of in front of the viewer</summary>
    public bool FloorPlaced => floorPoint.HasValue;
    [Tooltip("Farthest floor point (m, horizontal from the controller) that the placement ray accepts")]
    public float MaxPlacementMeters = 8f;

    private Vector3? floorPoint; // chosen floor point in tracking-space coordinates (y = 0)
    private readonly bool[] triggerWasDown = new bool[2];

    private GaussianSplatRenderer splat, pairSplat;
    private Transform pose;     // placement on the floor, child of the tracking space
    private Transform model;    // import transform of the file
    private Transform pairRoot, pairModel; // pair mode: the second copy (pose -> pairRoot -> pairModel), the first is moved by model's parent
    private Transform firstRoot;
    private bool loaded, pairLoaded, warnedOrigin;
    private float[] pairSurfacePoints; // both copies' centres in the coordinates of 'pose' (pair mode)
    // Horizontal image position (0 left .. 1 right) of each copy's centre, summed over the views rendered since the last StoreCoverage
    private readonly float[] viewU = new float[2];
    private int viewCount;
    private readonly Dictionary<long, Vector2> copyPositions = new Dictionary<long, Vector2>();
    private Vector2 latestCopyPositions = new Vector2(float.NaN, float.NaN);
    private Camera renderCamera;
    private CommandBuffer commands;
    private static object renderSystem;
    private static MethodInfo gather, sortAndRender;
    private static readonly int TexelSizeId = Shader.PropertyToID("_CameraTargetTexture_TexelSize");
    private readonly Dictionary<long, RenderTexture> coverage = new Dictionary<long, RenderTexture>();
    private readonly Queue<long> coverageOrder = new Queue<long>();
    private readonly Stack<RenderTexture> coveragePool = new Stack<RenderTexture>();
    private readonly object[] gatherArguments = new object[1];
    private readonly object[] renderArguments = new object[6];
    private float[] surfacePoints;  // splat centres in the coordinates of 'pose', x, y, z triplets; null for .spz
    private readonly float[] toCamera = new float[12];

    /// <summary>The scene's splat person, created on <paramref name="host"/>'s GameObject when there is none</summary>
    public static SplatPerson Ensure(GameObject host)
    {
        if (Active != null) return Active;
        var existing = FindAnyObjectByType<SplatPerson>();
        return existing != null ? existing : host.AddComponent<SplatPerson>();
    }

    private void OnEnable()
    {
        Active = this;
        commands = new CommandBuffer { name = "MIRAGE splat person" };
        SetVisible(PlayerPrefs.GetInt(PrefKey, DefaultVisible ? 1 : 0) == 1, false);
    }

    private void OnDisable()
    {
        if (Active == this) Active = null;
        commands?.Release();
        commands = null;
        foreach (var texture in coverage.Values) Release(texture);
        foreach (var texture in coveragePool) Release(texture);
        coverage.Clear();
        coverageOrder.Clear();
        coveragePool.Clear();
        if (pose != null) Discard(pose.gameObject);
        if (renderCamera != null) Discard(renderCamera.gameObject);
        pose = model = pairRoot = pairModel = firstRoot = null;
        splat = pairSplat = null;
        surfacePoints = pairSurfacePoints = null;
        loaded = pairLoaded = Placed = PairMode = false;
        copyPositions.Clear();
    }

    /// <summary>Shows or hides the person; showing places it in front of the viewer. The choice is remembered.</summary>
    public void SetVisible(bool visible, bool remember = true)
    {
        Visible = visible;
        if (remember) PlayerPrefs.SetInt(PrefKey, visible ? 1 : 0);
        Placed = false;
        if (!visible)
        {
            Status = "Off";
            return;
        }
        if (!SupportsGraphicsApi(out string problem))
        {
            Status = problem;
            Debug.LogWarning("[MIRAGE SPLAT] " + problem, this);
            return;
        }
        if (!BindRenderSystem(out problem))
        {
            Status = problem;
            Debug.LogError("[MIRAGE SPLAT] " + problem, this);
            return;
        }
        EnsureSplat();
    }

    /// <summary>
    /// Puts the person on the floor facing the viewer: at the floor point chosen with <see cref="PlaceOnFloor"/>, else
    /// <see cref="DistanceMeters"/> (pair: <see cref="PairDistanceMeters"/>) in front of the viewer
    /// </summary>
    public void Place()
    {
        var head = Camera.main;
        if (pose == null || head == null) return;
        var space = head.transform.parent;
        if (space != null && pose.parent != space) pose.SetParent(space, false);
        var forward = head.transform.forward;
        float x, z, yaw;
        if (floorPoint.HasValue)
        {
            var world = space != null ? space.TransformPoint(floorPoint.Value) : floorPoint.Value;
            x = world.x;
            z = world.z;
            yaw = SplatPlacement.FacingYaw(x, z, head.transform.position.x, head.transform.position.z);
        }
        else SplatPlacement.InFront(head.transform.position.x, head.transform.position.z, forward.x, forward.z,
                                    PairMode ? PairDistanceMeters : DistanceMeters, out x, out z, out yaw);
        // Floor-level tracking origin: the floor is the tracking space's y = 0
        float floor = space != null ? space.position.y : 0f;
        pose.SetPositionAndRotation(new Vector3(x, floor, z), Quaternion.Euler(0f, yaw, 0f));
        Placed = true;
        CheckTrackingOrigin();
    }

    /// <summary>
    /// Puts the person (the pair's centre) where <paramref name="ray"/> (world space) meets the floor, facing the viewer, and keeps that
    /// spot. False if the ray does not meet the floor within <see cref="MaxPlacementMeters"/>.
    /// </summary>
    public bool PlaceOnFloor(Ray ray)
    {
        var head = Camera.main;
        var space = head != null ? head.transform.parent : null;
        float floor = space != null ? space.position.y : 0f;
        if (!SplatPlacement.FloorHit(ray.origin.x, ray.origin.y, ray.origin.z, ray.direction.x, ray.direction.y, ray.direction.z, floor,
                                     MaxPlacementMeters, out float x, out float z)) return false;
        var world = new Vector3(x, floor, z);
        var local = space != null ? space.InverseTransformPoint(world) : world;
        floorPoint = new Vector3(local.x, 0f, local.z);
        Placed = false;
        if (loaded) Place();
        Debug.Log($"[MIRAGE SPLAT] Placed on the floor at ({local.x:0.00}, {local.z:0.00}) m in the tracking space", this);
        return true;
    }

    /// <summary>Back to the placement in front of the viewer</summary>
    public void ClearFloorPlacement()
    {
        floorPoint = null;
        Placed = false;
    }

    /// <summary>Placement mode: a trigger press (left or right controller) on the floor moves the person there</summary>
    private void UpdateFloorPlacement()
    {
        var hands = new[] { XRNode.LeftHand, XRNode.RightHand };
        for (int i = 0; i < hands.Length; i++)
        {
            bool down = XRControllerInput.Trigger(hands[i]);
            bool pressed = down && !triggerWasDown[i];
            triggerWasDown[i] = down;
            if (pressed && PlacingOnFloor && XRControllerInput.TryGetRay(hands[i], out var ray)) PlaceOnFloor(ray);
        }
    }

    private void Update()
    {
        UpdateFloorPlacement();
        if (!Visible || splat == null) return;
        if (splat.isLoading) { Status = "Loading " + Path.GetFileName(FilePath); return; }
        if (!string.IsNullOrEmpty(splat.loadError)) { Status = "Cannot load " + Path.GetFileName(FilePath) + ": " + splat.loadError; return; }
        if (!loaded && splat.splatCount > 0)
        {
            loaded = true;
            FitModel();
            LoadSurface();
            Debug.Log($"[MIRAGE SPLAT] {Path.GetFileName(FilePath)}: {splat.splatCount:N0} splats, {HeightMeters:0.00} m tall", this);
        }
        if (PairMode && pairSplat != null && !pairLoaded)
        {
            if (!string.IsNullOrEmpty(pairSplat.loadError)) { Status = "Cannot load the second copy: " + pairSplat.loadError; return; }
            if (pairSplat.isLoading || pairSplat.splatCount == 0 || !loaded) { Status = "Loading the second copy"; return; }
            pairModel.localPosition = model.localPosition;
            pairLoaded = true;
        }
        if (loaded && !Placed && Camera.main != null) Place();
        if (loaded && Placed)
            Status = PairMode
                ? $"Pair: {splat.splatCount:N0} splats each, {PairSpacingMeters:0.0} m apart, " + Where(PairDistanceMeters)
                : $"On: {splat.splatCount:N0} splats, {HeightMeters:0.00} m tall, " + Where(DistanceMeters);
        if (PlacingOnFloor) Status = "Placing: point a controller at the floor and pull the trigger. " + Status;
    }

    private string Where(float distance) => floorPoint.HasValue ? "on the chosen floor point" : $"{distance:0.0} m in front";

    /// <summary>
    /// Renders the person as seen by a camera at <paramref name="cameraPose"/> (world space, z forward) with the off-axis frustum
    /// <paramref name="tangents"/> (left, right, bottom, top) into <paramref name="target"/> (cleared first): premultiplied colour in the
    /// splat file's (sRGB) space and coverage in alpha, the layout GaussianComposite.shader reads. The target needs a depth buffer.
    /// </summary>
    public bool RenderView(Pose cameraPose, Vector4 tangents, RenderTexture target)
    {
        if (!ReadyToRender || target == null) return false;
        if (renderCamera == null)
        {
            // Only for the renderer's API (camera type checks); it never renders itself
            renderCamera = new GameObject("MIRAGE splat person view") { hideFlags = HideFlags.HideAndDontSave }.AddComponent<Camera>();
            renderCamera.enabled = false;
        }
        renderCamera.transform.SetPositionAndRotation(cameraPose.position, cameraPose.rotation);
        for (int copy = 0; copy < Copies; copy++)
        {
            var root = CopyRoot(copy);
            var centre = Quaternion.Inverse(cameraPose.rotation) * (root.position + root.up * (0.5f * HeightMeters) - cameraPose.position);
            // NaN (behind the camera) makes the frame's positions unusable (TryGetCopyPositions false)
            viewU[copy] += SplatPlacement.Project(centre.x, centre.y, centre.z, tangents.x, tangents.y, tangents.z, tangents.w, out float u, out _)
                ? u : float.NaN;
        }
        viewCount++;
        gatherArguments[0] = renderCamera;
        if (!(bool)gather.Invoke(renderSystem, gatherArguments)) return false;

        var projection = Matrix4x4.Frustum(tangents.x * Near, tangents.y * Near, tangents.z * Near, tangents.w * Near, Near, Far);
        var view = Matrix4x4.Scale(new Vector3(1f, 1f, -1f)) * Matrix4x4.TRS(cameraPose.position, cameraPose.rotation, Vector3.one).inverse;
        commands.Clear();
        commands.SetGlobalVector(TexelSizeId, Vector4.zero);
        commands.SetRenderTarget(target);
        commands.ClearRenderTarget(true, true, Color.clear);
        commands.SetViewport(new Rect(0, 0, target.width, target.height));
        renderArguments[0] = renderCamera;
        renderArguments[1] = commands;
        renderArguments[2] = (Matrix4x4?)GL.GetGPUProjectionMatrix(projection, true);
        renderArguments[3] = target.width;
        renderArguments[4] = target.height;
        renderArguments[5] = (Matrix4x4?)view;
        sortAndRender.Invoke(renderSystem, renderArguments);
        Graphics.ExecuteCommandBuffer(commands);
        return true;
    }

    /// <summary>
    /// Distance from <paramref name="cameraPose"/> to the person's surface at every vertex of a camera's ray grid
    /// (<see cref="SplatPlacement.GridDistances"/>; +infinity where the person is not), with the frustum <paramref name="tangents"/> of
    /// <see cref="RenderView"/>. False when there are no splat centres (.spz, or the file could not be read): use <see cref="RayDistance"/>.
    /// </summary>
    public bool SurfaceDistances(Pose cameraPose, Vector4 tangents, int columns, int rows, float[] distances)
    {
        var points = PairMode ? pairSurfacePoints : surfacePoints;
        if (!ReadyToRender || points == null || distances == null || distances.Length < (columns + 1) * (rows + 1)) return false;
        var m = Matrix4x4.TRS(cameraPose.position, cameraPose.rotation, Vector3.one).inverse * pose.localToWorldMatrix;
        for (int row = 0; row < 3; row++)
        for (int column = 0; column < 4; column++)
            toCamera[row * 4 + column] = m[row, column];
        SplatPlacement.GridDistances(points, toCamera, tangents.x, tangents.y, tangents.z, tangents.w, columns, rows, Near, distances);
        return true;
    }

    /// <summary>Distance along a world-space ray to the cylinder around the person, or +infinity</summary>
    public float RayDistance(Vector3 origin, Vector3 direction)
    {
        if (!ReadyToRender) return float.PositiveInfinity;
        var d = direction.normalized;
        float nearest = float.PositiveInfinity;
        for (int copy = 0; copy < Copies; copy++)
        {
            var feet = CopyRoot(copy).position;
            nearest = Mathf.Min(nearest, SplatPlacement.CylinderDistance(origin.x, origin.y, origin.z, d.x, d.y, d.z, feet.x, feet.y, feet.z,
                                                                         RadiusMeters, HeightMeters));
        }
        return nearest;
    }

    /// <summary>
    /// Pair mode: two copies <see cref="PairSpacingMeters"/> apart, placed <see cref="PairDistanceMeters"/> in front of the viewer (the
    /// second copy loads the same file). Off: one copy at <see cref="DistanceMeters"/>. Either way the person is placed again.
    /// </summary>
    public void SetPair(bool pair)
    {
        PairMode = pair;
        copyPositions.Clear();
        latestCopyPositions = new Vector2(float.NaN, float.NaN);
        if (pose == null) return;
        if (pair && pairRoot == null)
        {
            pairRoot = new GameObject("Copy 2").transform;
            pairRoot.SetParent(pose, false);
            pairModel = new GameObject("Splat (import transform)").transform;
            pairModel.SetParent(pairRoot, false);
            pairModel.localScale = model.localScale;
            pairModel.localRotation = model.localRotation;
            pairSplat = pairModel.gameObject.AddComponent<GaussianSplatRenderer>();
            pairSplat.m_SourcePath = splat.m_SourcePath;
            pairLoaded = false;
        }
        if (pairRoot != null) pairRoot.gameObject.SetActive(pair);
        // Copy 0 to the viewer's left: the pose's +z faces the viewer, so its +x points to the viewer's left
        float half = pair ? 0.5f * PairSpacingMeters : 0f;
        firstRoot.localPosition = new Vector3(half, 0f, 0f);
        if (pairRoot != null) pairRoot.localPosition = new Vector3(-half, 0f, 0f);
        BuildPairSurface();
        if (loaded) Place();
    }

    /// <summary>
    /// Horizontal image position (0 left edge .. 1 right edge of the camera image, the frame's x within each eye) of the centre of copy 0
    /// (x) and copy 1 (y, NaN without pair mode) in camera frame <paramref name="frameId"/>, averaged over the cameras rendered for it.
    /// Falls back to the latest frame when <paramref name="frameId"/> is not kept. False when nothing was rendered yet.
    /// </summary>
    public bool TryGetCopyPositions(long frameId, out Vector2 positions)
    {
        if (!copyPositions.TryGetValue(frameId, out positions)) positions = latestCopyPositions;
        return !float.IsNaN(positions.x);
    }

    private Transform CopyRoot(int copy) => copy == 0 ? firstRoot : pairRoot;

    /// <summary>Pair mode: the splat centres of both copies in the coordinates of 'pose', every second centre of each copy</summary>
    private void BuildPairSurface()
    {
        pairSurfacePoints = null;
        if (!PairMode || surfacePoints == null || firstRoot == null || pairRoot == null) return;
        int count = surfacePoints.Length / 3;
        int kept = (count + 1) / 2;
        var points = new float[2 * kept * 3];
        int o = 0;
        foreach (var root in new[] { firstRoot, pairRoot })
        {
            var offset = root.localPosition;
            for (int i = 0; i < count; i += 2)
            {
                points[o++] = surfacePoints[i * 3] + offset.x;
                points[o++] = surfacePoints[i * 3 + 1] + offset.y;
                points[o++] = surfacePoints[i * 3 + 2] + offset.z;
            }
        }
        pairSurfacePoints = points;
    }

    /// <summary>Keeps a copy of the splat coverage of the camera frame <paramref name="frameId"/> for the DR patch mask</summary>
    public void StoreCoverage(long frameId, RenderTexture source)
    {
        if (source == null) return;
        while (coverageOrder.Count >= Mathf.Max(1, CoverageHistory))
        {
            long oldest = coverageOrder.Dequeue();
            if (coverage.TryGetValue(oldest, out var old)) coveragePool.Push(old);
            coverage.Remove(oldest);
            copyPositions.Remove(oldest);
        }
        if (viewCount > 0)
        {
            latestCopyPositions = new Vector2(viewU[0] / viewCount, PairMode ? viewU[1] / viewCount : float.NaN);
            copyPositions[frameId] = latestCopyPositions;
        }
        viewU[0] = viewU[1] = 0f;
        viewCount = 0;
        var copy = coveragePool.Count > 0 ? coveragePool.Pop() : null;
        if (copy != null && (copy.width != source.width || copy.height != source.height || copy.format != source.format))
        {
            Release(copy);
            copy = null;
        }
        if (copy == null)
        {
            copy = new RenderTexture(source.width, source.height, 0, source.format, RenderTextureReadWrite.Linear) { name = "MIRAGE splat coverage" };
            copy.Create();
        }
        Graphics.CopyTexture(source, copy);
        if (coverage.TryGetValue(frameId, out var replaced)) coveragePool.Push(replaced);
        else coverageOrder.Enqueue(frameId);
        coverage[frameId] = copy;
    }

    /// <summary>Splat coverage (0..1, same layout as the camera frame) of frame <paramref name="frameId"/>, or null if it had none</summary>
    public Texture CoverageFor(long frameId) => Visible && coverage.TryGetValue(frameId, out var texture) ? texture : null;

    private void EnsureSplat()
    {
        if (splat != null)
        {
            if (loaded) Place();
            return;
        }
        FilePath = ResolveSource(Source, out string problem);
        if (FilePath == null)
        {
            Status = problem;
            Debug.LogWarning("[MIRAGE SPLAT] " + problem, this);
            return;
        }
        var settings = new FileSettings { frontYawDegrees = FrontYawDegrees, importScale = ImportScale, floorCropMeters = FloorCropMeters };
        string settingsPath = FilePath + SettingsSuffix;
        if (File.Exists(settingsPath))
        {
            try { JsonUtility.FromJsonOverwrite(File.ReadAllText(settingsPath), settings); }
            catch (Exception exception) { Debug.LogWarning("[MIRAGE SPLAT] Ignoring " + settingsPath + ": " + exception.Message, this); }
        }
        pose = new GameObject("MIRAGE splat person").transform;
        firstRoot = new GameObject("Copy 1").transform;
        firstRoot.SetParent(pose, false);
        model = new GameObject("Splat (import transform)").transform;
        model.SetParent(firstRoot, false);
        model.localScale = settings.importScale;
        model.localRotation = Quaternion.Euler(0f, settings.frontYawDegrees, 0f);
        splat = model.gameObject.AddComponent<GaussianSplatRenderer>();
        splat.m_SourcePath = LoadablePath(FilePath, settings); // loads in the renderer's Update
        Status = "Loading " + Path.GetFileName(FilePath);
        if (PairMode) SetPair(true);
    }

    /// <summary>
    /// <paramref name="file"/>, or for a .ply that has infinite opacity logits (the renderer rejects them) or a floor to crop, the prepared
    /// copy (<see cref="SplatPlyPrepare"/>) in the hidden folder '.mirage-cache' next to it. The copy is written again at every load, so it
    /// always follows the file and its settings.
    /// </summary>
    private string LoadablePath(string file, FileSettings settings)
    {
        if (!file.EndsWith(".ply", StringComparison.OrdinalIgnoreCase))
        {
            if (settings.floorCropMeters > 0f) Debug.LogWarning("[MIRAGE SPLAT] floorCropMeters applies to .ply files only", this);
            return file;
        }
        string copy = Path.Combine(Path.GetDirectoryName(file), ".mirage-cache", Path.GetFileName(file));
        try
        {
            var result = SplatPlyPrepare.Prepare(file, copy, settings.importScale.y < 0f ? -1 : 1, settings.floorCropMeters);
            if (result.Problem != null) Debug.LogWarning($"[MIRAGE SPLAT] {Path.GetFileName(file)} loaded unchanged: {result.Problem}", this);
            if (!result.Written)
            {
                if (File.Exists(copy)) File.Delete(copy);
                return file;
            }
            Debug.Log($"[MIRAGE SPLAT] {Path.GetFileName(file)}: {result.InfiniteOpacity:N0} infinite opacity logits set to opacity 1, " +
                      $"{result.Cropped:N0} of {result.Count:N0} splats below the floor crop ({settings.floorCropMeters:0.000} m) removed", this);
            return copy;
        }
        catch (Exception exception)
        {
            Debug.LogWarning($"[MIRAGE SPLAT] Could not prepare {Path.GetFileName(file)}, loading it unchanged: {exception.Message}", this);
            return file;
        }
    }

    /// <summary>Moves the model so that the bottom centre of its bounds (after the import transform) is at the placement point</summary>
    private void FitModel()
    {
        var bounds = splat.localBounds;
        var import = Matrix4x4.TRS(Vector3.zero, model.localRotation, model.localScale);
        Vector3 min = Vector3.positiveInfinity, max = Vector3.negativeInfinity;
        for (int i = 0; i < 8; i++)
        {
            var corner = bounds.center + Vector3.Scale(bounds.extents, new Vector3((i & 1) == 0 ? -1 : 1, (i & 2) == 0 ? -1 : 1, (i & 4) == 0 ? -1 : 1));
            var p = import.MultiplyPoint3x4(corner);
            min = Vector3.Min(min, p);
            max = Vector3.Max(max, p);
        }
        model.localPosition = -new Vector3((min.x + max.x) * 0.5f, min.y, (min.z + max.z) * 0.5f);
        HeightMeters = max.y - min.y;
        RadiusMeters = 0.5f * Mathf.Max(max.x - min.x, max.z - min.z);
    }

    /// <summary>Reads the splat centres of the loaded .ply into the coordinates of the first copy (<see cref="pose"/> without the pair
    /// offset; after <see cref="FitModel"/>)</summary>
    private void LoadSurface()
    {
        surfacePoints = null;
        string path = splat.m_SourcePath;
        if (string.IsNullOrEmpty(path) || !path.EndsWith(".ply", StringComparison.OrdinalIgnoreCase))
        {
            Debug.Log("[MIRAGE SPLAT] Not a .ply: the projection uses the cylinder around the person as its distance", this);
            return;
        }
        try
        {
            var points = SplatPlyPrepare.SamplePositions(path, SurfacePointCount, SurfaceMinOpacity, out string problem);
            if (points == null || points.Length == 0)
            {
                Debug.LogWarning("[MIRAGE SPLAT] No splat centres for the projection distance (" + (problem ?? "no opaque splats") +
                                 "); using the cylinder around the person", this);
                return;
            }
            var local = Matrix4x4.TRS(model.localPosition, model.localRotation, model.localScale);
            for (int i = 0; i + 2 < points.Length; i += 3)
            {
                var p = local.MultiplyPoint3x4(new Vector3(points[i], points[i + 1], points[i + 2]));
                points[i] = p.x;
                points[i + 1] = p.y;
                points[i + 2] = p.z;
            }
            surfacePoints = points;
            BuildPairSurface();
        }
        catch (Exception exception)
        {
            Debug.LogWarning("[MIRAGE SPLAT] Could not read splat centres (" + exception.Message + "); using the cylinder around the person", this);
        }
    }

    /// <summary>The splat file for <paramref name="source"/> (file or folder, relative to StreamingAssets or absolute), or null</summary>
    public static string ResolveSource(string source, out string problem)
    {
        problem = null;
        if (string.IsNullOrWhiteSpace(source)) { problem = "No splat file set (SplatPerson.Source)"; return null; }
        string path = Path.IsPathRooted(source) ? source : Path.Combine(Application.streamingAssetsPath, source);
        if (File.Exists(path)) return Path.GetFullPath(path);
        if (Directory.Exists(path))
        {
            var file = Directory.GetFiles(path).Where(f => f.EndsWith(".ply", StringComparison.OrdinalIgnoreCase) ||
                                                           f.EndsWith(".spz", StringComparison.OrdinalIgnoreCase))
                                               .OrderBy(f => f, StringComparer.OrdinalIgnoreCase).FirstOrDefault();
            if (file != null) return Path.GetFullPath(file);
        }
        problem = "No .ply or .spz splat at " + path;
        return null;
    }

    private static bool SupportsGraphicsApi(out string problem)
    {
        var api = SystemInfo.graphicsDeviceType;
        bool supported = api == GraphicsDeviceType.Direct3D12 || api == GraphicsDeviceType.Vulkan || api == GraphicsDeviceType.Metal;
        problem = supported ? null : $"Splat needs Direct3D 12 or Vulkan (running {api}); see README, Gaussian splat person";
        return supported;
    }

    /// <summary>Finds the renderer's internal render system (GaussianSplatRenderSystem, v2.0.0) by reflection</summary>
    public static bool BindRenderSystem(out string problem)
    {
        problem = null;
        if (renderSystem != null) return true;
        var type = typeof(GaussianSplatRenderer).Assembly.GetType("GaussianSplatting.Runtime.GaussianSplatRenderSystem");
        var instance = type?.GetProperty("instance", BindingFlags.Public | BindingFlags.Static);
        gather = type?.GetMethod("GatherSplatsForCamera", BindingFlags.Public | BindingFlags.Instance, null, new[] { typeof(Camera) }, null);
        sortAndRender = type?.GetMethod("SortAndRenderSplats", BindingFlags.Public | BindingFlags.Instance, null,
            new[] { typeof(Camera), typeof(CommandBuffer), typeof(Matrix4x4?), typeof(int), typeof(int), typeof(Matrix4x4?) }, null);
        if (instance == null || gather == null || sortAndRender == null)
        {
            problem = "The Gaussian splatting package has no GaussianSplatRenderSystem.instance/GatherSplatsForCamera/SortAndRenderSplats " +
                      "(written for org.nesnausk.gaussian-splatting 2.0.0); the splat cannot be rendered into the camera images";
            return false;
        }
        renderSystem = instance.GetValue(null);
        return renderSystem != null;
    }

    private void CheckTrackingOrigin()
    {
        if (warnedOrigin) return;
        var subsystems = new List<XRInputSubsystem>();
        SubsystemManager.GetSubsystems(subsystems);
        var input = subsystems.FirstOrDefault(s => s.running);
        if (input == null || input.GetTrackingOriginMode() == TrackingOriginModeFlags.Floor) return;
        warnedOrigin = true;
        Debug.LogWarning($"[MIRAGE SPLAT] The tracking origin is {input.GetTrackingOriginMode()}, not Floor (OVRManager Tracking Origin " +
                         "Type: Floor Level); the splat person is placed at the tracking space's y = 0 and may float or sink.", this);
    }

    private static void Release(RenderTexture texture)
    {
        if (texture == null) return;
        texture.Release();
        Discard(texture);
    }

    /// <summary>Destroy in Play mode, DestroyImmediate in edit mode (validation)</summary>
    private static void Discard(UnityEngine.Object target)
    {
        if (target == null) return;
        if (Application.isPlaying) Destroy(target);
        else DestroyImmediate(target);
    }
}
