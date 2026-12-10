using System;
using System.Linq;
using UnityEngine;
using UnityEngine.Serialization;
using UnityEngine.Assemblies;

/// <summary>What the headset shows besides the DR video (<see cref="HeadsetView"/>)</summary>
public enum HeadsetViewMode
{
    /// <summary>The whole DR video on black</summary>
    Black = 0,
    /// <summary>The whole DR video, the headset's passthrough around it</summary>
    Passthrough = 1,
    /// <summary>The headset's passthrough everywhere; the DR video only where the DR changed the image (plus a margin)</summary>
    Patches = 2,
}

/// <summary>
/// What the headset shows (VR scene), switchable at runtime and remembered:
///  - Black: the eye buffer is opaque black around the projection. Works over Meta Horizon Link together with the
///    Passthrough Camera API.
///  - Passthrough: Meta's passthrough is composited behind the app (OVRPassthroughLayer underlay, camera background alpha 0).
///  - Patches: as Passthrough, but the DR video only covers the passthrough where the DR changed the camera image, widened by a
///    margin and a fade (<see cref="PassthroughPatchMask"/> on each <see cref="VideoProjectionSurface"/>). Everything else is the headset's
///    own passthrough (sharper, no pipeline latency). The patches are the camera image of the published frame, placed at its
///    capture pose: they lag the passthrough by the pipeline latency, and colour and exposure can differ from the passthrough.
/// Over Link the Passthrough Camera API may deliver no (black) images while passthrough is shown; the camera thumbnail in the
/// settings (<see cref="ResolutionPanel"/>) shows whether the camera still delivers images. Without an OVRPassthroughLayer every
/// mode shows the whole video on black. The Meta SDK type is resolved by name, so the project compiles without it.
/// </summary>
public class HeadsetView : MonoBehaviour
{
    public const string ViewKey = "MIRAGE.HeadsetView";
    public const string LegacyPassthroughKey = "MIRAGE.PassthroughAround";
    // Round margin measured from the changed pixels (until 2026-12 a square widening, key MIRAGE.PatchMarginDegrees)
    public const string MarginKey = "MIRAGE.PatchMarginRoundDegrees";
    public const string FeatherKey = "MIRAGE.PatchFeatherDegrees";
    public const float MaxMarginDegrees = 15f;
    public const float MaxFeatherDegrees = 10f;

    [Tooltip("Black: whole DR video on black. Passthrough: whole DR video, passthrough around it. " +
             "Patches: passthrough everywhere, DR video only where the DR changed the image. Passthrough needs an OVRPassthroughLayer.")]
    [FormerlySerializedAs("PassthroughAround")]
    public HeadsetViewMode Mode;

    [Tooltip("Patches: fully covered margin around changed pixels (degrees); 0 = the patch is the changed pixels. To hide moving " +
             "people completely it has to cover how far they move during the pipeline latency, e.g. 1 m/s at 2 m distance and " +
             "150 ms latency = 4.3 degrees.")]
    [Range(0f, MaxMarginDegrees)] public float PatchMarginDegrees = 0.5f;

    [Tooltip("Patches: width of the fade from the DR patch to the passthrough beyond the margin (degrees); 0 = hard edge")]
    [Range(0f, MaxFeatherDegrees)] public float PatchFeatherDegrees = 0.5f;

    [Tooltip("Patches: largest colour difference (0..1 per channel) between DR output and camera image that counts as unchanged")]
    [Range(0.001f, 0.25f)] public float PatchThreshold = 0.01f;

    [Tooltip("Use the view and margin last chosen in the headset UI")]
    public bool RememberChoice = true;

    public static HeadsetView Active { get; private set; }
    public bool HasPassthroughLayer => layer != null;
    /// <summary>The mode shown: <see cref="Mode"/>, or Black without a passthrough layer</summary>
    public HeadsetViewMode EffectiveMode => Effective(Mode, layer != null);

    private const string LogSection = "headsetView";
    private Behaviour layer;
    private Func<object> logSection;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStaticState() { Active = null; }

    /// <summary>The mode that can be shown: every mode needs the passthrough layer except Black</summary>
    public static HeadsetViewMode Effective(HeadsetViewMode mode, bool hasPassthroughLayer) =>
        hasPassthroughLayer && Enum.IsDefined(typeof(HeadsetViewMode), mode) ? mode : HeadsetViewMode.Black;

    private void Start()
    {
        Active = this;
        if (RememberChoice) Load();
        var type = CurrentAssemblies.GetLoadedAssemblies().Select(a => a.GetType("OVRPassthroughLayer", false)).FirstOrDefault(t => t != null);
        if (type != null) layer = FindAnyObjectByType(type, FindObjectsInactive.Include) as Behaviour;
        // Surfaces created later (the right eye's surface in stereo) copy the mask component and call ConfigureMask
        foreach (var surface in FindObjectsByType<VideoProjectionSurface>(FindObjectsInactive.Include))
            if (!surface.TryGetComponent(out PassthroughPatchMask _)) surface.gameObject.AddComponent<PassthroughPatchMask>();
        logSection = () => new
        {
            mode = EffectiveMode.ToString(),
            chosenMode = Mode.ToString(),
            passthroughLayer = HasPassthroughLayer,
            patchMarginDegrees = PatchMarginDegrees,
            patchFeatherDegrees = PatchFeatherDegrees,
            patchThreshold = PatchThreshold,
            patchSurfaces = PassthroughPatchMask.All.Count,
            stereo = MirageResolution.Active != null && MirageResolution.Active.Stereo,
        };
        StudyManager.ExtraSettings[LogSection] = logSection;
        Apply();
    }

    private void Load()
    {
        if (PlayerPrefs.HasKey(ViewKey)) Mode = (HeadsetViewMode)PlayerPrefs.GetInt(ViewKey);
        else if (PlayerPrefs.HasKey(LegacyPassthroughKey)) Mode = PlayerPrefs.GetInt(LegacyPassthroughKey) == 1 ? HeadsetViewMode.Passthrough : HeadsetViewMode.Black;
        if (!Enum.IsDefined(typeof(HeadsetViewMode), Mode)) Mode = HeadsetViewMode.Black;
        if (PlayerPrefs.HasKey(MarginKey)) PatchMarginDegrees = Mathf.Clamp(PlayerPrefs.GetFloat(MarginKey), 0f, MaxMarginDegrees);
        if (PlayerPrefs.HasKey(FeatherKey)) PatchFeatherDegrees = Mathf.Clamp(PlayerPrefs.GetFloat(FeatherKey), 0f, MaxFeatherDegrees);
    }

    public void SetMode(HeadsetViewMode mode)
    {
        Mode = Enum.IsDefined(typeof(HeadsetViewMode), mode) ? mode : HeadsetViewMode.Black;
        PlayerPrefs.SetInt(ViewKey, (int)Mode);
        PlayerPrefs.Save();
        Apply();
    }

    public void SetPatchMargin(float degrees)
    {
        PatchMarginDegrees = Mathf.Clamp(degrees, 0f, MaxMarginDegrees);
        PlayerPrefs.SetFloat(MarginKey, PatchMarginDegrees);
        PlayerPrefs.Save();
        Apply();
    }

    public void SetPatchFeather(float degrees)
    {
        PatchFeatherDegrees = Mathf.Clamp(degrees, 0f, MaxFeatherDegrees);
        PlayerPrefs.SetFloat(FeatherKey, PatchFeatherDegrees);
        PlayerPrefs.Save();
        Apply();
    }

    private void OnValidate()
    {
        if (Application.isPlaying && Active == this) Apply();
    }

    private void Apply()
    {
        var mode = EffectiveMode;
        bool passthrough = mode != HeadsetViewMode.Black;
        if (layer != null) layer.enabled = passthrough;
        var camera = Camera.main;
        if (camera != null)
        {
            // Passthrough shows where the eye buffer is transparent (underlay)
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0f, 0f, 0f, passthrough ? 0f : 1f);
        }
        foreach (var mask in PassthroughPatchMask.All) ConfigureMask(mask);
        Debug.Log("[MIRAGE VIEW] " + Describe(mode) + (Mode != mode ? " (" + Mode + " needs an OVRPassthroughLayer in the scene)" : ""), this);
    }

    /// <summary>Gives <paramref name="mask"/> the current patch settings and enables it in the Patches view</summary>
    public void ConfigureMask(PassthroughPatchMask mask)
    {
        if (mask == null) return;
        mask.MarginDegrees = PatchMarginDegrees;
        mask.FeatherDegrees = PatchFeatherDegrees;
        mask.Threshold = PatchThreshold;
        mask.enabled = EffectiveMode == HeadsetViewMode.Patches;
    }

    private string Describe(HeadsetViewMode mode)
    {
        switch (mode)
        {
            case HeadsetViewMode.Passthrough: return "DR video with passthrough around it";
            case HeadsetViewMode.Patches: return "Passthrough with DR patches (margin " + PatchMarginDegrees.ToString("0.00") + " deg, fade " +
                                                 PatchFeatherDegrees.ToString("0.00") + " deg, " + PassthroughPatchMask.All.Count + " surface(s))";
            default: return "DR video on black";
        }
    }

    private void OnDestroy()
    {
        if (Active == this) Active = null;
        if (logSection != null && StudyManager.ExtraSettings.TryGetValue(LogSection, out var registered) && registered == logSection)
            StudyManager.ExtraSettings.Remove(LogSection);
    }
}
