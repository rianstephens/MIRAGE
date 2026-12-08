using System;
using System.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

public enum MirageResolutionProfile { Low, Medium, High, Ultra, Custom }

/// <summary>
/// Resolution profile of the whole image chain, so MIRAGE can trade sharpness for speed on the computer it runs on:
///  - Camera: resolution requested from the headset camera (Quest Passthrough Camera API)
///  - Image: resolution the pipeline processes and displays (camera input, image effects; the output texture holds it at the
///    aspect ratio of the output canvas, see <see cref="ReplaceOutputTexture"/>)
///  - Mask: resolution of the segmentation, body part, bone and depth maps (sharpness of DR edges; the most GPU-costly part)
/// The model input sizes (YOLO, depth, MI-GAN, SCHP, pose) do not change: they are fixed by the ONNX exports or the scene.
/// The image has the aspect ratio of the camera, so the whole camera view is used (no crop).
///
/// Stereo (<see cref="RequestStereo"/>, Mono/Stereo in the headset options): both Quest cameras run and their images are stacked in
/// one frame (<see cref="StereoLayout"/>), so the image and mask heights are doubled; each eye keeps the profile's size.
///
/// Applied in Awake before any model prepares its buffers (execution order -10000), so a change needs a scene (re)load:
/// <see cref="Request"/> and <see cref="RequestStereo"/> store the choice and reload the scene. The last choice is remembered (PlayerPrefs).
/// </summary>
[DefaultExecutionOrder(-10000)]
public class MirageResolution : MonoBehaviour
{
    public const string PreferenceKey = "MIRAGE.ResolutionProfile";
    public const string StereoKey = "MIRAGE.Stereo";

    [Serializable]
    public struct Spec
    {
        public Vector2Int Camera;
        public Vector2Int Image;
        public Vector2Int Mask;
    }

    [Tooltip("Profile used when no choice was saved (or Remember Choice is off). Low: laptops and older GPUs, Medium: default, " +
             "High: sharper DR edges, Ultra: 1728x1728 camera and fine masks for top GPUs (Quest Horizon OS v209+ for 1728x1728).")]
    public MirageResolutionProfile Profile = MirageResolutionProfile.Medium;

    [Tooltip("Use the profile and the Mono/Stereo choice last made in the headset UI")]
    public bool RememberChoice = true;

    [Tooltip("Stereo when no choice was saved: both Quest cameras, one per eye (twice the image and per-person work). Needs a " +
             "QuestPassthroughCameraInput in the scene; other inputs always run mono.")]
    public bool DefaultStereo;

    [Tooltip("Used by the Custom profile")]
    public Spec Custom = new Spec
    {
        Camera = new Vector2Int(1280, 960), Image = new Vector2Int(1280, 960), Mask = new Vector2Int(640, 480)
    };

    public static MirageResolution Active { get; private set; }
    public Spec Current { get; private set; }
    /// <summary>Both headset cameras run, one per eye, stacked in one frame (<see cref="StereoLayout"/>)</summary>
    public bool Stereo { get; private set; }
    /// <summary>The scene has an enabled Quest camera input, which stereo needs</summary>
    public bool HasQuestCamera { get; private set; }

    private RenderTexture output;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStaticState() { Active = null; }

    /// <summary>Camera / image / mask of a profile (all prepared and run with YOLO26s-seg on a test image)</summary>
    public Spec Get(MirageResolutionProfile profile)
    {
        Spec S(int cw, int ch, int iw, int ih, int mw, int mh) => new Spec
        {
            Camera = new Vector2Int(cw, ch), Image = new Vector2Int(iw, ih), Mask = new Vector2Int(mw, mh)
        };
        switch (profile)
        {
            case MirageResolutionProfile.Low: return S(640, 480, 640, 480, 320, 240);
            case MirageResolutionProfile.Medium: return S(1280, 960, 1280, 960, 640, 480);
            case MirageResolutionProfile.High: return S(1280, 960, 1280, 960, 960, 720);
            case MirageResolutionProfile.Ultra: return S(1728, 1728, 1728, 1728, 1152, 1152);
            default: return Custom;
        }
    }

    /// <summary>Sizes for both eyes stacked in one frame: the camera size per camera, image and mask twice as high</summary>
    public static Spec StereoSpec(Spec spec) => new Spec
    {
        Camera = spec.Camera,
        Image = new Vector2Int(spec.Image.x, StereoLayout.FrameHeight(spec.Image.y, true)),
        Mask = new Vector2Int(spec.Mask.x, StereoLayout.FrameHeight(spec.Mask.y, true))
    };

    public static string Describe(Spec spec) =>
        $"camera {spec.Camera.x}x{spec.Camera.y}, image {spec.Image.x}x{spec.Image.y}, mask {spec.Mask.x}x{spec.Mask.y}";

    private void Awake()
    {
        if (!enabled) return; // Awake also runs for a disabled component; disabled = keep the sizes set in the scene
        Active = this;
        if (RememberChoice && Enum.TryParse(PlayerPrefs.GetString(PreferenceKey, ""), out MirageResolutionProfile saved)) Profile = saved;
        HasQuestCamera = FindObjectsByType<QuestPassthroughCameraInput>(FindObjectsInactive.Exclude, FindObjectsSortMode.None).Any(q => q.enabled);
        bool wanted = RememberChoice && PlayerPrefs.HasKey(StereoKey) ? PlayerPrefs.GetInt(StereoKey) == 1 : DefaultStereo;
        Stereo = wanted && HasQuestCamera;
        Current = Stereo ? StereoSpec(Get(Profile)) : Get(Profile);
        Apply(Current);
        Debug.Log("[MIRAGE RESOLUTION] " + Profile + (Stereo ? " stereo" : "") + ": " + Describe(Current) +
                  (wanted && !HasQuestCamera ? " (stereo needs a QuestPassthroughCameraInput; mono)" : ""), this);
    }

    private void Apply(Spec spec)
    {
        foreach (var quest in FindObjectsByType<QuestPassthroughCameraInput>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            quest.RequestedResolution = spec.Camera;
            quest.CropToPipelineAspect = true; // no-op when the camera delivers the requested aspect, crops if it picks another size
        }
        foreach (var input in FindObjectsByType<CameraInput>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            input.RequestedWidth = spec.Camera.x;
            input.RequestedHeight = spec.Camera.y;
        }
        foreach (var runner in FindObjectsByType<ModelRunner>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            if (runner.IsPrepared)
            {
                Debug.LogWarning("[MIRAGE RESOLUTION] " + runner.name + " was prepared before the resolution profile; it keeps its size.", runner);
                continue;
            }
            if (runner is YOLOSegmentationRunner yolo)
            {
                yolo.ImageWidth = spec.Image.x; yolo.ImageHeight = spec.Image.y;
                yolo.OutputWidth = spec.Mask.x; yolo.OutputHeight = spec.Mask.y;
                yolo.ClipPadding = true; // the letterbox padding is cut off the masks for any image aspect
            }
            else if (runner is DepthEstimationRunner depth)
            {
                // The depth map must have the size of the masks (Pipeline checks it); the model input keeps its scene size
                depth.ImageWidth = spec.Image.x; depth.ImageHeight = spec.Image.y;
                depth.OutputWidth = spec.Mask.x; depth.OutputHeight = spec.Mask.y;
            }
            // Body parts and pose copy their sizes from YOLO when they prepare; MI-GAN works on crops of the frame
        }
        ReplaceOutputTexture(spec.Image);
    }

    /// <summary>
    /// The projected output texture gets the image resolution (a runtime copy; the asset is not changed).
    /// It keeps the aspect ratio of the asset: the output canvas (Output prefab) is laid out for that aspect with a fixed-size
    /// container, so a texture with the camera aspect showed the image in only part of it (bottom 75% for 4:3, 56% for 1:1).
    /// The projection surface maps the whole texture onto the camera field of view and aspect, so the image is shown undistorted.
    /// </summary>
    private void ReplaceOutputTexture(Vector2Int imageSize)
    {
        foreach (var surface in FindObjectsByType<VideoProjectionSurface>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            var asset = surface.RenderTexture;
            if (asset == null) continue;
            var size = OutputSize(imageSize, asset.width / (float)asset.height);
            if (asset.width == size.x && asset.height == size.y) continue;
            if (output == null) output = CreateOutputTexture(size, asset);
            foreach (var camera in FindObjectsByType<Camera>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                if (camera.targetTexture == asset) camera.targetTexture = output;
            foreach (var image in FindObjectsByType<RawImage>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                if (image.texture == asset) image.texture = output;
            surface.SetRenderTexture(output);
        }
    }

    /// <summary>
    /// Output texture with mipmaps and trilinear filtering. The texture can hold more texels per degree than the eye buffer
    /// (e.g. Ultra is stretched to 3072 px wide); bilinear sampling without mipmaps then skips texels and fine detail shimmers
    /// with head motion. The mipmaps are regenerated after each render of the output camera.
    /// </summary>
    public static RenderTexture CreateOutputTexture(Vector2Int size, RenderTexture asset)
    {
        var texture = new RenderTexture(size.x, size.y, asset.depth, asset.format)
        {
            name = "MIRAGE output " + size.x + "x" + size.y,
            useMipMap = true,
            autoGenerateMips = true,
            filterMode = FilterMode.Trilinear
        };
        texture.Create();
        return texture;
    }

    /// <summary>Smallest size with the given aspect ratio that holds the image in both axes, so no image detail is lost</summary>
    public static Vector2Int OutputSize(Vector2Int image, float aspect)
    {
        if (image.x <= 0 || image.y <= 0 || !(aspect > 0f)) return image;
        return image.x / (float)image.y < aspect
            ? new Vector2Int(Mathf.RoundToInt(image.y * aspect), image.y)
            : new Vector2Int(image.x, Mathf.RoundToInt(image.x / aspect));
    }

    /// <summary>Stores the profile and reloads the scene so every model starts with the new sizes</summary>
    public static void Request(MirageResolutionProfile profile)
    {
        PlayerPrefs.SetString(PreferenceKey, profile.ToString());
        PlayerPrefs.Save();
        ReloadScene();
    }

    /// <summary>Stores the Mono/Stereo choice and reloads the scene, so cameras and models start with the matching sizes</summary>
    public static void RequestStereo(bool stereo)
    {
        PlayerPrefs.SetInt(StereoKey, stereo ? 1 : 0);
        PlayerPrefs.Save();
        ReloadScene();
    }

    private static void ReloadScene()
    {
        var scene = SceneManager.GetActiveScene();
#if UNITY_EDITOR
        UnityEditor.SceneManagement.EditorSceneManager.LoadSceneInPlayMode(scene.path, new LoadSceneParameters(LoadSceneMode.Single));
#else
        SceneManager.LoadScene(scene.buildIndex);
#endif
    }

    private void OnDestroy()
    {
        if (Active == this) Active = null;
        if (output != null)
        {
            output.Release();
            Destroy(output);
        }
    }
}
