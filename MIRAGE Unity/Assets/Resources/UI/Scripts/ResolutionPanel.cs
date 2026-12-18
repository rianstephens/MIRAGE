using TMPro;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Headset options below the settings panel (built in code):
///  - Resolution: Low / Medium / High / Ultra (<see cref="MirageResolution"/>) with the measured frame rate and latency.
///    Choosing a profile applies the current DR settings (they are kept) and reloads the scene with the new sizes.
///  - View: the DR video on black, the DR video with passthrough around it, or passthrough with only the DR patches
///    (<see cref="HeadsetView"/>), switched immediately; the patch margin and fade in degrees.
///  - Eyes: Mono (one camera, both eyes see its image) or Stereo (both cameras, one image per eye, twice the image and per-person work;
///    <see cref="MirageResolution.RequestStereo"/>). Like the resolution, the choice reloads the scene and keeps the DR settings.
///  - Splat: Off / On / Move here for the Gaussian splat person (<see cref="SplatPerson"/>), a virtual person on the floor in front of
///    the viewer that goes through the same pipeline as physical people; switched immediately, with its status on the left. Move here puts it
///    in front of the viewer; Floor switches the placement mode, in which a controller trigger on the floor puts the person (pair) there.
///  - DR: Random applies a random allocation of the person DR space without outlines (<see cref="RandomDr"/>, each parameter applied with probability
///    <see cref="RandomDrProbability"/>, levels uniform), Reset removes all effect cards; the seed and the number of applied parameters on the left.
///  - Preference BO: Start / Stop of the preference study (<see cref="PreferenceStudy"/>: two splat persons with different DR, the
///    participant chooses with X or A), with its trial and the persons matched to each option on the left.
///  - A live thumbnail of the raw headset camera image and the camera status, to see whether the camera delivers images
///    (e.g. after switching to passthrough over Link).
/// The box is as wide as the settings panel and has two columns. On the PC screen it shrinks (down to <see cref="MinScale"/>)
/// to fit the space below the panel, and moves up over the panel's bottom edge when even that does not fit (<see cref="Fit"/>).
/// </summary>
public class ResolutionPanel : MonoBehaviour
{
    private const float Height = 119f, Thumbnail = 44f, Gap = 4f;
    /// <summary>Share of the width for the left column (resolution, patch margin and fade); the right one has view and settings</summary>
    private const float Split = 0.45f;
    /// <summary>Smallest scale of the box on the PC screen before it moves up over the settings panel</summary>
    public const float MinScale = 0.5f;
    private const float StepDegrees = 0.25f;
    private static readonly Color ActiveColor = new Color(1f, 0.6f, 0.1f, 1f);
    private static readonly Color IdleColor = new Color(0.2f, 0.2f, 0.24f, 1f);

    /// <summary>Probability that the Random button applies each DR parameter</summary>
    [Range(0f, 1f)] public float RandomDrProbability = RandomDr.DefaultProbability;

    private TMP_Text status, cameraStatus, marginLabel, featherLabel, splatLabel, drLabel, boLabel;
    private RawImage cameraImage;
    private readonly Image[] resolutionButtons = new Image[4];
    private readonly Image[] viewButtons = new Image[3];
    private Image screenButton, headsetButton, monoButton, stereoButton, splatOffButton, splatOnButton, splatFloorButton;
    private RectTransform box;
    private Canvas canvas;
    private readonly Vector3[] panelCorners = new Vector3[4];
    private Pipeline pipeline;
    private QuestPassthroughCameraInput quest;
    private long lastFrames;
    private float lastTime;
    private float fps;
    // Shown instead of the live status for a few seconds (Update rewrites the status every frame)
    private string notice;
    private float noticeUntil;
    private const float NoticeSeconds = 6f;

    private void Start()
    {
        pipeline = FindAnyObjectByType<Pipeline>();
        quest = FindAnyObjectByType<QuestPassthroughCameraInput>();

        // As wide as the settings panel, hanging below it
        var root = Rect("Headset options", transform, new Vector2(0f, 0f), new Vector2(1f, 0f), new Vector2(0f, Height));
        root.pivot = new Vector2(0.5f, 1f);
        root.anchoredPosition = new Vector2(0f, -Gap);
        root.gameObject.AddComponent<Image>().color = new Color(0.1f, 0.1f, 0.12f, 0.92f);
        box = root;
        canvas = GetComponentInParent<Canvas>(true);

        float left = 4f, right = Thumbnail + 8f, inner = 2f;
        status = Text("Status", root, new Vector2(left, -2f), new Vector2(-right, 14f));
        var resolutionRow = Row("Resolution", root, -17f, 0f, Split, left, inner);
        for (int i = 0; i < resolutionButtons.Length; i++)
        {
            var profile = (MirageResolutionProfile)i;
            resolutionButtons[i] = AddButton(resolutionRow, profile.ToString(), () => ChooseResolution(profile));
        }
        var viewRow = Row("View", root, -17f, Split, 1f, inner, right);
        AddLabel(viewRow, "View:");
        viewButtons[(int)HeadsetViewMode.Black] = AddButton(viewRow, "Black", () => ChooseView(HeadsetViewMode.Black));
        viewButtons[(int)HeadsetViewMode.Passthrough] = AddButton(viewRow, "Passthrough", () => ChooseView(HeadsetViewMode.Passthrough));
        viewButtons[(int)HeadsetViewMode.Patches] = AddButton(viewRow, "DR patches", () => ChooseView(HeadsetViewMode.Patches));
        var marginRow = Row("Patch margin", root, -34f, 0f, Split, left, inner);
        marginLabel = AddLabel(marginRow, "");
        AddButton(marginRow, "-", () => ChangeMargin(-StepDegrees));
        AddButton(marginRow, "+", () => ChangeMargin(StepDegrees));
        var featherRow = Row("Patch fade", root, -51f, 0f, Split, left, inner);
        featherLabel = AddLabel(featherRow, "");
        AddButton(featherRow, "-", () => ChangeFeather(-StepDegrees));
        AddButton(featherRow, "+", () => ChangeFeather(StepDegrees));
        var settingsRow = Row("Settings on", root, -34f, Split, 1f, inner, right);
        AddLabel(settingsRow, "Settings (F2):");
        screenButton = AddButton(settingsRow, "PC screen", () => ChooseSettingsOnScreen(true));
        headsetButton = AddButton(settingsRow, "Headset", () => ChooseSettingsOnScreen(false));
        var eyesRow = Row("Eyes", root, -51f, Split, 1f, inner, right);
        AddLabel(eyesRow, "Eyes:");
        monoButton = AddButton(eyesRow, "Mono", () => ChooseStereo(false));
        stereoButton = AddButton(eyesRow, "Stereo", () => ChooseStereo(true));
        var splatStatusRow = Row("Splat status", root, -68f, 0f, Split, left, inner);
        splatLabel = AddLabel(splatStatusRow, "");
        splatLabel.enableAutoSizing = true;
        splatLabel.fontSizeMin = 4f;
        splatLabel.fontSizeMax = 8f;
        splatLabel.textWrappingMode = TextWrappingModes.NoWrap;
        var splatRow = Row("Splat", root, -68f, Split, 1f, inner, right);
        AddLabel(splatRow, "Splat:");
        splatOffButton = AddButton(splatRow, "Off", () => ChooseSplat(false));
        splatOnButton = AddButton(splatRow, "On", () => ChooseSplat(true));
        AddButton(splatRow, "Move here", MoveSplat);
        splatFloorButton = AddButton(splatRow, "Floor", ToggleFloorPlacement);
        var drStatusRow = Row("DR status", root, -85f, 0f, Split, left, inner);
        drLabel = AddLabel(drStatusRow, "DR: as set in the settings panel");
        drLabel.enableAutoSizing = true;
        drLabel.fontSizeMin = 4f;
        drLabel.fontSizeMax = 8f;
        drLabel.textWrappingMode = TextWrappingModes.NoWrap;
        var drRow = Row("DR", root, -85f, Split, 1f, inner, right);
        AddLabel(drRow, "DR:");
        AddButton(drRow, "Random", RandomizeDr);
        AddButton(drRow, "Reset", ResetDr);
        var boStatusRow = Row("Preference BO status", root, -102f, 0f, Split, left, inner);
        boLabel = AddLabel(boStatusRow, "");
        boLabel.enableAutoSizing = true;
        boLabel.fontSizeMin = 4f;
        boLabel.fontSizeMax = 8f;
        boLabel.textWrappingMode = TextWrappingModes.NoWrap;
        var boRow = Row("Preference BO", root, -102f, Split, 1f, inner, right);
        AddLabel(boRow, "Pref. BO:");
        AddButton(boRow, "Start", StartPreferenceStudy);
        AddButton(boRow, "Stop", StopPreferenceStudy);

        // Raw headset camera image (before MIRAGE), with its status underneath
        var thumbnail = Rect("Camera", root, new Vector2(1f, 1f), new Vector2(1f, 1f), new Vector2(Thumbnail, Thumbnail * 0.75f));
        thumbnail.pivot = new Vector2(1f, 1f);
        thumbnail.anchoredPosition = new Vector2(-3f, -3f);
        cameraImage = thumbnail.gameObject.AddComponent<RawImage>();
        cameraImage.raycastTarget = false;
        cameraStatus = Text("Camera status", root, Vector2.zero, Vector2.zero);
        var statusRect = cameraStatus.rectTransform;
        statusRect.anchorMin = statusRect.anchorMax = new Vector2(1f, 0f);
        statusRect.pivot = new Vector2(1f, 0f);
        statusRect.sizeDelta = new Vector2(Thumbnail + 4f, 14f); // below the thumbnail, inside the right margin of the rows
        statusRect.anchoredPosition = new Vector2(-3f, 1f);
        cameraStatus.enableAutoSizing = true;
        cameraStatus.fontSizeMin = 3f;
        cameraStatus.fontSizeMax = 6f;
        cameraStatus.alignment = TextAlignmentOptions.BottomRight;

        lastTime = Time.realtimeSinceStartup;
    }

    private static RectTransform Rect(string name, Transform parent, Vector2 anchorMin, Vector2 anchorMax, Vector2 size)
    {
        var rect = new GameObject(name, typeof(RectTransform)).GetComponent<RectTransform>();
        rect.SetParent(parent, false);
        rect.anchorMin = anchorMin;
        rect.anchorMax = anchorMax;
        rect.sizeDelta = size;
        return rect;
    }

    /// <summary>A row of labels and buttons between the horizontal anchors <paramref name="from"/> and <paramref name="to"/></summary>
    private static RectTransform Row(string name, RectTransform parent, float top, float from, float to, float left, float right)
    {
        var rect = Rect(name, parent, new Vector2(from, 1f), new Vector2(to, 1f), Vector2.zero);
        rect.pivot = new Vector2(0.5f, 1f);
        rect.offsetMin = new Vector2(left, top - 15f);
        rect.offsetMax = new Vector2(-right, top);
        var layout = rect.gameObject.AddComponent<HorizontalLayoutGroup>();
        layout.spacing = 3f;
        layout.childControlWidth = layout.childControlHeight = true;
        layout.childForceExpandHeight = true;
        layout.childForceExpandWidth = false; // labels keep the width of their text, buttons share the rest (Button)
        return rect;
    }

    private static Image AddButton(Transform row, string label, System.Action onClick)
    {
        var image = GradientDrPanel.TextButton(row, label, onClick);
        image.gameObject.AddComponent<LayoutElement>().flexibleWidth = 1f;
        return image;
    }

    private static TMP_Text AddLabel(Transform row, string text)
    {
        var label = Text("Label", row, Vector2.zero, Vector2.zero);
        label.text = text;
        return label;
    }

    /// <summary>
    /// Scale (x) and upward shift (y) of a box of <paramref name="height"/> hanging into <paramref name="available"/> units below
    /// the settings panel: full size when it fits, otherwise scaled down to fit but not below <paramref name="minScale"/>; a box
    /// that still does not fit is moved up over the panel's bottom edge so that it stays on the screen.
    /// </summary>
    public static Vector2 Fit(float available, float height, float minScale)
    {
        float scale = height > 0f ? Mathf.Clamp(available / height, Mathf.Clamp01(minScale), 1f) : 1f;
        return new Vector2(scale, Mathf.Max(0f, scale * height - available));
    }

    private void LateUpdate()
    {
        if (box == null) return;
        var fit = Vector2.right; // scale 1, no shift: in the headset (world space) the box is not clipped by the screen
        var root = canvas != null ? canvas.rootCanvas : null;
        if (root != null && root.renderMode != RenderMode.WorldSpace)
        {
            var canvasRect = (RectTransform)root.transform;
            ((RectTransform)transform).GetWorldCorners(panelCorners);
            float panelBottom = canvasRect.InverseTransformPoint(panelCorners[0]).y;
            fit = Fit(panelBottom - Gap - canvasRect.rect.yMin, Height, MinScale);
        }
        var scale = new Vector3(fit.x, fit.x, 1f);
        var position = new Vector2(0f, fit.y - Gap);
        if (box.localScale != scale) box.localScale = scale;
        if (box.anchoredPosition != position) box.anchoredPosition = position;
    }

    private static TMP_Text Text(string name, Transform parent, Vector2 topLeft, Vector2 rightAndHeight)
    {
        var text = new GameObject(name, typeof(RectTransform), typeof(TextMeshProUGUI)).GetComponent<TextMeshProUGUI>();
        var rect = text.rectTransform;
        rect.SetParent(parent, false);
        rect.anchorMin = new Vector2(0f, 1f);
        rect.anchorMax = new Vector2(1f, 1f);
        rect.pivot = new Vector2(0f, 1f);
        rect.offsetMin = new Vector2(topLeft.x, topLeft.y - rightAndHeight.y);
        rect.offsetMax = new Vector2(rightAndHeight.x, topLeft.y);
        text.fontSize = 8f;
        text.alignment = TextAlignmentOptions.Left;
        text.raycastTarget = false;
        return text;
    }

    private void ChooseResolution(MirageResolutionProfile profile)
    {
        var active = MirageResolution.Active;
        if (active == null) { ShowNotice("No MirageResolution in this scene"); return; }
        if (profile == active.Profile) return;
        // Keep the DR settings: apply (and remember) them before the scene reloads
        if (PipelineUIHandler.Instance != null && !PipelineUIHandler.Instance.ApplyChanges())
        {
            ShowNotice("Resolution not changed, settings could not be applied: " + PipelineUIHandler.Instance.LastPresetError);
            Debug.LogWarning("[MIRAGE RESOLUTION] " + profile + " not applied: " + PipelineUIHandler.Instance.LastPresetError, this);
            return;
        }
        ShowNotice("Switching to " + profile + "...");
        MirageResolution.Request(profile);
    }

    private void ChooseStereo(bool stereo)
    {
        var active = MirageResolution.Active;
        if (active == null) { ShowNotice("No MirageResolution in this scene"); return; }
        if (stereo == active.Stereo) return;
        if (stereo && !active.HasQuestCamera) { ShowNotice("Stereo needs the Quest camera input (VR scene)"); return; }
        if (PipelineUIHandler.Instance != null && !PipelineUIHandler.Instance.ApplyChanges())
        {
            ShowNotice("Eyes not changed, settings could not be applied: " + PipelineUIHandler.Instance.LastPresetError);
            Debug.LogWarning("[MIRAGE RESOLUTION] " + (stereo ? "Stereo" : "Mono") + " not applied: " + PipelineUIHandler.Instance.LastPresetError, this);
            return;
        }
        ShowNotice("Switching to " + (stereo ? "stereo (both cameras)" : "mono (one camera)") + "...");
        MirageResolution.RequestStereo(stereo);
    }

    private void ChooseSplat(bool visible)
    {
        var splat = SplatPerson.Active;
        if (splat == null) { ShowNotice("The splat person needs the Quest camera input (VR scene)"); return; }
        splat.SetVisible(visible);
    }

    /// <summary>Puts the splat person in front of the viewer again (it stays where it is placed while the viewer walks around)</summary>
    private void MoveSplat()
    {
        var splat = SplatPerson.Active;
        if (splat == null) { ShowNotice("The splat person needs the Quest camera input (VR scene)"); return; }
        splat.ClearFloorPlacement();
        if (!splat.Visible) splat.SetVisible(true);
        else splat.Place();
    }

    /// <summary>Placement mode: while on, a trigger press with a controller pointing at the floor puts the splat person (pair) there</summary>
    private void ToggleFloorPlacement()
    {
        var splat = SplatPerson.Active;
        if (splat == null) { ShowNotice("The splat person needs the Quest camera input (VR scene)"); return; }
        splat.PlacingOnFloor = !splat.PlacingOnFloor;
        if (splat.PlacingOnFloor && !splat.Visible) splat.SetVisible(true);
        ShowNotice(splat.PlacingOnFloor ? "Point a controller at the floor and pull the trigger to place the splat person. Floor again to finish."
                                        : "Floor placement finished");
    }

    /// <summary>Applies a random allocation of the person DR space with a new seed (logged, and kept as the preset name)</summary>
    private void RandomizeDr()
    {
        var ui = PipelineUIHandler.Instance;
        if (ui == null) { ShowNotice("No settings panel in this scene"); return; }
        int seed = new System.Random().Next();
        if (ui.ApplyRandomDr(seed, RandomDrProbability, out RandomDr.Allocation drawn))
            drLabel.text = $"DR: random seed {seed}, {drawn.Applied} of {drawn.Parameters} parameters";
        else ShowNotice("Random DR not applied: " + ui.LastPresetError);
    }

    private void ResetDr()
    {
        var ui = PipelineUIHandler.Instance;
        if (ui == null) { ShowNotice("No settings panel in this scene"); return; }
        if (ui.ResetDr()) drLabel.text = "DR: none";
        else ShowNotice("DR not reset: " + ui.LastPresetError);
    }

    private void StartPreferenceStudy()
    {
        if (SplatPerson.Active == null) { ShowNotice("The preference study needs the splat person (Quest camera input, VR scene)"); return; }
        PreferenceStudy.Ensure().Begin();
    }

    private void StopPreferenceStudy()
    {
        if (PreferenceStudy.Active != null) PreferenceStudy.Active.End();
    }

    private void ShowNotice(string text)
    {
        notice = text;
        noticeUntil = Time.realtimeSinceStartup + NoticeSeconds;
        if (status != null) status.text = text;
    }

    private void ChooseView(HeadsetViewMode mode)
    {
        var view = HeadsetView.Active;
        if (view == null) { ShowNotice("No HeadsetView in this scene"); return; }
        view.SetMode(mode);
        if (mode != HeadsetViewMode.Black && !view.HasPassthroughLayer) ShowNotice(mode + " needs an OVRPassthroughLayer in the scene");
    }

    private void ChangeMargin(float step)
    {
        var view = HeadsetView.Active;
        if (view != null) view.SetPatchMargin(view.PatchMarginDegrees + step);
    }

    private void ChangeFeather(float step)
    {
        var view = HeadsetView.Active;
        if (view != null) view.SetPatchFeather(view.PatchFeatherDegrees + step);
    }

    private void ChooseSettingsOnScreen(bool onScreen)
    {
        if (HeadsetUiPlacement.Active != null) HeadsetUiPlacement.Active.SetSettingsOnPcScreen(onScreen);
    }

    private void Update()
    {
        if (status == null) return;
        float now = Time.realtimeSinceStartup;
        if (now - lastTime >= 1f)
        {
            long frames = pipeline != null ? pipeline.PublishedFrameCount : 0;
            fps = (frames - lastFrames) / (now - lastTime);
            lastFrames = frames;
            lastTime = now;
        }
        var active = MirageResolution.Active;
        for (int i = 0; i < resolutionButtons.Length; i++)
            if (resolutionButtons[i] != null) resolutionButtons[i].color = active != null && (int)active.Profile == i ? ActiveColor : IdleColor;
        string latency = pipeline != null ? $"{pipeline.LastFrameLatencyMilliseconds:0} ms" : "-";
        status.text = now < noticeUntil ? notice
            : active != null ? $"Resolution {active.Profile}{(active.Stereo ? " stereo" : "")}: {MirageResolution.Describe(active.Current)} | {fps:0.0} fps, {latency}"
            : $"{fps:0.0} fps, {latency}";

        if (boLabel != null) boLabel.text = PreferenceStudy.Active != null ? PreferenceStudy.Active.StatusLine : "BO: idle";

        var view = HeadsetView.Active;
        var mode = view != null ? view.EffectiveMode : HeadsetViewMode.Black;
        for (int i = 0; i < viewButtons.Length; i++) viewButtons[i].color = (int)mode == i ? ActiveColor : IdleColor;
        marginLabel.text = view != null ? $"DR patch margin {view.PatchMarginDegrees:0.00} deg" : "DR patch margin -";
        featherLabel.text = view != null ? $"DR patch fade {view.PatchFeatherDegrees:0.00} deg" : "DR patch fade -";
        bool onScreen = HeadsetUiPlacement.Active == null || HeadsetUiPlacement.Active.SettingsOnPcScreen;
        screenButton.color = onScreen ? ActiveColor : IdleColor;
        headsetButton.color = onScreen ? IdleColor : ActiveColor;
        bool stereo = active != null && active.Stereo;
        monoButton.color = stereo ? IdleColor : ActiveColor;
        stereoButton.color = stereo ? ActiveColor : IdleColor;
        var splat = SplatPerson.Active;
        bool splatOn = splat != null && splat.Visible;
        splatOffButton.color = splatOn ? IdleColor : ActiveColor;
        splatOnButton.color = splatOn ? ActiveColor : IdleColor;
        splatFloorButton.color = SplatPerson.Active != null && SplatPerson.Active.PlacingOnFloor ? ActiveColor : IdleColor;
        splatLabel.text = "Splat person: " + (splat != null ? splat.Status : "Quest camera input only");

        var input = CameraInput.Instance;
        cameraImage.texture = input != null ? input.CurrentFrame : null;
        cameraImage.color = cameraImage.texture != null ? Color.white : new Color(0f, 0f, 0f, 1f);
        cameraStatus.text = quest == null ? "Camera"
            : "Camera: " + quest.Status + (string.IsNullOrEmpty(quest.AlignmentStatus) ? "" : "\nPlacement: " + quest.AlignmentStatus);
    }
}
