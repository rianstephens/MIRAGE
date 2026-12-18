using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Editor of the bone-gradient DR card (pose model, see <see cref="PoseRunner"/> and <see cref="Skeleton"/>), see <see cref="GradientDrPanel"/>:
/// a front-view skeleton; click bones to select them. The figure faces the viewer, so the person's left (L) is on the right.
/// Bones without DR take part in the blend with DR 0, e.g. head 0, belly 1, legs 0 fades in from the chest and out towards the thighs.
/// </summary>
public class BoneDrPanel : GradientDrPanel
{
    private const float LimbThickness = 6f;

    // Front view, person facing the viewer (person's left on the right), normalised to the figure (0,0 = bottom left)
    private static readonly Vector2 HeadCentre = new Vector2(0.50f, 0.90f), Neck = new Vector2(0.50f, 0.79f);
    private static readonly Vector2 LeftShoulder = new Vector2(0.64f, 0.77f), RightShoulder = new Vector2(0.36f, 0.77f);
    private static readonly Vector2 LeftElbow = new Vector2(0.75f, 0.60f), RightElbow = new Vector2(0.25f, 0.60f);
    private static readonly Vector2 LeftWrist = new Vector2(0.82f, 0.44f), RightWrist = new Vector2(0.18f, 0.44f);
    private static readonly Vector2 LeftHandEnd = new Vector2(0.86f, 0.35f), RightHandEnd = new Vector2(0.14f, 0.35f);
    private static readonly Vector2 LeftHip = new Vector2(0.59f, 0.47f), RightHip = new Vector2(0.41f, 0.47f);
    private static readonly Vector2 LeftKnee = new Vector2(0.61f, 0.26f), RightKnee = new Vector2(0.39f, 0.26f);
    private static readonly Vector2 LeftAnkle = new Vector2(0.62f, 0.09f), RightAnkle = new Vector2(0.38f, 0.09f);
    private static readonly Vector2 LeftToes = new Vector2(0.68f, 0.02f), RightToes = new Vector2(0.32f, 0.02f);

    private readonly Image[] bones = new Image[Skeleton.BoneCount];
    private readonly Outline[] highlights = new Outline[Skeleton.BoneCount];

    protected override GradientDrSet Set => panel != null ? panel.BoneDr : null;
    protected override float FigureHeight => 132f;
    protected override string ItemLabel => "bone";

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void Register()
    {
        ClassPanel.BoneControlFactory = Create;
    }

    private static void Create(ClassPanel owner)
    {
        if (owner == null || owner.container == null || owner.BoneDr == null) return;
        var root = new GameObject("BoneDrPanel", typeof(RectTransform));
        root.transform.SetParent(owner.container, false);
        var editor = root.AddComponent<BoneDrPanel>();
        editor.Build(owner);
        owner.BoneDrRestored += editor.OnRestored;
    }

    protected override void BuildFigure()
    {
        // Order: torso and head first, limbs on top (arms can overlap the torso)
        Box(Skeleton.Chest, new Vector2(0.37f, 0.62f), new Vector2(0.63f, 0.78f));
        Box(Skeleton.Belly, new Vector2(0.39f, 0.47f), new Vector2(0.61f, 0.62f));
        Box(Skeleton.Head, new Vector2(HeadCentre.x - 0.09f, Neck.y + 0.005f), new Vector2(HeadCentre.x + 0.09f, 0.99f));
        Limb(Skeleton.LeftUpperArm, LeftShoulder, LeftElbow);
        Limb(Skeleton.RightUpperArm, RightShoulder, RightElbow);
        Limb(Skeleton.LeftForearm, LeftElbow, LeftWrist);
        Limb(Skeleton.RightForearm, RightElbow, RightWrist);
        Limb(Skeleton.LeftHand, LeftWrist, LeftHandEnd);
        Limb(Skeleton.RightHand, RightWrist, RightHandEnd);
        Limb(Skeleton.LeftThigh, LeftHip, LeftKnee);
        Limb(Skeleton.RightThigh, RightHip, RightKnee);
        Limb(Skeleton.LeftShin, LeftKnee, LeftAnkle);
        Limb(Skeleton.RightShin, RightKnee, RightAnkle);
        Limb(Skeleton.LeftFoot, LeftAnkle, LeftToes);
        Limb(Skeleton.RightFoot, RightAnkle, RightToes);

        // Person's left / right (the figure faces the viewer)
        FigureLabel("R", new Vector2(0.1f, 0.06f));
        FigureLabel("L", new Vector2(0.9f, 0.06f));
    }

    private Image BoneImage(int bone)
    {
        var go = new GameObject(Skeleton.BoneNames[bone], typeof(RectTransform), typeof(Image));
        go.transform.SetParent(figure, false);
        var image = go.GetComponent<Image>();
        bones[bone] = image;
        var highlight = go.AddComponent<Outline>();
        highlight.effectColor = SelectedColor;
        highlight.effectDistance = new Vector2(1.5f, -1.5f);
        highlight.enabled = false;
        highlights[bone] = highlight;
        // A Button so bones can also be selected with keyboard / gamepad navigation
        var button = go.AddComponent<Button>();
        button.transition = Selectable.Transition.None;
        button.targetGraphic = image;
        int index = bone;
        button.onClick.AddListener(() => ToggleItem(index));
        return image;
    }

    private void Box(int bone, Vector2 min, Vector2 max)
    {
        var rect = BoneImage(bone).rectTransform;
        rect.anchorMin = min;
        rect.anchorMax = max;
        rect.offsetMin = rect.offsetMax = Vector2.zero;
    }

    private void Limb(int bone, Vector2 from, Vector2 to)
    {
        var rect = BoneImage(bone).rectTransform;
        var a = new Vector2(from.x * FigureWidth, from.y * FigureHeight);
        var b = new Vector2(to.x * FigureWidth, to.y * FigureHeight);
        var d = b - a;
        rect.anchorMin = rect.anchorMax = Vector2.zero;
        rect.pivot = new Vector2(0.5f, 0.5f);
        rect.anchoredPosition = (a + b) * 0.5f;
        rect.sizeDelta = new Vector2(d.magnitude + LimbThickness * 0.5f, LimbThickness);
        rect.localRotation = Quaternion.Euler(0f, 0f, Mathf.Atan2(d.y, d.x) * Mathf.Rad2Deg);
    }

    protected override void RefreshFigure()
    {
        for (int b = 0; b < bones.Length; b++)
        {
            if (bones[b] == null) continue;
            bones[b].color = DrColor(b);
            highlights[b].enabled = selected[b];
        }
    }

    private void OnDestroy()
    {
        if (panel != null) panel.BoneDrRestored -= OnRestored;
    }
}
