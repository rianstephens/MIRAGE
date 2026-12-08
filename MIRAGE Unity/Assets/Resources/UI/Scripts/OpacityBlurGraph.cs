using System;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// 2D control for the opacity and blur DR of a body region or bone: x axis = opacity DR, y axis = blur, each 0 (no DR) to 1 (full DR).
/// Click or drag in the plot to set both at once. Built entirely in code (no prefab), registered into <see cref="ClassPanel"/>
/// for body regions and used by <see cref="BoneDrPanel"/> for bones.
/// Values are applied with the usual apply/save action, like every other effect control.
/// </summary>
public class OpacityBlurGraph : MonoBehaviour, IPointerDownHandler, IDragHandler
{
    private const float PlotSize = 100f;
    private const float LabelWidth = 140f;
    public const float Height = PlotSize + 58f;

    private ClassPanel panel;
    private Func<RegionDr> target;
    private Action changed;
    private RectTransform plot;
    private RectTransform handle;
    private RectTransform guideX, guideY;
    private TMP_Text valueText, outlineText;
    private Slider outlineSlider;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void Register()
    {
        ClassPanel.RegionControlFactory = Create;
    }

    private static void Create(ClassPanel owner)
    {
        if (owner == null || owner.container == null) return;
        var graph = Create(owner.container, () => owner.Dr, null);
        graph.panel = owner;
        owner.DrRestored += graph.Refresh;
    }

    /// <summary>
    /// Creates the control below <paramref name="parent"/>.
    /// </summary>
    /// <param name="target">The setting to show and edit; null shows an empty control that ignores input</param>
    /// <param name="changed">Called after the user changed the setting</param>
    public static OpacityBlurGraph Create(Transform parent, Func<RegionDr> target, Action changed)
    {
        var root = new GameObject("OpacityBlurGraph", typeof(RectTransform), typeof(LayoutElement));
        root.transform.SetParent(parent, false);
        // The class panel's layout does not control child heights, so the rect needs the height itself
        root.GetComponent<RectTransform>().sizeDelta = new Vector2(PlotSize, Height);
        root.GetComponent<LayoutElement>().preferredHeight = Height;
        root.GetComponent<LayoutElement>().minHeight = Height;
        var graph = root.AddComponent<OpacityBlurGraph>();
        graph.Build(target, changed);
        return graph;
    }

    private void Build(Func<RegionDr> source, Action onChanged)
    {
        target = source;
        changed = onChanged;

        valueText = Label("Value", new Vector2(0.5f, 1f), new Vector2(0, -2f), new Vector2(LabelWidth, 14f), 10f, TextAlignmentOptions.Center);

        var plotObject = new GameObject("Plot", typeof(RectTransform), typeof(Image));
        plot = plotObject.GetComponent<RectTransform>();
        plot.SetParent(transform, false);
        plot.anchorMin = plot.anchorMax = new Vector2(0.5f, 1f);
        plot.pivot = new Vector2(0.5f, 1f);
        plot.sizeDelta = new Vector2(PlotSize, PlotSize);
        plot.anchoredPosition = new Vector2(6f, -16f);
        plotObject.GetComponent<Image>().color = new Color(0.12f, 0.12f, 0.14f, 0.9f);

        for (int i = 1; i < 4; i++) // grid at 0.25 steps
        {
            Line("GridX" + i, new Vector2(i / 4f, 0f), new Vector2(i / 4f, 1f), new Vector2(1f, 0f), new Color(1f, 1f, 1f, 0.12f));
            Line("GridY" + i, new Vector2(0f, i / 4f), new Vector2(1f, i / 4f), new Vector2(0f, 1f), new Color(1f, 1f, 1f, 0.12f));
        }
        guideX = Line("GuideX", Vector2.zero, Vector2.up, new Vector2(1f, 0f), new Color(1f, 0.85f, 0f, 0.6f));
        guideY = Line("GuideY", Vector2.zero, Vector2.right, new Vector2(0f, 1f), new Color(1f, 0.85f, 0f, 0.6f));

        var handleObject = new GameObject("Handle", typeof(RectTransform), typeof(Image));
        handle = handleObject.GetComponent<RectTransform>();
        handle.SetParent(plot, false);
        handle.sizeDelta = new Vector2(9f, 9f);
        handle.localRotation = Quaternion.Euler(0, 0, 45f);
        handleObject.GetComponent<Image>().color = new Color(1f, 0.85f, 0f, 1f);
        handleObject.GetComponent<Image>().raycastTarget = false;

        // Axis labels: bottom = opacity, left = blur
        Label("AxisX", new Vector2(0.5f, 1f), new Vector2(6f, -16f - PlotSize - 1f), new Vector2(LabelWidth, 12f), 9f, TextAlignmentOptions.Center)
            .text = "Opacity DR";
        var axisY = Label("AxisY", new Vector2(0.5f, 1f), new Vector2(6f - PlotSize / 2f - 8f, -16f - PlotSize / 2f + 6f), new Vector2(PlotSize, 12f), 9f, TextAlignmentOptions.Center);
        axisY.text = "Blur DR";
        axisY.rectTransform.localRotation = Quaternion.Euler(0, 0, 90f);

        BuildOutlineSlider();
        Refresh();
    }

    private RegionDr Target => target?.Invoke();

    /// <summary>Outline thickness in pixels (0 = none), below the graph. Slider parts are created by hand, no prefab needed.</summary>
    private void BuildOutlineSlider()
    {
        float top = -16f - PlotSize - 16f;
        outlineText = Label("OutlineText", new Vector2(0.5f, 1f), new Vector2(6f, top - 14f), new Vector2(LabelWidth, 12f), 9f, TextAlignmentOptions.Center);
        outlineSlider = CreateSlider(transform, "OutlineSlider", new Vector2(6f, top), new Vector2(PlotSize, 10f), 0f, RegionDr.MaxOutlinePx, true);
        outlineSlider.onValueChanged.AddListener(value =>
        {
            var dr = Target;
            if (dr == null) return;
            int before = dr.OutlinePx;
            dr.SetOutline(value);
            // Unchanged value (e.g. the editor-only slider rebuild re-sends it): nothing to apply, so a selection is never overwritten
            if (dr.OutlinePx == before) return;
            changed?.Invoke();
            Refresh();
        });
    }

    /// <summary>
    /// Horizontal slider built from plain images (no prefab), anchored at the top centre of <paramref name="parent"/>.
    /// Also used by <see cref="BoneDrPanel"/>.
    /// </summary>
    internal static Slider CreateSlider(Transform parent, string name, Vector2 position, Vector2 size, float minimum, float maximum, bool wholeNumbers)
    {
        RectTransform Child(string childName, Transform childParent, Color color, out Image image)
        {
            var go = new GameObject(childName, typeof(RectTransform), typeof(Image));
            var rect = go.GetComponent<RectTransform>();
            rect.SetParent(childParent, false);
            image = go.GetComponent<Image>();
            image.color = color;
            return rect;
        }
        void Stretch(RectTransform rect)
        {
            rect.anchorMin = Vector2.zero; rect.anchorMax = Vector2.one; rect.offsetMin = rect.offsetMax = Vector2.zero;
        }

        var root = Child(name, parent, new Color(0.12f, 0.12f, 0.14f, 0.9f), out Image background);
        root.anchorMin = root.anchorMax = new Vector2(0.5f, 1f);
        root.pivot = new Vector2(0.5f, 1f);
        root.sizeDelta = size;
        root.anchoredPosition = position;

        var fillArea = Child("Fill Area", root, Color.clear, out Image fillAreaImage);
        Stretch(fillArea);
        fillAreaImage.raycastTarget = false;
        var fill = Child("Fill", fillArea, new Color(1f, 0.85f, 0f, 0.8f), out Image fillImage);
        fill.sizeDelta = Vector2.zero;
        fillImage.raycastTarget = false;

        var handleArea = Child("Handle Slide Area", root, Color.clear, out Image handleAreaImage);
        Stretch(handleArea);
        handleAreaImage.raycastTarget = false;
        var handleRect = Child("Handle", handleArea, Color.white, out Image handleImage);
        handleRect.sizeDelta = new Vector2(6f, size.y + 4f);

        var slider = root.gameObject.AddComponent<Slider>();
        slider.fillRect = fill;
        slider.handleRect = handleRect;
        slider.targetGraphic = handleImage;
        slider.direction = Slider.Direction.LeftToRight;
        slider.minValue = minimum;
        slider.maxValue = maximum;
        slider.wholeNumbers = wholeNumbers;
        return slider;
    }

    private RectTransform Line(string name, Vector2 from, Vector2 to, Vector2 thickness, Color color)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(Image));
        var rect = go.GetComponent<RectTransform>();
        rect.SetParent(plot, false);
        rect.anchorMin = from;
        rect.anchorMax = to;
        rect.sizeDelta = thickness;
        rect.anchoredPosition = Vector2.zero;
        var image = go.GetComponent<Image>();
        image.color = color;
        image.raycastTarget = false;
        return rect;
    }

    private TMP_Text Label(string name, Vector2 anchor, Vector2 position, Vector2 size, float fontSize, TextAlignmentOptions alignment)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(TextMeshProUGUI));
        var rect = go.GetComponent<RectTransform>();
        rect.SetParent(transform, false);
        rect.anchorMin = rect.anchorMax = anchor;
        rect.pivot = new Vector2(0.5f, 1f);
        rect.sizeDelta = size;
        rect.anchoredPosition = position;
        var text = go.GetComponent<TextMeshProUGUI>();
        text.fontSize = fontSize;
        text.alignment = alignment;
        text.raycastTarget = false;
        return text;
    }

    public void OnPointerDown(PointerEventData eventData) { SetFromPointer(eventData); }

    public void OnDrag(PointerEventData eventData) { SetFromPointer(eventData); }

    private void SetFromPointer(PointerEventData eventData)
    {
        var dr = Target;
        if (dr == null || plot == null) return;
        if (!RectTransformUtility.ScreenPointToLocalPointInRectangle(plot, eventData.position, eventData.pressEventCamera, out Vector2 local)) return;
        Rect rect = plot.rect;
        dr.Set((local.x - rect.xMin) / rect.width, (local.y - rect.yMin) / rect.height);
        changed?.Invoke();
        Refresh();
    }

    /// <summary>Redraw from the target setting (call after it was changed from code)</summary>
    public void Refresh()
    {
        if (handle == null) return;
        var dr = Target ?? Empty;
        float x = dr.Opacity, y = dr.Blur;
        handle.anchorMin = handle.anchorMax = new Vector2(x, y);
        handle.anchoredPosition = Vector2.zero;
        guideX.anchorMin = new Vector2(x, 0f); guideX.anchorMax = new Vector2(x, y);
        guideY.anchorMin = new Vector2(0f, y); guideY.anchorMax = new Vector2(x, y);
        valueText.text = "Opacity " + x.ToString("0.00") + "   Blur " + y.ToString("0.00");
        if (outlineSlider != null)
        {
            outlineSlider.SetValueWithoutNotify(dr.OutlinePx);
            outlineSlider.interactable = Target != null;
        }
        if (outlineText != null) outlineText.text = "Outline " + dr.OutlinePx + " px";
    }

    private static readonly RegionDr Empty = new RegionDr();

    private void OnDestroy()
    {
        if (panel != null) panel.DrRestored -= Refresh;
    }
}
