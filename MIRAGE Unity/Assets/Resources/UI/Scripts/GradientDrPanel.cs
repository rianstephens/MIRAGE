using System;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Editor of a gradient DR card (bones: <see cref="BoneDrPanel"/>, face regions: <see cref="FaceDrPanel"/>):
///  - a figure built by the subclass: click items to select them (several at once). Items are coloured by their DR, selected items marked.
///  - the opacity/blur graph and outline slider (<see cref="OpacityBlurGraph"/>) set the DR of all selected items
///  - the fade: how much of each item is used for the gradient into its neighbours (100% = from item centre to item centre)
/// Built entirely in code (no prefab) into the class panel, like the opacity/blur graph. Values are applied with the usual apply/save action.
/// </summary>
public abstract class GradientDrPanel : MonoBehaviour
{
    protected const float FigureWidth = 96f;
    protected static readonly Color NoDrColor = new Color(0.5f, 0.5f, 0.55f, 1f);
    protected static readonly Color FullDrColor = new Color(1f, 0.45f, 0.1f, 1f);
    protected static readonly Color SelectedColor = new Color(1f, 0.85f, 0f, 1f);

    protected ClassPanel panel;
    protected RectTransform figure;
    protected bool[] selected;
    /// <summary>Values shown in the graph; copied to all selected items on every change</summary>
    private readonly RegionDr editor = new RegionDr();
    private OpacityBlurGraph graph;
    private TMP_Text selectionText, fadeText;
    private Slider fadeSlider;

    protected abstract GradientDrSet Set { get; }
    protected abstract float FigureHeight { get; }
    /// <summary>Item name shown in the hints, e.g. "bone"</summary>
    protected abstract string ItemLabel { get; }
    /// <summary>Fills <see cref="figure"/></summary>
    protected abstract void BuildFigure();
    /// <summary>Shows the DR (<see cref="DrColor"/>) and selection of every item</summary>
    protected abstract void RefreshFigure();

    private bool HasSelection => selected != null && Array.IndexOf(selected, true) >= 0;

    protected void Build(ClassPanel owner)
    {
        panel = owner;
        selected = new bool[Set != null ? Set.Count : 0];
        // The class panel's layout does not control child heights: every block sets its own height
        var rect = GetComponent<RectTransform>();
        rect.sizeDelta = new Vector2(FigureWidth, FigureHeight + 4f);

        var background = new GameObject("Figure", typeof(RectTransform), typeof(Image));
        figure = background.GetComponent<RectTransform>();
        figure.SetParent(transform, false);
        figure.anchorMin = figure.anchorMax = new Vector2(0.5f, 1f);
        figure.pivot = new Vector2(0.5f, 1f);
        figure.sizeDelta = new Vector2(FigureWidth, FigureHeight);
        figure.anchoredPosition = new Vector2(0f, -2f);
        background.GetComponent<Image>().color = new Color(0.12f, 0.12f, 0.14f, 0.9f);
        BuildFigure();

        selectionText = Block("Selection", 16f, 14f, out _);

        graph = OpacityBlurGraph.Create(owner.container, () => HasSelection ? editor : null, ApplyEditorToSelection);

        fadeText = Block("Fade", 26f, 12f, out RectTransform fadeBlock);
        fadeSlider = OpacityBlurGraph.CreateSlider(fadeBlock, "FadeSlider", new Vector2(0f, -14f), new Vector2(FigureWidth - 4f, 8f),
            Set != null ? Set.MinFade : 0.1f, Set != null ? Set.MaxFade : 1f, false);
        fadeSlider.onValueChanged.AddListener(value =>
        {
            Set?.SetFade(value);
            Refresh();
        });

        BuildButtons();
        Refresh();
    }

    /// <summary>A label in the figure (e.g. the person's L and R), position normalised to the figure (0,0 = bottom left)</summary>
    protected void FigureLabel(string text, Vector2 position)
    {
        var go = new GameObject("Label " + text, typeof(RectTransform), typeof(TextMeshProUGUI));
        var rect = go.GetComponent<RectTransform>();
        rect.SetParent(figure, false);
        rect.anchorMin = rect.anchorMax = position;
        rect.sizeDelta = new Vector2(12f, 12f);
        var label = go.GetComponent<TextMeshProUGUI>();
        label.text = text;
        label.fontSize = 9f;
        label.alignment = TextAlignmentOptions.Center;
        label.raycastTarget = false;
    }

    /// <summary>Colour of an item by its strongest DR channel</summary>
    protected Color DrColor(int item)
    {
        var dr = Set.Items[item];
        float strength = Mathf.Max(Mathf.Max(dr.Opacity, dr.Blur), dr.OutlinePx / (float)RegionDr.MaxOutlinePx);
        return Color.Lerp(NoDrColor, FullDrColor, strength);
    }

#region Blocks below the figure
    /// <summary>A block of the given height in the panel's layout with a label of <paramref name="labelHeight"/> at its top</summary>
    private TMP_Text Block(string name, float height, float labelHeight, out RectTransform block)
    {
        var go = new GameObject(name, typeof(RectTransform));
        block = go.GetComponent<RectTransform>();
        block.SetParent(panel.container, false);
        block.sizeDelta = new Vector2(FigureWidth, height);
        var labelObject = new GameObject("Text", typeof(RectTransform), typeof(TextMeshProUGUI));
        var rect = labelObject.GetComponent<RectTransform>();
        rect.SetParent(block, false);
        rect.anchorMin = new Vector2(0f, 1f);
        rect.anchorMax = new Vector2(1f, 1f);
        rect.pivot = new Vector2(0.5f, 1f);
        rect.sizeDelta = new Vector2(0f, labelHeight);
        rect.anchoredPosition = Vector2.zero;
        var text = labelObject.GetComponent<TextMeshProUGUI>();
        text.fontSize = 9f;
        text.alignment = TextAlignmentOptions.Center;
        text.raycastTarget = false;
        return text;
    }

    private void BuildButtons()
    {
        var go = new GameObject("Buttons", typeof(RectTransform), typeof(HorizontalLayoutGroup));
        var rect = go.GetComponent<RectTransform>();
        rect.SetParent(panel.container, false);
        rect.sizeDelta = new Vector2(FigureWidth, 16f);
        var layout = go.GetComponent<HorizontalLayoutGroup>();
        layout.spacing = 2f;
        layout.childControlWidth = layout.childControlHeight = true;
        layout.childForceExpandWidth = layout.childForceExpandHeight = true;

        TextButton(rect, "All", () => SetSelection(true));
        TextButton(rect, "None", () => SetSelection(false));
        TextButton(rect, "Reset", ResetSelection);
    }

    /// <summary>A flat text button built in code (also used by <see cref="ResolutionPanel"/>); returns its background</summary>
    internal static Image TextButton(Transform parent, string label, Action onClick)
    {
        var go = new GameObject(label, typeof(RectTransform), typeof(Image), typeof(Button));
        go.transform.SetParent(parent, false);
        var image = go.GetComponent<Image>();
        image.color = new Color(0.2f, 0.2f, 0.24f, 1f);
        var button = go.GetComponent<Button>();
        button.targetGraphic = image;
        button.onClick.AddListener(() => onClick());
        var textObject = new GameObject("Text", typeof(RectTransform), typeof(TextMeshProUGUI));
        var rect = textObject.GetComponent<RectTransform>();
        rect.SetParent(go.transform, false);
        rect.anchorMin = Vector2.zero;
        rect.anchorMax = Vector2.one;
        rect.offsetMin = rect.offsetMax = Vector2.zero;
        var text = textObject.GetComponent<TextMeshProUGUI>();
        text.text = label;
        text.fontSize = 8.5f;
        text.alignment = TextAlignmentOptions.Center;
        text.raycastTarget = false;
        return image;
    }
#endregion

#region Selection and editing
    protected void ToggleItem(int item)
    {
        if (item < 0 || item >= selected.Length) return;
        selected[item] = !selected[item];
        LoadEditorFromSelection();
        Refresh();
    }

    private void SetSelection(bool value)
    {
        for (int i = 0; i < selected.Length; i++) selected[i] = value;
        LoadEditorFromSelection();
        Refresh();
    }

    private void ResetSelection()
    {
        editor.Set(0f, 0f);
        editor.SetOutline(0f);
        ApplyEditorToSelection();
        Refresh();
    }

    /// <summary>The graph shows the first selected item; editing sets all selected items to the shown values</summary>
    private void LoadEditorFromSelection()
    {
        int first = Array.IndexOf(selected, true);
        var source = first >= 0 && Set != null ? Set.Items[first] : null;
        editor.Set(source != null ? source.Opacity : 0f, source != null ? source.Blur : 0f);
        editor.SetOutline(source != null ? source.OutlinePx : 0f);
    }

    private void ApplyEditorToSelection()
    {
        if (Set == null) return;
        for (int i = 0; i < selected.Length; i++)
        {
            if (!selected[i]) continue;
            Set.Items[i].Set(editor.Opacity, editor.Blur);
            Set.Items[i].SetOutline(editor.OutlinePx);
        }
        RefreshFigure();
    }

    /// <summary>Redraw after the set was changed from code (preset load)</summary>
    protected void OnRestored()
    {
        LoadEditorFromSelection();
        Refresh();
    }

    private void Refresh()
    {
        if (Set != null) RefreshFigure();
        if (graph != null) graph.Refresh();
        if (Set != null && fadeSlider != null) fadeSlider.SetValueWithoutNotify(Set.Fade);
        if (fadeText != null && Set != null) fadeText.text = "Fade " + Mathf.RoundToInt(Set.Fade * 100f) + "% of each " + ItemLabel;
        if (selectionText != null && Set != null)
        {
            int count = 0, first = -1;
            for (int i = 0; i < selected.Length; i++)
                if (selected[i]) { if (first < 0) first = i; count++; }
            selectionText.text = count == 0 ? "Click " + ItemLabel + "s to select"
                : count == 1 ? Set.Name(first)
                : count == selected.Length ? "All " + ItemLabel + "s" : Set.Name(first) + " +" + (count - 1);
        }
    }
#endregion
}
