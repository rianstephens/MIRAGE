using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using Object = UnityEngine.Object;

/// <summary>
/// Editor of the face-gradient DR card (face landmark model, see <see cref="FaceRunner"/> and <see cref="FaceRegions"/>), see <see cref="GradientDrPanel"/>:
/// a front view of the face regions, drawn from the same region distance field (FaceRegions.bytes) that the runtime uses; click regions
/// to select them. The face looks at the viewer, so the person's left (L) is on the right. Regions without DR take part in the blend
/// with DR 0, e.g. mouth 1 and the rest 0 fades out from the lips into cheeks and chin.
/// </summary>
public class FaceDrPanel : GradientDrPanel
{
    /// <summary>Space around the face in the figure (px)</summary>
    private const float FaceMargin = 6f;
    /// <summary>Mask resolution relative to UI pixels</summary>
    private const float TexelsPerPixel = 2f;
    /// <summary>Half the width of the dark line between regions (texels)</summary>
    private const float GapTexels = 1f;
    /// <summary>Width of the selection border inside a selected region (texels)</summary>
    private const float BorderTexels = 3f;
    /// <summary>Space around the mesh in UV units</summary>
    private const float UvPadding = 0.01f;

    private readonly Image[] regions = new Image[FaceRegions.RegionCount];
    private readonly Image[] borders = new Image[FaceRegions.RegionCount];
    private readonly List<Object> created = new List<Object>();
    private FaceRegions.Data data;
    private Rect uvBounds;

    protected override GradientDrSet Set => panel != null ? panel.FaceDr : null;
    protected override float FigureHeight => FaceHeight + 2f * FaceMargin;
    protected override string ItemLabel => "region";

    private float FaceWidth => FigureWidth - 2f * FaceMargin;
    private float FaceHeight => FaceWidth * uvBounds.height / uvBounds.width;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void Register()
    {
        ClassPanel.FaceControlFactory = Create;
    }

    private static void Create(ClassPanel owner)
    {
        if (owner == null || owner.container == null || owner.FaceDr == null) return;
        FaceRegions.Data regionData;
        try
        {
            regionData = FaceRunner.LoadRegions();
        }
        catch (Exception exception)
        {
            Debug.LogException(exception);
            return;
        }
        var root = new GameObject("FaceDrPanel", typeof(RectTransform));
        root.transform.SetParent(owner.container, false);
        var editor = root.AddComponent<FaceDrPanel>();
        editor.data = regionData;
        editor.uvBounds = MeshBounds(regionData);
        editor.Build(owner);
        owner.FaceDrRestored += editor.OnRestored;
    }

    /// <summary>UV rectangle of the face mesh (v downwards), padded</summary>
    private static Rect MeshBounds(FaceRegions.Data regionData)
    {
        float uMin = float.MaxValue, vMin = float.MaxValue, uMax = float.MinValue, vMax = float.MinValue;
        for (int i = 0; i < FaceRegions.MeshVertexCount; i++)
        {
            float u = regionData.VertexUv[2 * i], v = regionData.VertexUv[2 * i + 1];
            uMin = Mathf.Min(uMin, u);
            uMax = Mathf.Max(uMax, u);
            vMin = Mathf.Min(vMin, v);
            vMax = Mathf.Max(vMax, v);
        }
        return Rect.MinMaxRect(uMin - UvPadding, vMin - UvPadding, uMax + UvPadding, vMax + UvPadding);
    }

    protected override void BuildFigure()
    {
        var face = new GameObject("Face", typeof(RectTransform)).GetComponent<RectTransform>();
        face.SetParent(figure, false);
        face.anchorMin = face.anchorMax = new Vector2(0.5f, 0.5f);
        face.sizeDelta = new Vector2(FaceWidth, FaceHeight);

        // Signed distance of every region per mask texel (texels, negative inside). Texture rows go upwards, v goes downwards.
        int width = Mathf.CeilToInt(FaceWidth * TexelsPerPixel), height = Mathf.CeilToInt(FaceHeight * TexelsPerPixel);
        float texelsPerUv = width / uvBounds.width;
        int count = FaceRegions.RegionCount;
        var field = new float[width * height * count];
        var distances = new float[count];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                FaceRegions.Sample(data, uvBounds.xMin + (x + 0.5f) / texelsPerUv, uvBounds.yMax - (y + 0.5f) / texelsPerUv, distances);
                for (int r = 0; r < count; r++) field[(y * width + x) * count + r] = distances[r] * texelsPerUv;
            }

        var fill = new float[width * height];
        var border = new float[width * height];
        var borderLayer = new List<(int Region, Sprite Sprite, RectInt Box)>();
        for (int r = 0; r < count; r++)
        {
            for (int i = 0; i < fill.Length; i++)
            {
                float distance = field[i * count + r];
                fill[i] = Mathf.Clamp01(-distance - GapTexels + 0.5f);
                border[i] = fill[i] * Mathf.Clamp01(distance + GapTexels + BorderTexels + 0.5f);
            }
            if (!Bounds(fill, width, height, out RectInt box)) continue;
            regions[r] = RegionImage(face, r, MaskSprite(FaceRegions.RegionNames[r], fill, width, box), box, width, height);
            borderLayer.Add((r, MaskSprite(FaceRegions.RegionNames[r] + " border", border, width, box), box));
        }
        // Selection borders above all regions, so neighbours never cover them
        foreach (var (region, sprite, box) in borderLayer)
        {
            var image = Place(face, FaceRegions.RegionNames[region] + " selected", sprite, box, width, height);
            image.color = SelectedColor;
            image.raycastTarget = false;
            image.enabled = false;
            borders[region] = image;
        }

        // Person's left / right (the face looks at the viewer)
        FigureLabel("R", new Vector2(0.08f, 0.06f));
        FigureLabel("L", new Vector2(0.92f, 0.06f));
    }

    private Image RegionImage(RectTransform parent, int region, Sprite sprite, RectInt box, int width, int height)
    {
        var image = Place(parent, FaceRegions.RegionNames[region], sprite, box, width, height);
        // Clicks hit the region's shape, not its bounding box
        image.alphaHitTestMinimumThreshold = 0.5f;
        // A Button so regions can also be selected with keyboard / gamepad navigation
        var button = image.gameObject.AddComponent<Button>();
        button.transition = Selectable.Transition.None;
        button.targetGraphic = image;
        int index = region;
        button.onClick.AddListener(() => ToggleItem(index));
        return image;
    }

    private static Image Place(RectTransform parent, string name, Sprite sprite, RectInt box, int width, int height)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(Image));
        var rect = go.GetComponent<RectTransform>();
        rect.SetParent(parent, false);
        rect.anchorMin = new Vector2(box.xMin / (float)width, box.yMin / (float)height);
        rect.anchorMax = new Vector2(box.xMax / (float)width, box.yMax / (float)height);
        rect.offsetMin = rect.offsetMax = Vector2.zero;
        var image = go.GetComponent<Image>();
        image.sprite = sprite;
        return image;
    }

    /// <summary>Texels with alpha, plus one texel of padding</summary>
    private static bool Bounds(float[] alpha, int width, int height, out RectInt box)
    {
        int xMin = width, yMin = height, xMax = -1, yMax = -1;
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                if (alpha[y * width + x] <= 0f) continue;
                xMin = Math.Min(xMin, x);
                xMax = Math.Max(xMax, x);
                yMin = Math.Min(yMin, y);
                yMax = Math.Max(yMax, y);
            }
        if (xMax < 0)
        {
            box = default;
            return false;
        }
        xMin = Math.Max(0, xMin - 1);
        yMin = Math.Max(0, yMin - 1);
        xMax = Math.Min(width - 1, xMax + 1);
        yMax = Math.Min(height - 1, yMax + 1);
        box = new RectInt(xMin, yMin, xMax - xMin + 1, yMax - yMin + 1);
        return true;
    }

    /// <summary>White sprite with the mask as alpha (the Image colour tints it). The texture stays readable for the alpha hit test.</summary>
    private Sprite MaskSprite(string name, float[] alpha, int width, RectInt box)
    {
        var pixels = new Color32[box.width * box.height];
        for (int y = 0; y < box.height; y++)
            for (int x = 0; x < box.width; x++)
                pixels[y * box.width + x] = new Color32(255, 255, 255, (byte)Mathf.RoundToInt(alpha[(box.y + y) * width + box.x + x] * 255f));
        var texture = new Texture2D(box.width, box.height, TextureFormat.RGBA32, false)
        {
            name = name, filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp
        };
        texture.SetPixels32(pixels);
        texture.Apply(false, false);
        var sprite = Sprite.Create(texture, new Rect(0, 0, box.width, box.height), new Vector2(0.5f, 0.5f), 100f, 0, SpriteMeshType.FullRect);
        sprite.name = name;
        created.Add(texture);
        created.Add(sprite);
        return sprite;
    }

    protected override void RefreshFigure()
    {
        for (int r = 0; r < regions.Length; r++)
        {
            if (regions[r] == null) continue;
            regions[r].color = DrColor(r);
            borders[r].enabled = selected[r];
        }
    }

    private void OnDestroy()
    {
        if (panel != null) panel.FaceDrRestored -= OnRestored;
        foreach (var item in created)
            if (item != null) Destroy(item);
        created.Clear();
    }
}
