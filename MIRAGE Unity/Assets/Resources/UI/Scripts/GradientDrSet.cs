using System;

/// <summary>
/// Gradient DR edited in the UI: one <see cref="RegionDr"/> (opacity, blur, outline) per item and the fade. Items are the bones of
/// <see cref="Skeleton"/> (<see cref="BoneDrSet"/>) or the face regions of <see cref="FaceRegions"/> (<see cref="FaceDrSet"/>).
/// </summary>
public abstract class GradientDrSet
{
    public readonly RegionDr[] Items;
    private readonly string[] names;
    private readonly float minFade, maxFade, defaultFade;

    /// <summary>Part of each item used for the gradient into its neighbours (min-1, 1 = from item centre to item centre)</summary>
    public float Fade { get; private set; }

    protected GradientDrSet(string[] names, float minFade, float maxFade, float defaultFade)
    {
        this.names = names;
        this.minFade = minFade;
        this.maxFade = maxFade;
        this.defaultFade = defaultFade;
        Fade = defaultFade;
        Items = new RegionDr[names.Length];
        for (int i = 0; i < Items.Length; i++) Items[i] = new RegionDr();
    }

    public int Count => Items.Length;
    public string Name(int index) => names[index];
    public float MinFade => minFade;
    public float MaxFade => maxFade;

    public bool IsIdentity
    {
        get
        {
            foreach (var item in Items) if (!item.IsIdentity) return false;
            return true;
        }
    }

    public void SetFade(float fade)
    {
        if (float.IsNaN(fade)) fade = defaultFade;
        Fade = (float)(Math.Round(Math.Min(maxFade, Math.Max(minFade, fade)) * 1000.0) / 1000.0);
    }

    /// <summary>No DR on any item, default fade</summary>
    protected void Clear(float fade)
    {
        foreach (var item in Items)
        {
            item.Set(0f, 0f);
            item.SetOutline(0f);
        }
        SetFade(fade);
    }

    /// <summary>Sets the DR of the item with this name; unknown names are ignored</summary>
    protected void SetItem(string name, float opacity, float blur, float outline)
    {
        int index = name != null ? Array.IndexOf(names, name) : -1;
        if (index < 0) return;
        Items[index].Set(opacity, blur);
        Items[index].SetOutline(outline);
    }

    /// <summary>
    /// DR per item in item order for the runners. Blur is the blur effect's sigma for this strength (as for body regions), expressed
    /// as 0-1 of the strongest blur.
    /// </summary>
    public BoneDrValue[] ToValues()
    {
        var values = new BoneDrValue[Items.Length];
        for (int i = 0; i < values.Length; i++)
            values[i] = new BoneDrValue(Items[i].Opacity, RegionDr.BlurSigma(Items[i].Blur) / RegionDr.MaxBlurSigma, Items[i].OutlinePx);
        return values;
    }
}
