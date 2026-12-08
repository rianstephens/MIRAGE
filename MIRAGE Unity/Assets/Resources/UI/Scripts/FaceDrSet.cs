using System.Collections.Generic;

/// <summary>
/// Face-gradient DR edited in the UI: one <see cref="RegionDr"/> (opacity, blur, outline) per face region of <see cref="FaceRegions"/>
/// and the fade. Stored in presets as <see cref="MiragePresetFace"/>; applied through <see cref="FaceRunner.SetFaceDr"/>.
/// </summary>
public sealed class FaceDrSet : GradientDrSet
{
    public FaceDrSet() : base(FaceRegions.RegionNames, FaceRegions.MinFade, FaceRegions.MaxFade, FaceRegions.DefaultFade) { }

    public RegionDr[] Regions => Items;

    public MiragePresetFace ToPreset()
    {
        var preset = new MiragePresetFace { fade = Fade, items = new List<MiragePresetFaceRegion>() };
        for (int r = 0; r < Regions.Length; r++)
        {
            if (Regions[r].IsIdentity) continue;
            preset.items.Add(new MiragePresetFaceRegion
            {
                region = FaceRegions.RegionNames[r], opacity = Regions[r].Opacity, blur = Regions[r].Blur, outline = Regions[r].OutlinePx
            });
        }
        return preset;
    }

    /// <summary>Restore from a preset; regions that are not listed get no DR</summary>
    public void Load(MiragePresetFace preset)
    {
        Clear(preset != null ? preset.fade : FaceRegions.DefaultFade);
        if (preset?.items == null) return;
        foreach (var item in preset.items)
            if (item != null) SetItem(item.region, item.opacity, item.blur, item.outline);
    }

    /// <summary>DR per region in region order for <see cref="FaceRunner.SetFaceDr"/>. All zero for a null preset.</summary>
    public static BoneDrValue[] ToValues(MiragePresetFace preset)
    {
        var set = new FaceDrSet();
        set.Load(preset);
        return set.ToValues();
    }

    public static bool HasDr(MiragePresetFace preset)
    {
        if (preset?.items == null) return false;
        foreach (var item in preset.items)
            if (item != null && (item.opacity > 0f || item.blur > 0f || item.outline > 0f)) return true;
        return false;
    }
}
