using System.Collections.Generic;

/// <summary>
/// Bone-gradient DR edited in the UI: one <see cref="RegionDr"/> (opacity, blur, outline) per bone of <see cref="Skeleton"/> and the
/// fade. Stored in presets as <see cref="MiragePresetBones"/>; applied through <see cref="PoseRunner.SetBoneDr"/>.
/// </summary>
public sealed class BoneDrSet : GradientDrSet
{
    public BoneDrSet() : base(Skeleton.BoneNames, Skeleton.MinFade, Skeleton.MaxFade, Skeleton.DefaultFade) { }

    public RegionDr[] Bones => Items;

    public MiragePresetBones ToPreset()
    {
        var preset = new MiragePresetBones { fade = Fade, items = new List<MiragePresetBone>() };
        for (int b = 0; b < Bones.Length; b++)
        {
            if (Bones[b].IsIdentity) continue;
            preset.items.Add(new MiragePresetBone
            {
                bone = Skeleton.BoneNames[b], opacity = Bones[b].Opacity, blur = Bones[b].Blur, outline = Bones[b].OutlinePx
            });
        }
        return preset;
    }

    /// <summary>Restore from a preset; bones that are not listed get no DR</summary>
    public void Load(MiragePresetBones preset)
    {
        Clear(preset != null ? preset.fade : Skeleton.DefaultFade);
        if (preset?.items == null) return;
        foreach (var item in preset.items)
            if (item != null) SetItem(item.bone, item.opacity, item.blur, item.outline);
    }

    /// <summary>DR per bone in bone order for <see cref="PoseRunner.SetBoneDr"/>. All zero for a null preset.</summary>
    public static BoneDrValue[] ToValues(MiragePresetBones preset)
    {
        var set = new BoneDrSet();
        set.Load(preset);
        return set.ToValues();
    }

    public static bool HasDr(MiragePresetBones preset)
    {
        if (preset?.items == null) return false;
        foreach (var item in preset.items)
            if (item != null && (item.opacity > 0f || item.blur > 0f || item.outline > 0f)) return true;
        return false;
    }
}
