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

    /// <summary>
    /// Restore from a preset; bones that are not listed get no DR. Presets without hand and foot bones (saved before they were separate
    /// bones, when the forearms covered the hands and the shins the feet) give each hand the DR of its forearm and each foot that of its shin.
    /// </summary>
    public void Load(MiragePresetBones preset)
    {
        Clear(preset != null ? preset.fade : Skeleton.DefaultFade);
        if (preset?.items == null) return;
        bool hasEnds = false;
        foreach (var item in preset.items)
        {
            if (item == null) continue;
            SetItem(item.bone, item.opacity, item.blur, item.outline);
            int bone = Skeleton.BoneIndex(item.bone);
            hasEnds |= bone == Skeleton.LeftHand || bone == Skeleton.RightHand || bone == Skeleton.LeftFoot || bone == Skeleton.RightFoot;
        }
        if (hasEnds) return;
        foreach (var (end, limb) in new[] { (Skeleton.LeftHand, Skeleton.LeftForearm), (Skeleton.RightHand, Skeleton.RightForearm),
                                            (Skeleton.LeftFoot, Skeleton.LeftShin), (Skeleton.RightFoot, Skeleton.RightShin) })
        {
            Bones[end].Set(Bones[limb].Opacity, Bones[limb].Blur);
            Bones[end].SetOutline(Bones[limb].OutlinePx);
        }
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
