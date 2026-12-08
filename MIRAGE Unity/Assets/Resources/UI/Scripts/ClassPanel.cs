using System;
using System.Collections;
using System.Collections.Generic;
using TMPro;
using UnityEngine;

public class ClassPanel : MonoBehaviour
{
    /// <summary>
    /// Creates the opacity/blur control of a body region panel. Registered by <c>OpacityBlurGraph</c>,
    /// which keeps the UI widget out of this class.
    /// </summary>
    public static Action<ClassPanel> RegionControlFactory;

    /// <summary>Creates the skeleton editor of the bone-gradient card. Registered by <c>BoneDrPanel</c>.</summary>
    public static Action<ClassPanel> BoneControlFactory;

    /// <summary>Creates the face editor of the face-gradient card. Registered by <c>FaceDrPanel</c>.</summary>
    public static Action<ClassPanel> FaceControlFactory;

    // The factories are not reset for Fast Enter Play Mode: they only point to static methods (no scene state), and the widgets register
    // them at SubsystemRegistration, the same phase a reset would run in, in an unspecified order (a reset could remove them).

    public ClassSetting ClassSetting;
    public TMP_Text classNameText;

    public Transform container;

    public Transform popupPosition;

    public List<EffectPanel> effectPanels;

    /// <summary>Opacity + blur setting if this panel is a body region (set by the 2D graph instead of effect panels), else null</summary>
    public RegionDr Dr { get; private set; }

    /// <summary>Raised when <see cref="Dr"/> was changed from code (preset load), so the graph can redraw</summary>
    public event Action DrRestored;

    /// <summary>DR per bone if this panel is the bone-gradient card (pose model), else null</summary>
    public BoneDrSet BoneDr { get; private set; }

    /// <summary>Raised when <see cref="BoneDr"/> was changed from code (preset load), so the editor can redraw</summary>
    public event Action BoneDrRestored;

    /// <summary>DR per face region if this panel is the face-gradient card (face landmark model), else null</summary>
    public FaceDrSet FaceDr { get; private set; }

    /// <summary>Raised when <see cref="FaceDr"/> was changed from code (preset load), so the editor can redraw</summary>
    public event Action FaceDrRestored;

    public void Initialize(ClassSetting setting) {
        ClassSetting = setting;
        if (classNameText != null)
            classNameText.text = setting.IsBodyPart || setting.IsBoneCard || setting.IsFaceCard ? "Person: " + setting.ClassName : setting.ClassName;
        if (effectPanels == null) effectPanels = new List<EffectPanel>();
        if (setting.IsBoneCard && BoneDr == null)
        {
            BoneDr = new BoneDrSet();
            BoneControlFactory?.Invoke(this);
        }
        else if (setting.IsFaceCard && FaceDr == null)
        {
            FaceDr = new FaceDrSet();
            FaceControlFactory?.Invoke(this);
        }
        else if (setting.IsBodyPart && Dr == null)
        {
            Dr = new RegionDr();
            RegionControlFactory?.Invoke(this);
        }
    }

    public void RestoreDr(IEnumerable<MiragePresetEffect> effects) {
        if (Dr == null) return;
        Dr.Load(effects);
        DrRestored?.Invoke();
    }

    public void RestoreBoneDr(MiragePresetBones bones) {
        if (BoneDr == null) return;
        BoneDr.Load(bones);
        BoneDrRestored?.Invoke();
    }

    public void RestoreFaceDr(MiragePresetFace face) {
        if (FaceDr == null) return;
        FaceDr.Load(face);
        FaceDrRestored?.Invoke();
    }

    public void AddEffectPanel(EffectPanel effectPanel) {
        if (effectPanels == null) effectPanels = new List<EffectPanel>();
        if (effectPanel == null || effectPanels.Contains(effectPanel)) return;
        effectPanels.Add(effectPanel);
        effectPanel.Initialize(this);
    }

    public void RemoveEffectPanel(EffectPanel effectPanel) {
        effectPanels.Remove(effectPanel);
    }


    public void OnAddEffectButtonPress() {
        // Body regions, bones and face regions are controlled by their own editors only
        if (Dr != null || BoneDr != null || FaceDr != null) return;
        if (EffectSelectorPanel.Instance != null) EffectSelectorPanel.Instance.SwitchClassPanel(this);
    }
}
