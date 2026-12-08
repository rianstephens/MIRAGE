#ifndef SEGMENTATION_COMMON_INCLUDED
#define SEGMENTATION_COMMON_INCLUDED

struct ClassSettings {
    int classId;
    float minRange;
    float maxRange;
    float4 color;
    float width; // effect width in pixels, 0 = unused (see PostProcessorSetting.Width)
};

StructuredBuffer<ClassSettings> selectedClasses;
int selectedClassesCount;
int _UseDepthFilter;
int _DepthObjectCapacity;
StructuredBuffer<float> objectDepths;

// Colour written to the effect overlay. The overlays (Pipeline.CreateTexture) are sRGB render textures. Reading a texture in a compute
// shader returns linear colour (hardware sRGB decode), but a random-write store keeps the value as given, and every later read (UI,
// headset, patch mask) decodes it again. A frame colour stored without encoding is therefore decoded twice and shows darker
// (linear 0.216 became 0.038 on Direct3D 12). PostProcessor sets _OutputIsSrgb from the overlay's sRGB flag.
int _OutputIsSrgb;

float3 OutputColor(float3 linearColor)
{
    [branch] if (_OutputIsSrgb == 0) return linearColor;
    float3 c = saturate(linearColor);
    return lerp(1.055 * pow(c, 1.0 / 2.4) - 0.055, c * 12.92, step(c, 0.0031308));
}

float ReadObjectDepth(int objectId)
{
    float value = -1.0;
    [branch] if (objectId >= 0 && objectId < _DepthObjectCapacity) value = objectDepths[objectId];
    return value;
}

bool IsDepthInRange(float depth, float minimum, float maximum)
{
    return _UseDepthFilter == 0 || (isfinite(depth) && depth > 0 && depth >= minimum && depth <= maximum);
}

// Class codes: plain YOLO class IDs (< PART_BASE) or body parts of a person: part * PART_BASE + classId (see BodyParts.cs)
// A setting with a plain class ID matches the whole class including its body parts,
// a setting with a body part ID only matches exactly that body part.
#define PART_BASE 1000

// YOLO class of a class code (-1 for background, which never matches a setting)
int BaseClassOf(int classCode)
{
    return classCode < 0 ? -1 : (int)((uint)classCode % (uint)PART_BASE);
}

bool ClassMatches(int settingId, int pixelCode)
{
    return settingId >= PART_BASE ? settingId == pixelCode : settingId == BaseClassOf(pixelCode);
}

bool IsClassSelected(int classIndex)
{
    for (int i = 0; i < selectedClassesCount; i++)
    {
        if (ClassMatches(selectedClasses[i].classId, classIndex))
            return true;
    }
    return false;
}

bool IsClassSelected(int classId, float depth)
{
    for (int i = 0; i < selectedClassesCount; i++)
    {
        if (ClassMatches(selectedClasses[i].classId, classId))
        {
            if (IsDepthInRange(depth, selectedClasses[i].minRange, selectedClasses[i].maxRange))
            {
                return true;
            }
        }
    }
    return false;
}

// Index of the setting that applies to a class code and depth, -1 if none
int FindSettingIndex(int classId, float depth)
{
    // Body part settings are more specific than whole class settings, so they take precedence (first pass).
    // Without body part codes this behaves exactly like before.
    if (classId >= PART_BASE)
    {
        for (int i = 0; i < selectedClassesCount; i++)
        {
            if (selectedClasses[i].classId == classId &&
                IsDepthInRange(depth, selectedClasses[i].minRange, selectedClasses[i].maxRange))
                return i;
        }
    }

    int baseClass = BaseClassOf(classId);
    for (int j = 0; j < selectedClassesCount; j++)
    {
        if (selectedClasses[j].classId < PART_BASE && selectedClasses[j].classId == baseClass &&
            IsDepthInRange(depth, selectedClasses[j].minRange, selectedClasses[j].maxRange))
            return j;
    }
    return -1;
}

float4 GetColorForClassAndDepth(int classId, float depth)
{
    int index = FindSettingIndex(classId, depth);
    return index >= 0 ? selectedClasses[index].color : float4(0, 0, 0, 0);
}

float GetWidthForClassAndDepth(int classId, float depth)
{
    int index = FindSettingIndex(classId, depth);
    return index >= 0 ? selectedClasses[index].width : 0;
}

// ---------------------------------------------------------------- Bone-gradient DR (PoseRunner, BoneDrField.compute)
// Per pixel of the segmentation output: x = opacity DR (0-1), y = blur DR (0-1), z = outline width (px), w = 1 for a posed person.
// _BoneDrActive is set per effect by PostProcessor.BindBoneField (1 only while the bones use this effect).
// Effects combine it with their class settings: the stronger DR wins. Bone DR only applies to person pixels.
StructuredBuffer<float4> _BoneDrField;
int _BoneDrActive;

#define BONE_PERSON_CLASS 0           // BodyParts.PersonClassId
#define BONE_MAX_BLUR_SIGMA 16.0      // RegionDr.MaxBlurSigma
#define BONE_MAX_BLUR_RADIUS 30       // RegionDr.MaxBlurRadius
#define BONE_MIN_BLUR_SIGMA 0.3       // below this a Gaussian is visually the identity
#define BONE_MIN_OUTLINE_PX 0.5
#define BONE_OUTLINE_FADE_PX 3.0      // a bone outline narrower than this is drawn translucent, so it grows in without popping

bool IsBoneDrPixel(int objectId, int classCode)
{
    return _BoneDrActive != 0 && objectId >= 0 && BaseClassOf(classCode) == BONE_PERSON_CLASS;
}

float4 ReadBoneDr(int outputIndex)
{
    float4 value = float4(0, 0, 0, 0);
    [branch] if (_BoneDrActive != 0) value = _BoneDrField[outputIndex];
    return value;
}

#endif
