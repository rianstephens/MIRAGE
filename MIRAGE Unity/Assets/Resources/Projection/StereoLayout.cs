using System;

/// <summary>
/// Layout of the stereo frame (Mono/Stereo choice, <see cref="MirageResolution"/>, <see cref="QuestPassthroughCameraInput"/>): the
/// images of both headset cameras are stacked, the left camera in the bottom half (rows 0 .. h-1, v 0..0.5) and the right camera in
/// the top half. Stacking keeps the per-eye images landscape-shaped for the square model inputs (side by side would halve the width
/// each eye gets in YOLO's letterbox). Without Unity types, so it can be checked outside Unity (Tests/Validate-Projection.ps1).
/// </summary>
public static class StereoLayout
{
    /// <summary>Eye index of a surface seen by both eyes (mono)</summary>
    public const int BothEyes = -1;
    public const int LeftEye = 0, RightEye = 1;

    /// <summary>UV rectangle of an eye's image in the frame; mono (or <see cref="BothEyes"/>) is the whole frame</summary>
    public static void EyeRect(int eye, bool stereo, out float x, out float y, out float width, out float height)
    {
        x = 0f;
        width = 1f;
        if (!stereo || eye < 0)
        {
            y = 0f;
            height = 1f;
            return;
        }
        height = 0.5f;
        y = eye == RightEye ? 0.5f : 0f;
    }

    /// <summary>Frame height (pixels or mask texels) that holds images of <paramref name="eyeHeight"/></summary>
    public static int FrameHeight(int eyeHeight, bool stereo) => stereo ? 2 * eyeHeight : eyeHeight;

    /// <summary>Height of one eye's image in a frame of <paramref name="frameHeight"/></summary>
    public static int EyeHeight(int frameHeight, bool stereo) => stereo ? frameHeight / 2 : frameHeight;

    /// <summary>Number of eye images stacked in the frame, from the UV height of one eye's rectangle (1 = mono, 0.5 = stereo)</summary>
    public static int Bands(float eyeRectHeight) => Math.Max(1, (int)Math.Round(1.0 / Math.Max(0.01, eyeRectHeight)));

    /// <summary>Eye image (band) of row <paramref name="row"/> of <paramref name="rows"/>; same integer formula as PassthroughPatchMask.compute</summary>
    public static int Band(int row, int rows, int bands) => bands <= 1 || rows <= 0 ? 0 : row * bands / rows;
}
