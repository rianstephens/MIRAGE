using System;

/// <summary>
/// Picks detections from candidate rows on the CPU: rows with a score of at least the minimum, highest score first, greedy class-agnostic
/// non-maximum suppression (NMS) by IoU of their corner boxes, at most a maximum count. The YOLO runners read their candidate rows back
/// asynchronously and select here. Inference Engine runs <c>Functional.NMS</c> on the CPU inside the schedule, which stalls the main
/// thread until the whole model has finished on the GPU, and its GPU TopK costs more than the pose model itself.
/// </summary>
public sealed class CandidateSelector
{
    private int[] order = Array.Empty<int>();
    private float[] keys = Array.Empty<float>();

    /// <summary>
    /// Selects from <paramref name="count"/> rows of <paramref name="rows"/> with <paramref name="stride"/> values each, laid out as
    /// x1, y1, x2, y2, score, ... An <paramref name="iouThreshold"/> of 1 or more keeps overlapping rows (NMS-free heads).
    /// Writes the row indices to <paramref name="picked"/> in descending score order and returns how many were picked.
    /// </summary>
    public int Select(float[] rows, int count, int stride, float minScore, float iouThreshold, int maximum, int[] picked)
    {
        if (rows == null || picked == null || stride < 5) throw new ArgumentException("rows need at least x1, y1, x2, y2, score");
        count = Math.Min(count, rows.Length / stride);
        maximum = Math.Min(maximum, picked.Length);
        if (order.Length < count) { order = new int[count]; keys = new float[count]; }
        int candidates = 0;
        for (int r = 0; r < count; r++)
        {
            float score = rows[r * stride + 4];
            if (!(score >= minScore)) continue; // also rejects NaN
            order[candidates] = r;
            keys[candidates] = -score;
            candidates++;
        }
        Array.Sort(keys, order, 0, candidates);
        int kept = 0;
        bool suppress = iouThreshold < 1f;
        for (int c = 0; c < candidates && kept < maximum; c++)
        {
            int row = order[c];
            if (suppress)
            {
                bool overlaps = false;
                for (int k = 0; k < kept && !overlaps; k++) overlaps = Iou(rows, row * stride, picked[k] * stride) > iouThreshold;
                if (overlaps) continue;
            }
            picked[kept++] = row;
        }
        return kept;
    }

    /// <summary>Intersection over union of the corner boxes at offsets <paramref name="a"/> and <paramref name="b"/></summary>
    public static float Iou(float[] rows, int a, int b)
    {
        float w = Math.Min(rows[a + 2], rows[b + 2]) - Math.Max(rows[a], rows[b]);
        float h = Math.Min(rows[a + 3], rows[b + 3]) - Math.Max(rows[a + 1], rows[b + 1]);
        if (w <= 0f || h <= 0f) return 0f;
        float intersection = w * h;
        float areaA = Math.Max(0f, rows[a + 2] - rows[a]) * Math.Max(0f, rows[a + 3] - rows[a + 1]);
        float areaB = Math.Max(0f, rows[b + 2] - rows[b]) * Math.Max(0f, rows[b + 3] - rows[b + 1]);
        float union = areaA + areaB - intersection;
        return union > 0f ? intersection / union : 0f;
    }
}
