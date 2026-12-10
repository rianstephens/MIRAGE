using System;
using System.Linq;
using System.Reflection;
using UnityEngine;
using UnityEngine.Assemblies;

/// <summary>
/// Distances along rays to the real surroundings, from Meta's environment raycasting (MRUK <c>EnvironmentRaycastManager</c>, based
/// on the Depth API of Quest 3 / 3S). Used by <see cref="QuestPassthroughCameraInput"/> to place each part of the camera image at
/// the distance where the camera saw it. Over Meta Horizon Link it needs "Spatial Data over Meta Quest Link" in the Link app
/// (Settings > Developer). The depth map includes hands and arms. MRUK is resolved by name, so the project compiles without it.
/// </summary>
public sealed class EnvironmentDepthRays
{
    public enum Result { Hit, Miss, NotReady }

    // MRUK 207 declares the raycaster in namespace Meta.XR; the second name covers other MRUK versions
    private static readonly string[] ManagerTypeNames = { "Meta.XR.EnvironmentRaycastManager", "Meta.XR.MRUtilityKit.EnvironmentRaycastManager" };
    private static readonly string[] HitTypeNames = { "Meta.XR.EnvironmentRaycastHit", "Meta.XR.MRUtilityKit.EnvironmentRaycastHit" };

    /// <summary>Human readable state for UI and logs</summary>
    public string Status { get; private set; } = "Off";
    public bool IsActive => manager != null;

    private Behaviour manager;
    private MethodInfo raycast;
    private FieldInfo statusField, pointField;
    private object hitStatus, notReadyStatus;
    private readonly object[] arguments = new object[3];

    /// <summary>Adds the MRUK raycaster below <paramref name="host"/>; poses are in <paramref name="trackingSpace"/> (the XR camera's parent)</summary>
    public bool Start(Transform host, Transform trackingSpace)
    {
        Stop();
        Type type = Find(ManagerTypeNames), hitType = Find(HitTypeNames);
        if (type == null || hitType == null)
            return Fail("MRUK environment raycasting not found (com.meta.xr.mrutilitykit; looked for " + string.Join(", ", ManagerTypeNames) + ")");
        if (!(type.GetProperty("IsSupported", BindingFlags.Public | BindingFlags.Static)?.GetValue(null) is bool supported))
            return Fail("MRUK EnvironmentRaycastManager.IsSupported not found (API changed?)");
        if (!supported)
            return Fail("No depth: turn on 'Spatial Data over Meta Quest Link' in the Link app (Settings > Developer), restart Unity");
        raycast = type.GetMethod("Raycast", new[] { typeof(Ray), hitType.MakeByRefType(), typeof(float) });
        statusField = hitType.GetField("status");
        pointField = hitType.GetField("point");
        if (raycast == null || statusField == null || pointField == null) return Fail("MRUK EnvironmentRaycastManager.Raycast not found (API changed?)");
        hitStatus = Enum.Parse(statusField.FieldType, "Hit");
        notReadyStatus = Enum.Parse(statusField.FieldType, "NotReady");

        // Configure on an inactive object so the tracking space is set before the raycaster starts
        var holder = new GameObject("Environment depth raycaster (MIRAGE)");
        holder.SetActive(false);
        holder.transform.SetParent(host, false);
        manager = (Behaviour)holder.AddComponent(type);
        type.GetField("CustomTrackingSpace", BindingFlags.Public | BindingFlags.Instance)?.SetValue(manager, trackingSpace);
        holder.SetActive(true);
        Status = "Depth: waiting for the raycaster";
        return true;
    }

    /// <summary>Distance (m) along the ray from <paramref name="origin"/> to the first real surface within <paramref name="maxDistance"/></summary>
    public Result Cast(Vector3 origin, Vector3 direction, float maxDistance, out float distance)
    {
        distance = 0f;
        if (manager == null) return Result.NotReady;
        arguments[0] = new Ray(origin, direction);
        arguments[1] = null;
        arguments[2] = maxDistance;
        try { raycast.Invoke(manager, arguments); }
        catch (TargetInvocationException exception)
        {
            Status = "Depth raycast failed: " + exception.InnerException?.Message;
            return Result.Miss;
        }
        object status = statusField.GetValue(arguments[1]);
        if (status.Equals(notReadyStatus)) return Result.NotReady;
        if (!status.Equals(hitStatus)) return Result.Miss;
        distance = Vector3.Dot((Vector3)pointField.GetValue(arguments[1]) - origin, direction.normalized);
        return distance > 0f ? Result.Hit : Result.Miss;
    }

    /// <summary>Sets the status shown in the UI (the caller knows hits and timing)</summary>
    public void Report(string status) => Status = status;

    public void Stop()
    {
        if (manager != null) UnityEngine.Object.Destroy(manager.gameObject);
        manager = null;
        Status = "Off";
    }

    private bool Fail(string message)
    {
        Status = message;
        Debug.LogWarning("[MIRAGE DEPTH] " + message);
        return false;
    }

    private static Type Find(string[] fullNames) => fullNames
        .SelectMany(name => CurrentAssemblies.GetLoadedAssemblies().Select(assembly => assembly.GetType(name, false)))
        .FirstOrDefault(found => found != null);
}
