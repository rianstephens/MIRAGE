using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR;

/// <summary>
/// Minimal controller access for operating the MIRAGE UI in a headset (Quest Touch / Touch Plus over Link, OpenXR).
/// Uses the generic XR input API (UnityEngine.XR.InputDevices), so it needs no SDK-specific rig, only an enabled OpenXR
/// controller interaction profile (Oculus Touch / Meta Quest Touch Plus). Poses are in tracking space; they are converted
/// to world space with the parent of the XR camera (the rig's camera offset), the same space the head pose uses.
/// </summary>
public static class XRControllerInput
{
    private static readonly List<InputFeatureUsage> usages = new List<InputFeatureUsage>();
    private static readonly Dictionary<string, (InputFeatureUsage<Vector3> position, InputFeatureUsage<Quaternion> rotation, bool aim)> poseUsages =
        new Dictionary<string, (InputFeatureUsage<Vector3>, InputFeatureUsage<Quaternion>, bool)>();

    public static bool IsXRActive => XRSettings.isDeviceActive;

    /// <summary>Pointing ray of the right controller (left if the right one is not tracked), in world space</summary>
    public static bool TryGetRay(out Ray ray, out XRNode hand)
    {
        foreach (var node in new[] { XRNode.RightHand, XRNode.LeftHand })
        {
            if (TryGetRay(node, out ray)) { hand = node; return true; }
        }
        ray = default;
        hand = XRNode.RightHand;
        return false;
    }

    public static bool TryGetRay(XRNode node, out Ray ray)
    {
        ray = default;
        var device = InputDevices.GetDeviceAtXRNode(node);
        if (!device.isValid) return false;
        if (device.TryGetFeatureValue(CommonUsages.isTracked, out bool tracked) && !tracked) return false;
        var pose = PoseUsages(device);
        if (!device.TryGetFeatureValue(pose.position, out Vector3 position) || !device.TryGetFeatureValue(pose.rotation, out Quaternion rotation))
            return false;
        // The grip pose points along the handle; tilt it down to approximate the aim pose if the runtime does not expose that
        if (!pose.aim) rotation *= Quaternion.Euler(45f, 0f, 0f);
        Transform space = Camera.main != null ? Camera.main.transform.parent : null;
        Vector3 origin = space != null ? space.TransformPoint(position) : position;
        Vector3 direction = (space != null ? space.rotation : Quaternion.identity) * rotation * Vector3.forward;
        ray = new Ray(origin, direction);
        return true;
    }

    /// <summary>Trigger of the given controller pressed</summary>
    public static bool Trigger(XRNode node)
    {
        var device = InputDevices.GetDeviceAtXRNode(node);
        if (!device.isValid) return false;
        if (device.TryGetFeatureValue(CommonUsages.triggerButton, out bool pressed) && pressed) return true;
        return device.TryGetFeatureValue(CommonUsages.trigger, out float value) && value > 0.6f;
    }

    /// <summary>Primary face button of the given controller pressed: X on the left controller, A on the right one</summary>
    public static bool PrimaryButton(XRNode node)
    {
        var device = InputDevices.GetDeviceAtXRNode(node);
        return device.isValid && device.TryGetFeatureValue(CommonUsages.primaryButton, out bool pressed) && pressed;
    }

    /// <summary>Open/close button: B on the right controller or the menu button (☰) on the left controller</summary>
    public static bool MenuButton()
    {
        var right = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);
        var left = InputDevices.GetDeviceAtXRNode(XRNode.LeftHand);
        return (right.isValid && right.TryGetFeatureValue(CommonUsages.secondaryButton, out bool b) && b) ||
               (left.isValid && left.TryGetFeatureValue(CommonUsages.menuButton, out bool menu) && menu);
    }

    /// <summary>The aim ("pointer") pose if the runtime exposes it, else the grip ("device") pose</summary>
    private static (InputFeatureUsage<Vector3> position, InputFeatureUsage<Quaternion> rotation, bool aim) PoseUsages(InputDevice device)
    {
        string key = device.name + device.characteristics;
        if (poseUsages.TryGetValue(key, out var cached)) return cached;
        var result = (CommonUsages.devicePosition, CommonUsages.deviceRotation, false);
        usages.Clear();
        if (device.TryGetFeatureUsages(usages))
        {
            InputFeatureUsage<Vector3>? position = null;
            InputFeatureUsage<Quaternion>? rotation = null;
            foreach (var usage in usages)
            {
                string name = usage.name.ToLowerInvariant();
                if (!name.Contains("pointer") && !name.Contains("aim")) continue;
                if (usage.type == typeof(Vector3) && name.Contains("position")) position = usage.As<Vector3>();
                if (usage.type == typeof(Quaternion) && (name.Contains("rotation") || name.Contains("orientation"))) rotation = usage.As<Quaternion>();
            }
            if (position.HasValue && rotation.HasValue) result = (position.Value, rotation.Value, true);
        }
        poseUsages[key] = result;
        return result;
    }
}
