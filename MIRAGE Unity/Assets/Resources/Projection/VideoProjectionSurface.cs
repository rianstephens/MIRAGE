using System;
using UnityEngine;

/// <summary>
/// Surface that shows the MIRAGE output in the 3D scene. Two modes:
///  - Sphere (default): the image is spread evenly over angles on a sphere section in front of the viewer transform. Suits video
///    from a fixed camera (CAVE, windshield); a pinhole camera image is misplaced between centre and edges by this spread.
///  - Camera rays (<see cref="ConfigureCameraRays"/>, used by <see cref="QuestPassthroughCameraInput"/>): one vertex per ray of the
///    headset camera, from its lens model, at the distance where the ray met the real surroundings (<see cref="SetRayDistances"/>).
///    The viewer transform is the camera pose of the displayed frame, so each eye sees every pixel where the camera saw it.
/// In stereo each eye has its own surface (<see cref="CreateEyeCopy"/>): it shows its eye's part of the frame (<see cref="UvRect"/>,
/// <see cref="StereoLayout"/>) and is drawn only for that eye (<see cref="Eye"/>, MIRAGE/FeatheredProjection with single-pass
/// instanced stereo).
/// </summary>
[RequireComponent(typeof(MeshFilter))]
[RequireComponent(typeof(MeshRenderer))]
public class VideoProjectionSurface : MonoBehaviour
{
    [SerializeField] private float fieldOfViewDegrees = 78f;
    [SerializeField] private int segments = 32;
    [SerializeField] private float aspectRatio = 16f/9f;
    [SerializeField] private float viewingDistanceMeters = 1f; // Distance from viewer to projection center
    [SerializeField] private Transform viewerTransform;
    [SerializeField] private RenderTexture renderTexture;
    [SerializeField] private Material projectionMaterial;

    private Mesh projectionMesh;
    private static readonly int UvRectId = Shader.PropertyToID("_UvRect");
    private static readonly int EyeId = Shader.PropertyToID("_Eye");
    private Vector4 uvRect = new Vector4(0f, 0f, 1f, 1f);
    private int eye = StereoLayout.BothEyes;
    private MaterialPropertyBlock eyeBlock;

    private float compensation;
    // Camera-ray mode: unit ray per vertex in the frame of the viewer transform (CameraRayGeometry layout); null = sphere mode
    private Vector3[] cameraRays;
    private Vector3[] rayVertices;
    private void Start()
    {
        if (projectionMesh == null)
        {
            GenerateProjectionMesh();
        }
        SetupMaterial();
        UpdateProjectionTransform();
    }

    private void OnValidate()
    {
        if (!gameObject.activeInHierarchy) return;
        if (cameraRays != null) { UpdateProjectionTransform(); return; } // the camera-ray mesh comes from the camera at runtime
        
        GenerateProjectionMesh();
        UpdateProjectionTransform();
        
        // Update material in editor
        #if UNITY_EDITOR
        if (!Application.isPlaying)
        {
            SetupMaterial();
        }
        #endif
    }

    public RenderTexture RenderTexture => renderTexture;

    /// <summary>Horizontal field of view the image is spread over (degrees)</summary>
    public float FieldOfViewDegrees => fieldOfViewDegrees;

    /// <summary>Shows another texture (e.g. a runtime render texture with the resolution of the pipeline, see MirageResolution)</summary>
    public void SetRenderTexture(RenderTexture texture)
    {
        renderTexture = texture;
        var meshRenderer = GetComponent<MeshRenderer>();
        if (Application.isPlaying && meshRenderer != null && meshRenderer.sharedMaterial != null && meshRenderer.sharedMaterial != projectionMaterial)
            meshRenderer.sharedMaterial.mainTexture = texture; // the instance created by SetupMaterial
    }

    /// <summary>Distance of the sphere from the viewer (m); in camera-ray mode the distance of rays without a measured distance</summary>
    public float ViewingDistanceMeters => viewingDistanceMeters;

    /// <summary>True after <see cref="ConfigureCameraRays"/></summary>
    public bool UsesCameraRays => cameraRays != null;

    /// <summary>Part of the texture this surface shows (x, y, width, height in UV); the whole texture unless stereo</summary>
    public Vector4 UvRect => uvRect;

    /// <summary>Eye that sees this surface: <see cref="StereoLayout.BothEyes"/>, <see cref="StereoLayout.LeftEye"/> or <see cref="StereoLayout.RightEye"/></summary>
    public int Eye => eye;

    /// <summary>Shows only <paramref name="rect"/> (UV x, y, width, height) of the texture, to <paramref name="eyeIndex"/> only (-1 = both eyes)</summary>
    public void SetEyeView(int eyeIndex, Vector4 rect)
    {
        eye = eyeIndex;
        uvRect = rect;
        var meshRenderer = GetComponent<MeshRenderer>();
        if (meshRenderer == null) return;
        // A property block survives the material instance created in Start and is merged with the mask's (PassthroughPatchMask)
        if (eyeBlock == null) eyeBlock = new MaterialPropertyBlock();
        meshRenderer.GetPropertyBlock(eyeBlock);
        eyeBlock.SetVector(UvRectId, uvRect);
        eyeBlock.SetFloat(EyeId, eye);
        meshRenderer.SetPropertyBlock(eyeBlock);
    }

    /// <summary>Places the surface with another viewer transform (in camera-ray mode: the camera pose of the displayed frame)</summary>
    public void SetViewer(Transform viewer)
    {
        viewerTransform = viewer;
        UpdateProjectionTransform();
    }

    /// <summary>
    /// A new surface with the settings, material, texture and renderer setup of this one, placed by <paramref name="viewer"/> (e.g. for
    /// the other eye in stereo). Gets a <see cref="PassthroughPatchMask"/> if this surface has one.
    /// </summary>
    public VideoProjectionSurface CreateEyeCopy(string name, Transform viewer)
    {
        var copy = new GameObject(name);
        copy.SetActive(false); // components are configured before Awake/OnEnable run
        copy.layer = gameObject.layer;
        copy.transform.SetParent(transform.parent, false);
        copy.AddComponent<MeshFilter>();
        var meshRenderer = copy.AddComponent<MeshRenderer>();
        if (TryGetComponent(out MeshRenderer source))
        {
            meshRenderer.shadowCastingMode = source.shadowCastingMode;
            meshRenderer.receiveShadows = source.receiveShadows;
            meshRenderer.sortingLayerID = source.sortingLayerID;
            meshRenderer.sortingOrder = source.sortingOrder;
        }
        var surface = copy.AddComponent<VideoProjectionSurface>();
        surface.fieldOfViewDegrees = fieldOfViewDegrees;
        surface.segments = segments;
        surface.aspectRatio = aspectRatio;
        surface.viewingDistanceMeters = viewingDistanceMeters;
        surface.viewerTransform = viewer;
        surface.renderTexture = renderTexture;
        surface.projectionMaterial = projectionMaterial;
        if (TryGetComponent(out PassthroughPatchMask mask)) copy.AddComponent<PassthroughPatchMask>().Pipeline = mask.Pipeline;
        copy.SetActive(true);
        return surface;
    }

    /// <summary>Sets the field of view and aspect ratio at runtime (e.g. from the intrinsics of a head-mounted camera) and rebuilds the sphere mesh</summary>
    public void Configure(float horizontalFieldOfViewDegrees, float aspect)
    {
        cameraRays = null;
        fieldOfViewDegrees = Mathf.Clamp(horizontalFieldOfViewDegrees, 1f, 179.9f);
        aspectRatio = Mathf.Max(0.01f, aspect);
        GenerateProjectionMesh();
        UpdateProjectionTransform();
    }

    /// <summary>
    /// Camera-ray mode: shows the image on a grid of camera rays, (columns + 1) x (rows + 1) unit directions in the frame of the
    /// viewer transform, row-major from the bottom left of the image (<see cref="CameraRayGeometry"/>). All rays start at the
    /// viewing distance; <see cref="SetRayDistances"/> moves them to measured distances.
    /// </summary>
    public void ConfigureCameraRays(Vector3[] unitRays, int columns, int rows)
    {
        if (unitRays == null || columns < 1 || rows < 1 || unitRays.Length != (columns + 1) * (rows + 1))
            throw new ArgumentException("Camera-ray mode needs (columns + 1) x (rows + 1) rays.");
        var meshFilter = GetComponent<MeshFilter>();
        if (projectionMesh == null) projectionMesh = new Mesh { name = "ProjectionMesh" };
        projectionMesh.Clear();
        cameraRays = (Vector3[])unitRays.Clone();
        rayVertices = new Vector3[cameraRays.Length];
        var uvs = new Vector2[cameraRays.Length];
        for (int y = 0; y <= rows; y++)
        for (int x = 0; x <= columns; x++)
        {
            CameraRayGeometry.VertexUv(x, y, columns, rows, out float u, out float v);
            uvs[y * (columns + 1) + x] = new Vector2(u, v);
        }
        // Horizontal field of view along the middle row, used to convert degrees to image pixels (PassthroughPatchMask)
        int middle = rows / 2 * (columns + 1);
        fieldOfViewDegrees = Vector3.Angle(cameraRays[middle], cameraRays[middle + columns]);
        SetRayDistances(null);
        projectionMesh.uv = uvs;
        projectionMesh.triangles = CameraRayGeometry.Triangles(columns, rows);
        if (meshFilter != null) meshFilter.sharedMesh = projectionMesh;
        UpdateProjectionTransform();
    }

    /// <summary>
    /// Camera-ray mode: distance (m) along each ray, same layout as the rays. Null, a wrong length or values &lt;= 0 use the
    /// viewing distance.
    /// </summary>
    public void SetRayDistances(float[] distances)
    {
        if (cameraRays == null || projectionMesh == null) return;
        bool usable = distances != null && distances.Length == cameraRays.Length;
        for (int i = 0; i < cameraRays.Length; i++)
            rayVertices[i] = cameraRays[i] * (usable && distances[i] > 0f ? distances[i] : viewingDistanceMeters);
        projectionMesh.vertices = rayVertices;
        projectionMesh.RecalculateBounds();
    }

    /// <summary>Re-places the surface in front of the viewer transform; call after moving the viewer (e.g. a head-mounted camera)</summary>
    public void UpdateProjectionTransform()
    {
        if (viewerTransform == null) return;
        if (cameraRays != null)
        {
            // The rays start at the camera: the surface takes the camera pose itself
            transform.SetPositionAndRotation(viewerTransform.position, viewerTransform.rotation);
            return;
        }

        compensation = CalculateDistanceCompensation();
        if (fieldOfViewDegrees == 180f) Debug.LogError("Field of view cannot be exactly 180 degrees, use 179.9 instead");
        bool flipDirection = fieldOfViewDegrees > 180f;
        
        // Position the surface viewingDistanceMeters in front of the viewer
        // Add compensation distance to maintain correct FOV at edges
        Vector3 offset = viewerTransform.forward * (viewingDistanceMeters + compensation);
        transform.position = viewerTransform.position + (flipDirection ? -offset : offset);
        
        // Match the viewer's rotation, flip if FOV > 180
        transform.rotation = flipDirection ? 
            viewerTransform.rotation * Quaternion.Euler(0, 180f, 0) : 
            viewerTransform.rotation;
    }

    private void GenerateProjectionMesh()
    {
        float fovRadians = fieldOfViewDegrees * Mathf.Deg2Rad;
        float sphereRadius = CalculateSphereRadius();
        
        // Calculate vertical FOV based on horizontal FOV and aspect ratio
        float verticalFov = 2f * Mathf.Atan(Mathf.Tan(fovRadians * 0.5f) / aspectRatio);
        
        if (projectionMesh == null)
        {
            projectionMesh = new Mesh();
            projectionMesh.name = "ProjectionMesh";
        }
        else
        {
            projectionMesh.Clear();
        }

        MeshFilter meshFilter = GetComponent<MeshFilter>();
        if (meshFilter == null) return;

        int verticalSegments = segments;
        int horizontalSegments = segments;

        Vector3[] vertices = new Vector3[(verticalSegments + 1) * (horizontalSegments + 1)];
        Vector2[] uvs = new Vector2[vertices.Length];
        int[] triangles = new int[verticalSegments * horizontalSegments * 6];

        float halfHorizontalFov = fovRadians * 0.5f;
        float halfVerticalFov = verticalFov * 0.5f;
        float segmentHorizontalAngle = fovRadians / horizontalSegments;
        
        for (int v = 0; v <= verticalSegments; v++)
        {
            float verticalPercent = v / (float)verticalSegments;
            float verticalAngle = -halfVerticalFov + verticalFov * verticalPercent;
            
            for (int h = 0; h <= horizontalSegments; h++)
            {
                int index = v * (horizontalSegments + 1) + h;
                float horizontalAngle = -halfHorizontalFov + h * segmentHorizontalAngle;
                
                // Create vertex on sphere surface without additional radius scaling
                Vector3 vertex = new Vector3(
                    Mathf.Sin(horizontalAngle) * Mathf.Cos(verticalAngle) * sphereRadius,
                    Mathf.Sin(verticalAngle) * sphereRadius,
                    Mathf.Cos(horizontalAngle) * Mathf.Cos(verticalAngle) * sphereRadius
                );

                vertices[index] = vertex;
                uvs[index] = new Vector2(h / (float)horizontalSegments, verticalPercent);
            }
        }

        int triIndex = 0;
        for (int v = 0; v < verticalSegments; v++)
        {
            for (int h = 0; h < horizontalSegments; h++)
            {
                int current = v * (horizontalSegments + 1) + h;
                int next = current + horizontalSegments + 1;

                triangles[triIndex++] = current;
                triangles[triIndex++] = next;
                triangles[triIndex++] = current + 1;

                triangles[triIndex++] = next;
                triangles[triIndex++] = next + 1;
                triangles[triIndex++] = current + 1;
            }
        }

        // Modify vertices to be centered at local zero
        Vector3 centerOffset = new Vector3(0, 0, sphereRadius);
        for (int i = 0; i < vertices.Length; i++)
        {
            vertices[i] -= centerOffset;
        }

        projectionMesh.vertices = vertices;
        projectionMesh.triangles = triangles;
        projectionMesh.uv = uvs;
        projectionMesh.RecalculateNormals();

        meshFilter.sharedMesh = projectionMesh;
    }

    private float CalculateSphereRadius()
    {
        float fovRadians = fieldOfViewDegrees * Mathf.Deg2Rad;
        
        // Calculate sphere radius based on viewing distance and FOV
        // Using the formula: R = d / cos(FOV/2)
        // This ensures the surface curves properly while maintaining the correct viewing distance
        return viewingDistanceMeters / Mathf.Cos(fovRadians * 0.5f);
    }

    private float CalculateDistanceCompensation()
    {
        float fovRadians = fieldOfViewDegrees * Mathf.Deg2Rad;
        float sphereRadius = CalculateSphereRadius();
        
        // Calculate the actual distance to the edge point on the curved surface
        float edgeAngle = fovRadians * 0.5f;
        float curvedEdgeDistance = sphereRadius * Mathf.Cos(edgeAngle);
        
        // Calculate the desired distance based on the target FOV
        float desiredEdgeDistance = viewingDistanceMeters / Mathf.Cos(edgeAngle);
        
        // Return the additional distance needed
        return desiredEdgeDistance - curvedEdgeDistance;
    }

    private Vector3 CalculateViewerPosition()
    {
        if (viewerTransform == null)
            return new Vector3(0, 0, -viewingDistanceMeters);
            
        return viewerTransform.position;
    }

    private Quaternion CalculateViewerRotation()
    {
        if (viewerTransform == null)
            return Quaternion.identity;
            
        return viewerTransform.rotation;
    }

    public void OnDrawGizmos()
    {
        Vector3 viewerPos = CalculateViewerPosition();
        Quaternion viewerRot = CalculateViewerRotation();
        bool flipDirection = fieldOfViewDegrees > 180f;

        // Draw viewer position
        Gizmos.color = Color.green;
        Gizmos.DrawSphere(viewerPos, 0.1f);
        
        float halfFov = fieldOfViewDegrees * 0.5f;
        float totalDistance = viewingDistanceMeters + compensation;

        // Apply the flip rotation if needed
        Quaternion finalRotation = flipDirection ? 
            viewerRot * Quaternion.Euler(0, 180f, 0) : 
            viewerRot;

        // Draw uncompensated viewing angles (yellow)
        Gizmos.color = Color.yellow;
        Vector3 leftRay = finalRotation * Quaternion.Euler(0, -halfFov, 0) * Vector3.forward * viewingDistanceMeters;
        Vector3 rightRay = finalRotation * Quaternion.Euler(0, halfFov, 0) * Vector3.forward * viewingDistanceMeters;
        Vector3 centerRay = finalRotation * Vector3.forward * viewingDistanceMeters;
        
        // Draw compensated viewing angles (cyan)
        Gizmos.color = Color.cyan;
        Vector3 leftRayComp = finalRotation * Quaternion.Euler(0, -halfFov, 0) * Vector3.forward * totalDistance;
        Vector3 rightRayComp = finalRotation * Quaternion.Euler(0, halfFov, 0) * Vector3.forward * totalDistance;
        Vector3 centerRayComp = finalRotation * Vector3.forward * totalDistance;
        
        Gizmos.DrawRay(viewerPos, leftRayComp);
        Gizmos.DrawRay(viewerPos, rightRayComp);
        Gizmos.DrawRay(viewerPos, centerRayComp);
        
        // Draw uncompensated intersection points (red)
        Gizmos.color = Color.red;
        Gizmos.DrawSphere(viewerPos + leftRay, 0.05f);
        Gizmos.DrawSphere(viewerPos + rightRay, 0.05f);
        Gizmos.DrawSphere(viewerPos + centerRay, 0.05f);

        // Draw compensated intersection points (blue)
        Gizmos.color = Color.blue;
        Gizmos.DrawSphere(viewerPos + leftRayComp, 0.05f);
        Gizmos.DrawSphere(viewerPos + rightRayComp, 0.05f);
        Gizmos.DrawSphere(viewerPos + centerRayComp, 0.05f);
    }

    private void SetupMaterial()
    {
        MeshRenderer renderer = GetComponent<MeshRenderer>();
        if (renderer == null || renderTexture == null || projectionMaterial == null) return;

        #if UNITY_EDITOR
        if (!Application.isPlaying)
        {
            // In editor, use the projection material directly
            renderer.sharedMaterial = projectionMaterial;
            renderer.sharedMaterial.mainTexture = renderTexture;
            return;
        }
        #endif

        // In play mode, create a unique instance
        Material materialInstance = new Material(projectionMaterial);
        materialInstance.mainTexture = renderTexture;
        renderer.material = materialInstance;
    }
}
