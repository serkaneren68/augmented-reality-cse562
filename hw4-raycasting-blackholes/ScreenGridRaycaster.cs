using UnityEngine;
using UnityEngine.InputSystem;
using System.IO;

/// <summary>
/// A ray tracer that simulates the gravitational lensing effect of a black hole
/// using the Newtonian approximation of gravity for bending light rays.
/// </summary>
public class BlackHoleRayTracer : MonoBehaviour
{
    // --- Scene References ---
    [Header("Scene References")]
    public Camera cam;
    public Transform gravityCenter; // The position of the Black Hole / mass center

    // --- General Relativity Settings ---
    [Header("Gravitational Lensing Settings")]
    [Tooltip("The mass parameter determining the strength of the gravitational field (M).")]
    public float mass = 150f;
    [Tooltip("Maximum length (distance) for a ray to travel before stopping.")]
    public float maxRayLength = 100f;
    [Tooltip("Number of steps to divide the ray length for discrete bending calculation.")]
    public int bendSteps = 60;
    [Tooltip("Radius within which gravity influences the ray's path.")]
    public float effectRadius = 60f;
    [Tooltip("The radius of the event horizon (Schwarzschild radius).")]
    public float eventHorizon = 3f;

    // --- Debug Visuals ---
    [Header("Debug Visuals")]
    [Tooltip("Toggle to draw debug rays in the Scene view.")]
    public bool showDebugRays = true;
    [Tooltip("Draws a debug ray every N pixels (Higher number = fewer rays = better performance).")]
    public int debugRayDensity = 60;

    // --- Render Texture ---
    [Header("Render Texture")]
    public int texWidth = 640;
    public int texHeight = 480;
    private Texture2D renderTex;

    // --- Input ---
    [Header("Input")]
    public Key renderKey = Key.Space;

    // --- Internal State ---
    private float timeStep = 0.02f; // Time/integration step used in ApplyGravity

    void Start()
    {
        if (cam == null) cam = Camera.main;

        // Initialize the Render Texture
        renderTex = new Texture2D(texWidth, texHeight, TextureFormat.RGB24, false);
        renderTex.filterMode = FilterMode.Point;
    }

    void Update()
    {
        // Check for render key press
        if (Keyboard.current != null && Keyboard.current[renderKey].wasPressedThisFrame)
        {
            Debug.Log("Rendering process started...");
            RenderFrame();
            renderTex.Apply(); // Apply changes to the texture
            Debug.Log("Rendering completed.");

            // Save the resulting texture to a file
            SaveTextureAsPNG();
        }
    }

    /// <summary>
    /// Performs the ray tracing for one frame, iterating over all pixels.
    /// </summary>
    void RenderFrame()
    {
        if (cam == null || gravityCenter == null) return;

        // Find all active lights in the scene
        Light[] sceneLights = FindObjectsByType<Light>(FindObjectsSortMode.None);
        float stepLen = maxRayLength / bendSteps; // Length of each integration step

        for (int y = 0; y < texHeight; y++)
        {
            for (int x = 0; x < texWidth; x++)
            {
                // Convert pixel coordinates (x, y) to normalized screen coordinates (u, v)
                float u = (x + 0.5f) / texWidth;
                float v = (y + 0.5f) / texHeight;

                // Create a ray from the camera through the screen point
                Vector3 screenPoint = new Vector3(u * Screen.width, v * Screen.height, 0f);
                Ray ray = cam.ScreenPointToRay(screenPoint);

                Vector3 pos = ray.origin;
                Vector3 dir = ray.direction.normalized;

                // Determine if a debug ray should be drawn for this pixel
                bool drawDebug = showDebugRays && (x % debugRayDensity == 0) && (y % debugRayDensity == 0);

                bool hitSomething = false;

                // --- Ray Integration Loop (Bending) ---
                for (int i = 0; i < bendSteps; i++)
                {
                    // Draw debug rays in the scene view
                    if (drawDebug)
                    {
                        // Red lines show the ray's trajectory and bending over 20 seconds
                        Debug.DrawRay(pos, dir * stepLen, Color.red, 20f);
                    }

                    Vector3 toCenter = gravityCenter.position - pos;
                    float r = toCenter.magnitude;

                    // Event Horizon Check
                    if (r < eventHorizon)
                    {
                        // Ray has crossed the event horizon, set pixel to black
                        renderTex.SetPixel(x, y, Color.black);
                        hitSomething = true;
                        break;
                    }

                    // Apply Gravitational Bending
                    ApplyGravity(ref dir, toCenter, r);

                    // Check for Collision with scene geometry (Raycast)
                    if (Physics.Raycast(pos, dir, out RaycastHit hit, stepLen))
                    {
                        // Apply simple Lambertian shading for color
                        Color pixelColor = SampleLambert(hit.point, hit.normal, hit.collider, sceneLights);
                        renderTex.SetPixel(x, y, pixelColor);
                        hitSomething = true;
                        break;
                    }

                    // Advance the ray position
                    pos += dir * stepLen;
                }
                // --- End of Integration Loop ---

                // If the ray did not hit anything and did not cross the horizon
                if (!hitSomething)
                {
                    // Treat background as black (space)
                    renderTex.SetPixel(x, y, Color.black);
                }
            }
        }
    }

    /// <summary>
    /// Modifies the ray direction based on the approximate gravitational force.
    /// This is a simplified Newtonian approach for light bending.
    /// </summary>
    /// <param name="dir">The current direction of the ray (modified by reference).</param>
    /// <param name="toCenter">Vector from ray position to the gravity center.</param>
    /// <param name="distance">Distance from the ray to the gravity center.</param>
    void ApplyGravity(ref Vector3 dir, Vector3 toCenter, float distance)
    {
        // Ignore gravity if outside the defined effect radius
        if (distance > effectRadius) return;

        // Calculate gravity strength (Inverse Square Law approximation: G*M/r^2)
        // Ensure distance is not zero to prevent division by zero
        float gravity = mass / Mathf.Max(distance * distance, 0.001f);

        // Add a smooth falloff/fade effect outside the main mass area
        float fade = Mathf.Clamp01(1f - (distance / effectRadius));
        gravity *= fade;

        // Calculate the magnitude of the turn (clamped to prevent instability)
        float maxTurnPerStep = 0.5f;
        float turn = Mathf.Min(gravity * timeStep, maxTurnPerStep);

        Vector3 gDir = toCenter.normalized; // Direction of gravity (towards center)

        // Find the component of gDir that is perpendicular to the current ray direction (dir)
        // This is the acceleration vector responsible for bending the light.
        Vector3 perp = (gDir - Vector3.Dot(gDir, dir) * dir).normalized;

        // Apply the turn (deflection) to the ray's direction
        if (perp != Vector3.zero)
            dir = (dir + perp * turn).normalized;
    }

    /// <summary>
    /// Applies simple Lambertian (diffuse) shading to determine the hit point color.
    /// Includes a basic shadow check (hard shadows).
    /// </summary>
    /// <returns>The calculated final color of the pixel.</returns>
    Color SampleLambert(Vector3 hitPoint, Vector3 normal, Collider hitCollider, Light[] lights)
    {
        // Get the material's albedo color
        Color albedo = Color.white;
        Renderer rend = hitCollider.GetComponent<Renderer>();
        if (rend != null && rend.material.HasProperty("_Color"))
            albedo = rend.material.GetColor("_Color");

        Color finalColor = Color.black;
        // Bias the shadow ray origin slightly off the surface to avoid self-shadowing
        Vector3 biasPoint = hitPoint + normal * 0.01f;

        // Iterate over all scene lights
        foreach (Light L in lights)
        {
            Vector3 toLight = (L.transform.position - hitPoint).normalized;
            float distToLight = Vector3.Distance(L.transform.position, hitPoint);

            // Shadow Raycast: Check if the hit point is occluded from the light
            // Note: This shadow ray is NOT bent by gravity, which is a simplification.
            if (Physics.Raycast(biasPoint, toLight, out RaycastHit shadowHit, distToLight))
            {
                // Check if the hit object is the light source itself (should not cast shadow)
                if (shadowHit.collider.gameObject != L.gameObject)
                    continue; // Skip lighting calculation (in shadow)
            }

            // Lambert's Cosine Law: Illumination is proportional to the cosine of the angle
            float NdotL = Mathf.Max(0f, Vector3.Dot(normal, toLight));
            // Accumulate light contribution: Albedo * Light_Color * Intensity * N.L
            finalColor += albedo * L.color * (L.intensity * NdotL);
        }

        return finalColor;
    }

    /// <summary>
    /// Draws the resulting render texture to a small area of the screen GUI.
    /// </summary>
    void OnGUI()
    {
        if (renderTex != null)
            // Display the texture at position (10, 10) with 2x scale
            GUI.DrawTexture(new Rect(10, 10, texWidth * 2, texHeight * 2), renderTex);
    }

    /// <summary>
    /// Encodes the internal render texture to PNG format and saves it to the project folder.
    /// </summary>
    void SaveTextureAsPNG()
    {
        if (renderTex == null)
        {
            Debug.LogError("Render texture is null and cannot be saved!");
            return;
        }

        try
        {
            // 1. Convert Texture2D to PNG byte array
            byte[] bytes = renderTex.EncodeToPNG();

            // 2. Generate file path with a unique timestamp
            // Application.dataPath points to the Assets folder. Go up one level (../) to the Project folder.
            string timestamp = System.DateTime.Now.ToString("yyyyMMdd_HHmmss");
            string fileName = $"BlackHoleRender_{timestamp}.png";
            string filePath = Path.Combine(Application.dataPath, "..", fileName);

            // 3. Write bytes to the file system
            File.WriteAllBytes(filePath, bytes);

            Debug.Log($"PNG successfully saved to: {filePath}");

            // Editor-only: Refresh the Asset Database to show the new file immediately in the Unity Editor
#if UNITY_EDITOR
            UnityEditor.AssetDatabase.Refresh();
#endif
        }
        catch (System.Exception e)
        {
            Debug.LogError($"An error occurred during PNG file saving: {e.Message}");
        }
    }
}