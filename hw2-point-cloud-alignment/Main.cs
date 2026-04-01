/*
 * POINT CLOUD REGISTRATION - USAGE GUIDE
 * 
 * 1. SETUP:
 *    - Add this script to your Unity project
 *    - Create an empty GameObject
 *    - Attach this script as a component to the GameObject
 * 
 * 2. MATH.NET NUMERICS INSTALLATION:
 *    Method 1 - NuGet for Unity (Recommended):
 *      a) Open Unity Package Manager
 *      b) Select "Add package from git URL"
 *      c) https://github.com/GlitchEnzo/NuGetForUnity.git?path=/src/NuGetForUnity
 *      d) Go to NuGet > Manage NuGet Packages
 *      e) Search for "MathNet.Numerics" and install (v5.0.0 or higher)
 *    
 *    Method 2 - Manual DLL:
 *      a) Download from https://www.nuget.org/packages/MathNet.Numerics
 *      b) Open the .nupkg file as a .zip
 *      c) Locate MathNet.Numerics.dll under lib/netstandard2.0/
 *      d) Copy it into the Assets/Plugins folder
 * 
 * 3. FILE PREPARATION:
 *    - Place your point cloud files inside the Assets folder
 *    - Format: num_pts x1 x2 ... xn y1 y2 ... yn z1 z2 ... zn
 *    - Set file names in the Inspector
 * 
 * 4. PARAMETER SETTINGS:
 *    - Max Iterations: Number of RANSAC iterations (e.g., 1000)
 *    - Inlier Threshold: Max distance between two points (e.g., 0.1)
 *    - Use SVD: Enable for real SVD computation
 * 
 * 5. RUNNING:
 *    Method 1 - From Inspector:
 *      a) Call OnLoadFilesButtonClick()
 *      b) Call OnAlignButtonClick()
 *      c) Toggle visualization using OnToggleVisualizationButtonClick()
 *    
 *    Method 2 - UI Buttons (optional):
 *      - Create a Canvas
 *      - Add buttons and bind functions to OnClick events
 * 
 * 6. VISUALIZATION:
 *    - Red: Point set P (reference)
 *    - Blue: Original Q point set
 *    - Green: Aligned Q point set
 *    - Yellow lines: Transformation movement
 * 
 * 7. RESULTS:
 *    - You can view transformation parameters in the Console
 *    - Rotation matrix, Translation vector, Euler angles
 *    - Number of inliers
 */

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Double;
using TMPro;

public class PointCloudRegistration : MonoBehaviour
{
    // --- DATA STRUCTURES ---
    public class PointSet
    {
        public List<Vector3> points;
        public int count;

        public PointSet(List<Vector3> pts)
        {
            points = pts;
            count = pts.Count;
        }
    }

    public class Transformation
    {
        public Matrix4x4 rotationMatrix;
        public Vector3 translation;
        public Quaternion rotation;

        public Vector3 TransformPoint(Vector3 point)
        {
            // Computes R * P + T
            return rotationMatrix.MultiplyPoint3x4(point) + translation;
        }
    }

    public class RANSACResult
    {
        public Transformation bestTransform;
        public int inlierCount;
        public List<int> inlierIndices;
        public float error;
    }

    float[] ParseLine(string line)
    {
        string[] parts = line.Split(' ');
        float[] vals = new float[parts.Length];
        for (int i = 0; i < parts.Length; i++)
            vals[i] = float.Parse(parts[i]);
        return vals;
    }

    // --- PARAMETER VARIABLES ---
    [Header("Dosya Yolları")]
    public string pointSetPFile = "pointset_p.txt";
    public string pointSetQFile = "pointset_q.txt";

    [Header("RANSAC Parametreleri")]
    public int maxIterations = 1000;
    public float inlierThreshold = 0.1f;
    public bool useSVD = true; // Use real SVD?

    [Header("Görselleştirme")]
    public bool showOriginal = true;
    public bool showAligned = true;
    public bool showMovementLines = false;

    [Header("Görselleştirme Ayarları")]
    public float pointSize = 0.05f;
    public Material pointMaterial; // Optional: custom material
    public bool useGameObjects = true; // Create GameObjects (visible in Game View)

    // --- DATA VARIABLES ---
    [HideInInspector] public PointSet pointSetP;
    [HideInInspector] public PointSet pointSetQ;
    [HideInInspector] public PointSet transformedQ;
    [HideInInspector] public Transformation finalTransformation;

    // GameObjects for visualization
    private GameObject pPointsParent;
    private GameObject qPointsParent;
    private GameObject transformedPointsParent;
    private GameObject linesParent;

    [Header("UI")]
    public TextMeshProUGUI infoText;

    // ========================================
    // FILE LOADING FUNCTIONS
    // ========================================

    /// <summary>
    /// Reads point cloud data from file.
    /// Format:
    /// num_pts
    /// x1 x2 ... xn
    /// y1 y2 ... yn
    /// z1 z2 ... zn
    /// </summary>
    public PointSet LoadPointCloudFromFile(string filePath)
    {
        try
        {
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            // Read file
            string fullPath = Path.Combine(Application.dataPath, filePath);
            string[] lines = File.ReadAllLines(fullPath);

            if (lines.Length < 4)
            {
                Debug.LogError($"Dosya formatı hatalı: {filePath} (En az 4 satır olmalı)");
                return null;
            }

            // First line: number of points
            int numPts = int.Parse(lines[0].Trim());
            Debug.Log($"Nokta sayısı: {numPts}");

            // Second line: X coordinates
            string[] xValues = lines[1].Split(new char[] { ' ', '\t' },
                                             StringSplitOptions.RemoveEmptyEntries);

            // Third line: Y coordinates
            string[] yValues = lines[2].Split(new char[] { ' ', '\t' },
                                             StringSplitOptions.RemoveEmptyEntries);

            // Fourth line: Z coordinates
            string[] zValues = lines[3].Split(new char[] { ' ', '\t' },
                                             StringSplitOptions.RemoveEmptyEntries);

            // Check: all lines must have the same number of values
            if (xValues.Length != numPts || yValues.Length != numPts || zValues.Length != numPts)
            {
                Debug.LogError($"Koordinat sayıları eşleşmiyor! X:{xValues.Length}, Y:{yValues.Length}, Z:{zValues.Length}, Beklenen:{numPts}");
                return null;
            }

            // Create Vector3 list
            List<Vector3> points = new List<Vector3>();

            for (int i = 0; i < numPts; i++)
            {
                float x = float.Parse(xValues[i], inv);
                float y = float.Parse(yValues[i], inv);
                float z = float.Parse(zValues[i], inv);

                points.Add(new Vector3(x, y, z));
            }

            Debug.Log($"{filePath} dosyasından {points.Count} nokta yüklendi");
            Debug.Log($"İlk nokta örneği: {points[0]}");

            return new PointSet(points);
        }
        catch (Exception e)
        {
            Debug.LogError($"Dosya okuma hatası ({filePath}): {e.Message}");
            return null;
        }
    }


    // ========================================
    // RANSAC AND ALIGNMENT FUNCTIONS
    // ========================================

    /// <summary>
    /// Finds the best transformation using the RANSAC algorithm.
    /// </summary>
    public RANSACResult PerformRANSAC(PointSet P, PointSet Q)
    {
        RANSACResult bestResult = new RANSACResult();
        bestResult.inlierCount = 0;
        bestResult.error = float.MaxValue;

        Debug.Log($"RANSAC başlıyor: {maxIterations} iterasyon, threshold: {inlierThreshold}");

        // Permutations for 6 combinations
        int[][] permutations = new int[][]
        {
            new int[] { 0, 1, 2 },
            new int[] { 0, 2, 1 },
            new int[] { 1, 0, 2 },
            new int[] { 1, 2, 0 },
            new int[] { 2, 0, 1 },
            new int[] { 2, 1, 0 }
        };

        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            // Select 3 random points from P
            List<int> pIndices = SelectRandomThreePoints(P.count);
            Vector3[] pPoints = new Vector3[]
            {
                P.points[pIndices[0]],
                P.points[pIndices[1]],
                P.points[pIndices[2]]
            };

            // Select 3 random points from Q
            List<int> qIndices = SelectRandomThreePoints(Q.count);
            Vector3[] qPoints = new Vector3[]
            {
                Q.points[qIndices[0]],
                Q.points[qIndices[1]],
                Q.points[qIndices[2]]
            };

            // Try all 6 combinations
            for (int p = 0; p < permutations.Length; p++)
            {
                int[] perm = permutations[p];

                // Compute transformation for this combination
                Transformation transform = ComputeRigidTransformation(
                    pPoints[0], pPoints[1], pPoints[2],
                    qPoints[perm[0]], qPoints[perm[1]], qPoints[perm[2]]
                );

                if (transform == null)
                    continue;

                // Count inliers
                List<int> inliers;
                int inlierCount = CountInliers(P, Q, transform, inlierThreshold, out inliers);

                // Update best result
                if (inlierCount > bestResult.inlierCount)
                {
                    bestResult.bestTransform = transform;
                    bestResult.inlierCount = inlierCount;
                    bestResult.inlierIndices = inliers;

                    Debug.Log($"Yeni en iyi sonuç! İterasyon: {iteration}, Kombinasyon: {p}, Inlier: {inlierCount}/{P.count}");
                }
            }

            // Show progress every 100 iterations
            if (iteration % 100 == 0)
            {
                Debug.Log($"İterasyon {iteration}/{maxIterations}, Şu anki en iyi inlier: {bestResult.inlierCount}");
            }
        }

        Debug.Log($"RANSAC tamamlandı! En iyi inlier sayısı: {bestResult.inlierCount}/{P.count}");
        return bestResult;
    }

    /// <summary>
    /// Selects 3 random point indices.
    /// </summary>
    private List<int> SelectRandomThreePoints(int maxIndex)
    {
        List<int> indices = new List<int>();
        HashSet<int> selected = new HashSet<int>();

        while (selected.Count < 3)
        {
            int randomIndex = UnityEngine.Random.Range(0, maxIndex);
            if (selected.Add(randomIndex))
            {
                indices.Add(randomIndex);
            }
        }

        return indices;
    }

    /// <summary>
    /// Computes R and T from 3 point pairs (method taught in class).
    /// </summary>
    public Transformation ComputeRigidTransformation(
        Vector3 p1, Vector3 p2, Vector3 p3,
        Vector3 q1, Vector3 q2, Vector3 q3)
    {
        // Compute centroids
        List<Vector3> pPoints = new List<Vector3> { p1, p2, p3 };
        List<Vector3> qPoints = new List<Vector3> { q1, q2, q3 };

        Vector3 centroidP = ComputeCentroid(pPoints);
        Vector3 centroidQ = ComputeCentroid(qPoints);

        // Normalize points by subtracting the centroid
        Vector3 p1_centered = p1 - centroidP;
        Vector3 p2_centered = p2 - centroidP;
        Vector3 p3_centered = p3 - centroidP;

        Vector3 q1_centered = q1 - centroidQ;
        Vector3 q2_centered = q2 - centroidQ;
        Vector3 q3_centered = q3 - centroidQ;

        // Compute H matrix: H = Σ(p_i * q_i^T)
        Matrix4x4 H = Matrix4x4.zero;

        // p1_centered * q1_centered^T
        H.m00 += p1_centered.x * q1_centered.x;
        H.m01 += p1_centered.x * q1_centered.y;
        H.m02 += p1_centered.x * q1_centered.z;
        H.m10 += p1_centered.y * q1_centered.x;
        H.m11 += p1_centered.y * q1_centered.y;
        H.m12 += p1_centered.y * q1_centered.z;
        H.m20 += p1_centered.z * q1_centered.x;
        H.m21 += p1_centered.z * q1_centered.y;
        H.m22 += p1_centered.z * q1_centered.z;

        // p2_centered * q2_centered^T
        H.m00 += p2_centered.x * q2_centered.x;
        H.m01 += p2_centered.x * q2_centered.y;
        H.m02 += p2_centered.x * q2_centered.z;
        H.m10 += p2_centered.y * q2_centered.x;
        H.m11 += p2_centered.y * q2_centered.y;
        H.m12 += p2_centered.y * q2_centered.z;
        H.m20 += p2_centered.z * q2_centered.x;
        H.m21 += p2_centered.z * q2_centered.y;
        H.m22 += p2_centered.z * q2_centered.z;

        // p3_centered * q3_centered^T
        H.m00 += p3_centered.x * q3_centered.x;
        H.m01 += p3_centered.x * q3_centered.y;
        H.m02 += p3_centered.x * q3_centered.z;
        H.m10 += p3_centered.y * q3_centered.x;
        H.m11 += p3_centered.y * q3_centered.y;
        H.m12 += p3_centered.y * q3_centered.z;
        H.m20 += p3_centered.z * q3_centered.x;
        H.m21 += p3_centered.z * q3_centered.y;
        H.m22 += p3_centered.z * q3_centered.z;

        // Compute R from SVD
        Matrix4x4 R = ComputeRotationFromSVD(H);

        // Compute T: T = centroidQ - R * centroidP
        Vector3 rotatedCentroidP = R.MultiplyPoint3x4(centroidP);
        Vector3 T = centroidQ - rotatedCentroidP;

        // Build transformation object
        Transformation transform = new Transformation();
        transform.rotationMatrix = R;
        transform.translation = T;
        transform.rotation = QuaternionFromMatrix(R);

        return transform;
    }

    /// <summary>
    /// Computes the number of inliers for a given transformation.
    /// </summary>
    public int CountInliers(PointSet P, PointSet Q, Transformation transform,
                            float threshold, out List<int> inlierIndices)
    {
        inlierIndices = new List<int>();
        int inlierCount = 0;

        // For each point in P
        for (int i = 0; i < P.points.Count; i++)
        {
            // Apply transformation
            Vector3 transformedPoint = transform.TransformPoint(P.points[i]);

            // Find nearest point in Q
            int nearestIndex = FindNearestPoint(transformedPoint, Q.points);

            if (nearestIndex >= 0)
            {
                float dist = Distance(transformedPoint, Q.points[nearestIndex]);

                // If distance is below threshold, count as inlier
                if (dist < threshold)
                {
                    inlierCount++;
                    inlierIndices.Add(i);
                }
            }
        }

        return inlierCount;
    }

    /// <summary>
    /// Finds the index of the nearest point in a list.
    /// </summary>
    private int FindNearestPoint(Vector3 point, List<Vector3> pointList)
    {
        if (pointList == null || pointList.Count == 0)
            return -1;

        int nearestIndex = 0;
        float minDistance = Distance(point, pointList[0]);

        for (int i = 1; i < pointList.Count; i++)
        {
            float dist = Distance(point, pointList[i]);
            if (dist < minDistance)
            {
                minDistance = dist;
                nearestIndex = i;
            }
        }

        return nearestIndex;
    }

    /// <summary>
    /// Computes Euclidean distance between two points.
    /// </summary>
    private float Distance(Vector3 a, Vector3 b)
    {
        return Vector3.Distance(a, b);
    }


    // ========================================
    // VISUALIZATION FUNCTIONS
    // ========================================

    /// <summary>
    /// Shows original and aligned point clouds.
    /// </summary>
    public void VisualizePointClouds()
    {
        if (pointSetP == null || pointSetQ == null)
            return;

        if (useGameObjects)
        {
            // Visualize with GameObjects (visible in Game View)
            VisualizeWithGameObjects();
        }
        else
        {
            // Visualize with Gizmos (visible only in Scene View)
            VisualizeWithGizmos();
        }
    }

    /// <summary>
    /// Visualization using GameObjects (visible in Game View).
    /// </summary>
    private void VisualizeWithGameObjects()
    {
        // Clear previous objects
        ClearVisualization();

        // Create parent objects
        pPointsParent = new GameObject("P_Points");
        pPointsParent.transform.parent = transform;

        if (showOriginal)
        {
            qPointsParent = new GameObject("Q_Points_Original");
            qPointsParent.transform.parent = transform;
        }

        if (showAligned && transformedQ != null)
        {
            transformedPointsParent = new GameObject("Q_Points_Transformed");
            transformedPointsParent.transform.parent = transform;
        }

        // Create P points (Red)
        CreatePointGameObjects(pointSetP.points, pPointsParent, Color.red);

        // Create original Q points (Blue)
        if (showOriginal)
        {
            CreatePointGameObjects(pointSetQ.points, qPointsParent, Color.blue);
        }

        // Create transformed Q points (Green)
        if (showAligned && transformedQ != null)
        {
            CreatePointGameObjects(transformedQ.points, transformedPointsParent, Color.green);
        }
    }

    /// <summary>
    /// Creates point GameObjects.
    /// </summary>
    private void CreatePointGameObjects(List<Vector3> points, GameObject parent, Color color)
    {
        for (int i = 0; i < points.Count; i++)
        {
            GameObject sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            sphere.name = $"Point_{i}";
            sphere.transform.position = points[i];
            sphere.transform.localScale = Vector3.one * pointSize;
            sphere.transform.parent = parent.transform;

            // Set color
            Renderer renderer = sphere.GetComponent<Renderer>();
            if (pointMaterial != null)
            {
                renderer.material = new Material(pointMaterial);
                renderer.material.color = color;
            }
            else
            {
                // Default material
                renderer.material = new Material(Shader.Find("Standard"));
                renderer.material.color = color;
            }

            // Remove collider (for performance)
            Destroy(sphere.GetComponent<SphereCollider>());
        }
    }

    /// <summary>
    /// Visualization with Gizmos (Scene View only).
    /// </summary>
    private void VisualizeWithGizmos()
    {
        // Draw P points in red
        foreach (var point in pointSetP.points)
        {
            Gizmos.color = Color.red;
            Gizmos.DrawSphere(point, pointSize);
        }

        if (showOriginal)
        {
            // Draw original Q points in blue
            foreach (var point in pointSetQ.points)
            {
                Gizmos.color = Color.blue;
                Gizmos.DrawSphere(point, pointSize);
            }
        }

        if (showAligned && transformedQ != null)
        {
            // Draw transformed Q points in green
            foreach (var point in transformedQ.points)
            {
                Gizmos.color = Color.green;
                Gizmos.DrawSphere(point, pointSize);
            }
        }
    }

    /// <summary>
    /// Visualizes transformation movement using lines.
    /// </summary>
    public void VisualizeMovement()
    {
        if (pointSetQ == null || transformedQ == null)
            return;

        if (useGameObjects)
        {
            VisualizeMovementWithGameObjects();
        }
        else
        {
            VisualizeMovementWithGizmos();
        }
    }

    /// <summary>
    /// Movement lines using GameObject LineRenderer.
    /// </summary>
    private void VisualizeMovementWithGameObjects()
    {
        if (pointSetP == null || transformedQ == null) return;

        if (linesParent != null)
            Destroy(linesParent);

        linesParent = new GameObject("Movement_Lines");
        linesParent.transform.parent = transform;

        for (int i = 0; i < pointSetP.points.Count; i++)
        {
            GameObject lineObj = new GameObject($"Line_{i}");
            lineObj.transform.parent = linesParent.transform;

            LineRenderer lineRenderer = lineObj.AddComponent<LineRenderer>();
            lineRenderer.startWidth = 0.03f;
            lineRenderer.endWidth = 0.03f;
            lineRenderer.positionCount = 2;

            // Old: Q → transformedQ
            // New: P → transformedP (transformedQ is actually transformedP now)
            lineRenderer.SetPosition(0, pointSetP.points[i]);
            lineRenderer.SetPosition(1, transformedQ.points[i]);

            lineRenderer.material = new Material(Shader.Find("Sprites/Default"));
            lineRenderer.startColor = Color.yellow;
            lineRenderer.endColor = Color.yellow;
        }
    }

    /// <summary>
    /// Movement lines using Gizmos.
    /// </summary>
    private void VisualizeMovementWithGizmos()
    {
        Gizmos.color = Color.yellow;

        for (int i = 0; i < pointSetQ.points.Count; i++)
        {
            // Line from original position to transformed position
            Gizmos.DrawLine(pointSetQ.points[i], transformedQ.points[i]);
        }
    }

    /// <summary>
    /// Clears all visualization objects.
    /// </summary>
    public void ClearVisualization()
    {
        if (pPointsParent != null)
            Destroy(pPointsParent);

        if (qPointsParent != null)
            Destroy(qPointsParent);

        if (transformedPointsParent != null)
            Destroy(transformedPointsParent);

        if (linesParent != null)
            Destroy(linesParent);
    }

    /// <summary>
    /// Prints transformation parameters to screen.
    /// </summary>
    public void DisplayTransformationParameters(RANSACResult result)
    {
        if (finalTransformation == null)
        {
            string noTransformMsg = "Henüz transformasyon hesaplanmadı!";

            Debug.Log(noTransformMsg);

            if (infoText != null)
                infoText.text = noTransformMsg;

            return;
        }

        Matrix4x4 R = finalTransformation.rotationMatrix;
        Vector3 t = finalTransformation.translation;
        Vector3 euler = finalTransformation.rotation.eulerAngles;

        string msg =
            "=== TRANSFORMASYON PARAMETRELERİ ===\n" +
            $"Translation: ({t.x:F3}, {t.y:F3}, {t.z:F3})\n" +
            $"Rotation (Euler): ({euler.x:F1}, {euler.y:F1}, {euler.z:F1})\n\n" +
            "Rotation Matrix:\n" +
            $"[{R.m00:F3}, {R.m01:F3}, {R.m02:F3}]\n" +
            $"[{R.m10:F3}, {R.m11:F3}, {R.m12:F3}]\n" +
            $"[{R.m20:F3}, {R.m21:F3}, {R.m22:F3}]\n" +
            "Ransac Results for Q = RP + T :\n" +
            $"# P point: {pointSetP.count} \n" +
            $"# Q point: {pointSetQ.count} \n" +
            $"# Inlier: {result.inlierCount} \n";


        // Log to Console
        Debug.Log(msg);

        // Write to UI
        if (infoText != null)
        {
            infoText.text = msg;
        }
    }



    // ========================================
    // HELPER FUNCTIONS
    // ========================================

    /// <summary>
    /// Computes centroid of a point list.
    /// </summary>
    private Vector3 ComputeCentroid(List<Vector3> points)
    {
        if (points == null || points.Count == 0)
            return Vector3.zero;

        Vector3 sum = Vector3.zero;
        foreach (var point in points)
        {
            sum += point;
        }

        return sum / points.Count;
    }

    /// <summary>
    /// Computes rotation matrix using SVD.
    /// </summary>
    private Matrix4x4 ComputeRotationFromSVD(Matrix4x4 H)
    {
        if (useSVD)
        {
            return ComputeRotationWithMathNet(H);
        }
        else
        {
            return ComputeRotationSimple(H);
        }
    }

    /// <summary>
    /// Computes rotation using real SVD with Math.NET Numerics.
    /// Kabsch Algorithm: R = V * U^T
    /// </summary>
    private Matrix4x4 ComputeRotationWithMathNet(Matrix4x4 H)
    {
        try
        {
            // Convert Unity Matrix4x4 to Math.NET Matrix
            var mathNetMatrix = DenseMatrix.OfArray(new double[,]
            {
                { H.m00, H.m01, H.m02 },
                { H.m10, H.m11, H.m12 },
                { H.m20, H.m21, H.m22 }
            });

            // Compute SVD: H = U * S * V^T
            var svd = mathNetMatrix.Svd(true);

            Matrix<double> U = svd.U;
            Matrix<double> VT = svd.VT;

            // R = V * U^T
            Matrix<double> R = VT.Transpose() * U.Transpose();

            // Determinant check (prevent reflection)
            // If Det(R) = -1, there is reflection; fix it
            double det = R.Determinant();
            if (det < 0)
            {
                Debug.LogWarning($"Reflection tespit edildi (det = {det}), düzeltiliyor...");

                // Multiply last column of V by -1
                var V = VT.Transpose();
                for (int i = 0; i < 3; i++)
                {
                    V[i, 2] = -V[i, 2];
                }

                // Recompute R
                R = V * U.Transpose();
            }

            // Convert Math.NET Matrix back to Unity Matrix4x4
            Matrix4x4 unityR = Matrix4x4.identity;
            unityR.m00 = (float)R[0, 0]; unityR.m01 = (float)R[0, 1]; unityR.m02 = (float)R[0, 2];
            unityR.m10 = (float)R[1, 0]; unityR.m11 = (float)R[1, 1]; unityR.m12 = (float)R[1, 2];
            unityR.m20 = (float)R[2, 0]; unityR.m21 = (float)R[2, 1]; unityR.m22 = (float)R[2, 2];

            return unityR;
        }
        catch (Exception e)
        {
            Debug.LogError($"SVD hesaplama hatası: {e.Message}");
            return ComputeRotationSimple(H); // Fallback
        }
    }

    /// <summary>
    /// Simplified rotation computation (without SVD).
    /// </summary>
    private Matrix4x4 ComputeRotationSimple(Matrix4x4 H)
    {
        // Extract H as 3x3
        float[,] h = new float[3, 3];
        h[0, 0] = H.m00; h[0, 1] = H.m01; h[0, 2] = H.m02;
        h[1, 0] = H.m10; h[1, 1] = H.m11; h[1, 2] = H.m12;
        h[2, 0] = H.m20; h[2, 1] = H.m21; h[2, 2] = H.m22;

        // Simple Kabsch-like approach: build orthogonal matrix with cross products
        Vector3 col0 = new Vector3(h[0, 0], h[1, 0], h[2, 0]).normalized;
        Vector3 col1 = new Vector3(h[0, 1], h[1, 1], h[2, 1]);
        Vector3 col2 = Vector3.Cross(col0, col1).normalized;
        col1 = Vector3.Cross(col2, col0).normalized;

        Matrix4x4 R = Matrix4x4.identity;
        R.m00 = col0.x; R.m01 = col1.x; R.m02 = col2.x;
        R.m10 = col0.y; R.m11 = col1.y; R.m12 = col2.y;
        R.m20 = col0.z; R.m21 = col1.z; R.m22 = col2.z;

        return R;
    }

    /// <summary>
    /// Builds a Quaternion from a rotation matrix.
    /// </summary>
    private Quaternion QuaternionFromMatrix(Matrix4x4 m)
    {
        return Quaternion.LookRotation(
            m.GetColumn(2),
            m.GetColumn(1)
        );
    }


    // ========================================
    // UNITY LIFECYCLE FUNCTIONS
    // ========================================

    void Start()
    {
        Debug.Log("Point Cloud Registration başlatıldı");
        Debug.Log($"SVD Modu: {(useSVD ? "Math.NET Numerics (Gerçek SVD)" : "Basitleştirilmiş")}");
        // No manual button calls at startup
    }

    void OnDrawGizmos()
    {
        // Show using Gizmos in Editor (optional)
        if (!useGameObjects)
        {
            if (showMovementLines)
            {
                VisualizeMovement();
            }
            else
            {
                VisualizePointClouds();
            }
        }
    }

    void OnDestroy()
    {
        // Cleanup
        ClearVisualization();
    }

    // For UI buttons
    [ContextMenu("1. Load Files")]
    public void OnLoadFilesButtonClick()
    {
        Debug.Log("Dosyalar yükleniyor...");

        pointSetP = LoadPointCloudFromFile(pointSetPFile);
        pointSetQ = LoadPointCloudFromFile(pointSetQFile);

        if (pointSetP != null && pointSetQ != null)
        {
            Debug.Log($"P: {pointSetP.count} nokta, Q: {pointSetQ.count} nokta yüklendi");

            // Visualize right after loading files
            VisualizePointClouds();
        }
        else
        {
            Debug.LogError("Dosyalar yüklenemedi!");
        }
    }

    [ContextMenu("2. Align Point Clouds")]
    public void OnAlignButtonClick()
    {
        if (pointSetP == null || pointSetQ == null)
        {
            Debug.LogError("Önce dosyaları yükleyin!");
            return;
        }

        Debug.Log("RANSAC hizalama başlıyor...");

        RANSACResult result = PerformRANSAC(pointSetP, pointSetQ);

        if (result != null && result.bestTransform != null)
        {
            finalTransformation = result.bestTransform;

            // *** Transform P points (P → Q direction) ***
            List<Vector3> transformedPoints = new List<Vector3>();
            foreach (var point in pointSetP.points)
            {
                transformedPoints.Add(finalTransformation.TransformPoint(point));
            }
            transformedQ = new PointSet(transformedPoints);

            Debug.Log($"Hizalama tamamlandı! Inlier sayısı: {result.inlierCount}");
            DisplayTransformationParameters(result);

            // Visualization
            if (showMovementLines)
            {
                VisualizeMovement();
            }
            else
            {
                VisualizePointClouds();
            }
        }
        else
        {
            Debug.LogError("Hizalama başarısız!");
        }
    }

    [ContextMenu("3. Toggle Visualization")]
    public void OnToggleVisualizationButtonClick()
    {
        showMovementLines = !showMovementLines;
        Debug.Log($"Görselleştirme modu: {(showMovementLines ? "Hareket Çizgileri" : "Nokta Bulutları")}");

        // Update visualization
        if (showMovementLines)
        {
            VisualizeMovement();
        }
        else
        {
            VisualizePointClouds();
        }
    }

    [ContextMenu("4. Clear Visualization")]
    public void ClearVisualizationManual()
    {
        ClearVisualization();
        Debug.Log("Görselleştirme temizlendi");
    }

    [ContextMenu("5. Refresh Visualization")]
    public void RefreshVisualization()
    {
        if (showMovementLines)
        {
            VisualizeMovement();
        }
        else
        {
            VisualizePointClouds();
        }
        Debug.Log("Görselleştirme yenilendi");
    }
}
