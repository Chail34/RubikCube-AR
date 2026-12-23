using System.Collections.Generic;
using UnityEngine;
using Vuforia;

public enum CubeColor { White, Yellow, Red, Orange, Green, Blue, Unknown }

/// Détecte la couleur du sticker central de chaque face tournée vers la caméra, par seuils HSV.
/// Lecture de secours : YoloFaceReader fait la même chose avec les détections YOLO (plus robuste).
/// Résultat : Observations (axe, couleur) et Detected[couleur] = axe local du ModelTarget portant cette couleur.
public class CubeFaceDetector : FaceObservationSource
{
    public int patchRadius = 2;           // moyenne sur (2r+1)² pixels
    [Tooltip("À cocher seulement si les lignes du buffer Vuforia sont stockées de bas en haut " +
             "(vérifier avec le gizmo de debug de YoloFaceReader : les centres projetés doivent tomber sur les stickers).")]
    public bool flipCameraImageY = false;

    public readonly Dictionary<CubeColor, Vector3> Detected = new();

    readonly HashSet<CubeColor> duplicated = new();

    void Start()
    {
        VuforiaApplication.Instance.OnVuforiaStarted += OnVuforiaStarted;
        if (VuforiaApplication.Instance.IsRunning) OnVuforiaStarted();
    }

    void OnDestroy()
    {
        if (VuforiaApplication.Instance != null)
            VuforiaApplication.Instance.OnVuforiaStarted -= OnVuforiaStarted;
    }

    void OnVuforiaStarted() =>
        VuforiaBehaviour.Instance.CameraDevice.SetFrameFormat(PixelFormat.RGB888, true);

    void Update()
    {
        Detected.Clear();
        Observations.Clear();
        if (!IsTracked || !VuforiaApplication.Instance.IsRunning) return;

        var img = VuforiaBehaviour.Instance.CameraDevice.GetCameraImage(PixelFormat.RGB888);
        if (img == null) return;
        byte[] pixels = img.Pixels;   // une seule copie du buffer par frame (au lieu de GetPixel pixel par pixel)
        if (pixels == null || pixels.Length == 0) return;

        Transform cube = modelTarget.transform;
        Vector3 camPos = VuforiaBehaviour.Instance.transform.position;
        var imageSize = new Vector2(img.Width, img.Height);
        duplicated.Clear();

        foreach (var a in CubeGeometry.FaceAxes)
        {
            if (!CubeGeometry.IsFacing(cube, a, halfSize, camPos, minFacing)) continue;

            // Projection par les intrinsèques de la caméra Vuforia (et non par le viewport Unity, qui est recadré).
            if (!CubeGeometry.TryProjectToCameraImage(cube.TransformPoint(a * halfSize), imageSize, out var px))
                continue;

            CubeColor col = Classify(SamplePatch(pixels, img.Width, img.Height, img.Stride,
                                                 Mathf.RoundToInt(px.x), Mathf.RoundToInt(px.y)));
            if (col == CubeColor.Unknown) continue;
            if (Detected.ContainsKey(col)) duplicated.Add(col);   // même couleur 2 fois : au moins une lecture fausse
            Detected[col] = a;
            Observations.Add(new FaceObservation { axis = a, color = col, weight = 1f });
        }

        // On écarte seulement les couleurs ambiguës, les autres faces lues restent utilisables.
        foreach (var col in duplicated)
        {
            Detected.Remove(col);
            Observations.RemoveAll(o => o.color == col);
        }
        ObservationFrame = Time.frameCount;
        ObservationVersion++;
    }

    // Moyenne d'un patch dans le buffer RGB888 (ligne 0 = haut de l'image).
    Color SamplePatch(byte[] pixels, int width, int height, int stride, int cx, int cy)
    {
        int r = 0, g = 0, b = 0, n = 0;
        for (int dy = -patchRadius; dy <= patchRadius; dy++)
        {
            int y = cy + dy;
            if (y < 0 || y >= height) continue;
            int row = (flipCameraImageY ? height - 1 - y : y) * stride;
            for (int dx = -patchRadius; dx <= patchRadius; dx++)
            {
                int x = cx + dx;
                if (x < 0 || x >= width) continue;
                int i = row + x * 3;
                if (i + 2 >= pixels.Length) continue;
                r += pixels[i]; g += pixels[i + 1]; b += pixels[i + 2]; n++;
            }
        }
        return n > 0 ? new Color(r / (255f * n), g / (255f * n), b / (255f * n)) : Color.black;
    }

    public static CubeColor Classify(Color c)
    {
        Color.RGBToHSV(c, out float h, out float s, out float v);
        if (v < 0.2f) return CubeColor.Unknown;
        if (s < 0.2f) return v > 0.6f ? CubeColor.White : CubeColor.Unknown;
        h *= 360f;
        if (h < 15f || h > 340f) return CubeColor.Red;
        if (h < 40f) return CubeColor.Orange;
        if (h < 70f) return CubeColor.Yellow;
        if (h < 170f) return CubeColor.Green;
        if (h < 260f) return CubeColor.Blue;
        return CubeColor.Unknown;
    }
}
