using System.Collections.Generic;
using UnityEngine;
using Vuforia;

/// Géométrie du cube, partagée par les lecteurs de couleur et la correction d'orientation :
/// axes des faces, 24 rotations du cube, centres des stickers et projection dans l'image caméra Vuforia.
public static class CubeGeometry
{
    /// Les 6 normales de face, dans le repère local du Model Target.
    public static readonly Vector3[] FaceAxes =
    {
        Vector3.right, Vector3.left, Vector3.up, Vector3.down, Vector3.forward, Vector3.back
    };

    /// Couleur portée par chaque axe dans le prefab overlay (orientation de référence, rotation identité),
    /// dans le repère du Model Target. Schéma de couleurs standard : Blanc en haut, Vert devant, Rouge à droite.
    /// En Unity (repère main gauche, +Z = loin de l'observateur), la face « devant » vue par l'observateur est −Z :
    /// Vert est donc en −Z (avec Vert en +Z, le cube serait l'image miroir d'un vrai cube, et trois faces vues
    /// ne pourraient jamais toutes correspondre).
    /// Valeur de secours : CubeOverlayCorrection relit les axes réels sur les étiquettes du prefab.
    public static readonly Dictionary<CubeColor, Vector3> PrefabAxes = new()
    {
        { CubeColor.White,  Vector3.up },
        { CubeColor.Yellow, Vector3.down },
        { CubeColor.Green,  Vector3.back },
        { CubeColor.Blue,   Vector3.forward },
        { CubeColor.Red,    Vector3.right },
        { CubeColor.Orange, Vector3.left },
    };

    static Quaternion[] rotations;

    /// Les 24 rotations propres du cube (6 choix pour l'axe du haut × 4 quarts de tour autour).
    public static Quaternion[] Rotations
    {
        get
        {
            if (rotations != null) return rotations;
            var list = new List<Quaternion>(24);
            foreach (var up in FaceAxes)
                foreach (var fwd in FaceAxes)
                    if (Mathf.Abs(Vector3.Dot(up, fwd)) < 0.1f)
                        list.Add(Quaternion.LookRotation(fwd, up));   // Z -> fwd, Y -> up
            return rotations = list.ToArray();
        }
    }

    /// Arrondit un vecteur à l'axe de cube (±X, ±Y, ±Z) le plus proche.
    public static Vector3 SnapToAxis(Vector3 v)
    {
        float ax = Mathf.Abs(v.x), ay = Mathf.Abs(v.y), az = Mathf.Abs(v.z);
        if (ax >= ay && ax >= az) return new Vector3(Mathf.Sign(v.x), 0, 0);
        if (ay >= az) return new Vector3(0, Mathf.Sign(v.y), 0);
        return new Vector3(0, 0, Mathf.Sign(v.z));
    }

    /// Indice dans Rotations de la rotation la plus proche de q, et l'écart en degrés.
    public static int NearestRotation(Quaternion q, out float angle)
    {
        var rots = Rotations;
        int best = 0; angle = float.MaxValue;
        for (int i = 0; i < rots.Length; i++)
        {
            float a = Quaternion.Angle(q, rots[i]);
            if (a < angle) { angle = a; best = i; }
        }
        return best;
    }

    /// Couleur que la rotation r place sur la face d'axe local "axis" (Unknown si aucune).
    /// faceAxes : axes des couleurs à la rotation identité (PrefabAxes par défaut).
    public static CubeColor ColorOnAxis(Quaternion r, Vector3 axis, Dictionary<CubeColor, Vector3> faceAxes = null)
    {
        foreach (var kv in faceAxes ?? PrefabAxes)
            if (Vector3.Dot(r * kv.Value, axis) > 0.9f) return kv.Key;
        return CubeColor.Unknown;
    }

    /// Les axes décrivent-ils un cube réel (et non son image miroir) ? Repère direct (Blanc, Vert, Rouge)
    /// comparé à celui de PrefabAxes. Faux aussi si un axe manque.
    public static bool HasStandardChirality(Dictionary<CubeColor, Vector3> axes)
    {
        if (!axes.TryGetValue(CubeColor.White, out var u) || !axes.TryGetValue(CubeColor.Green, out var f) ||
            !axes.TryGetValue(CubeColor.Red, out var r)) return false;
        float sign = Vector3.Dot(Vector3.Cross(u, f), r);
        float refSign = Vector3.Dot(Vector3.Cross(PrefabAxes[CubeColor.White], PrefabAxes[CubeColor.Green]),
                                    PrefabAxes[CubeColor.Red]);
        return sign * refSign > 0f;
    }

    /// Centre du sticker (i, j) de la face "axis", i, j ∈ {0, 1, 2} ; (1, 1) = centre de la face.
    /// Repère local du Model Target, halfSize = demi-arête du cube en mètres.
    public static Vector3 StickerCenter(Vector3 axis, int i, int j, float halfSize)
    {
        Vector3 u = Mathf.Abs(axis.y) > 0.9f ? Vector3.right : Vector3.up;
        Vector3 v = Vector3.Cross(axis, u);
        float step = 2f * halfSize / 3f;
        return axis * halfSize + (i - 1) * step * u + (j - 1) * step * v;
    }

    /// La face est-elle assez tournée vers la caméra pour être lue ?
    public static bool IsFacing(Transform cube, Vector3 axis, float halfSize, Vector3 cameraPos, float minFacing)
    {
        Vector3 center = cube.TransformPoint(axis * halfSize);
        Vector3 toCam = (cameraPos - center).normalized;
        return Vector3.Dot(cube.TransformDirection(axis), toCam) >= minFacing;
    }

    /// Projette un point du monde dans l'image caméra Vuforia, en pixels, origine en haut à gauche
    /// (convention des buffers caméra et de RunYOLO.Detections).
    /// Utilise les intrinsèques de la caméra physique, et non Camera.WorldToViewportPoint :
    /// Vuforia recadre l'image caméra pour remplir l'écran, le viewport ne correspond donc pas aux pixels caméra.
    /// imageSize = taille de l'image dans laquelle on veut les pixels (si elle diffère de celle des intrinsèques).
    public static bool TryProjectToCameraImage(Vector3 world, Vector2 imageSize, out Vector2 pixel)
    {
        pixel = default;
        var vb = VuforiaBehaviour.Instance;
        if (vb == null) return false;
        return TryProjectCameraPoint(vb.transform.InverseTransformPoint(world), imageSize, out pixel);
    }

    /// null si la projection est possible, sinon la raison (pour le debug).
    public static string ProjectionProblem()
    {
        var vb = VuforiaBehaviour.Instance;
        if (vb == null) return "pas de VuforiaBehaviour dans la scène";
        if (vb.CameraDevice == null || !VuforiaApplication.Instance.IsRunning) return "Vuforia n'est pas démarré";
        var intr = vb.CameraDevice.GetCameraIntrinsics();
        if (intr.Size.x <= 0 || intr.Size.y <= 0 || intr.FocalLength.x <= 0)
            return $"intrinsèques caméra invalides (taille {intr.Size}, focale {intr.FocalLength})";
        return null;
    }

    /// Même projection, pour un point déjà exprimé dans le repère de l'ARCamera
    /// (x à droite, y en haut, z vers l'avant).
    public static bool TryProjectCameraPoint(Vector3 p, Vector2 imageSize, out Vector2 pixel)
    {
        pixel = default;
        var vb = VuforiaBehaviour.Instance;
        if (vb == null || vb.CameraDevice == null || p.z <= 1e-4f) return false;   // z <= 0 : derrière la caméra

        var intr = vb.CameraDevice.GetCameraIntrinsics();
        if (intr.Size.x <= 0 || intr.Size.y <= 0 || intr.FocalLength.x <= 0) return false;

        // Image : x à droite, y vers le bas (d'où le -y).

        float u = intr.FocalLength.x * p.x / p.z + intr.PrincipalPoint.x;
        float v = intr.FocalLength.y * -p.y / p.z + intr.PrincipalPoint.y;

        if (imageSize.x > 0 && imageSize.y > 0)
        {
            u *= imageSize.x / intr.Size.x;
            v *= imageSize.y / intr.Size.y;
        }
        pixel = new Vector2(u, v);
        return true;
    }
}
