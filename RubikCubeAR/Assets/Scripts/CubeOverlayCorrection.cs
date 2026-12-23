using System.Collections.Generic;
using UnityEngine;
using Vuforia;

/// Réoriente le prefab overlay (enfant du ModelTarget) pour que ses étiquettes
/// correspondent aux couleurs réellement vues.
///
/// Les centres d'un Rubik's Cube sont fixes les uns par rapport aux autres : il n'y a que 24 orientations
/// possibles de l'overlay. Chaque observation (face d'axe a = couleur c, avec un poids) vote pour les
/// orientations compatibles. Les votes s'atténuent avec le temps (oubli), l'orientation affichée ne change
/// que si une autre hypothèse la dépasse nettement (hystérésis), et les votes repartent de zéro à la perte
/// du cube (Vuforia peut le retrouver dans une autre pose symétrique).
/// Une seule face lue suffit à garder l'orientation courante si elle est compatible ; une 2e face
/// adjacente désigne une orientation unique, une 3e la confirme.
///
/// Repères : tout le calcul se fait dans le repère du Model Target. Au démarrage, le composant relève
/// - l'orientation de repos de l'overlay par rapport au Model Target (l'overlay peut être sous un parent
///   tourné, par ex. FacesText sous le FBX CubeContainer tourné de −90° en X) ;
/// - l'axe réel de chaque étiquette (enfant nommé « WhiteFace », « RedFace »…, ou « Blanc », « Rouge »…),
///   au lieu de supposer CubeGeometry.PrefabAxes.
/// L'orientation appliquée R est donc une rotation du repère du Model Target, convertie en localRotation.
///
/// Sauts de pose : le cube est symétrique, Vuforia peut passer d'une frame à l'autre à une pose tournée
/// d'un quart ou d'un demi-tour. Ce saut est détecté (rotation brusque proche d'une des 24 rotations du cube)
/// et compensé : l'overlay reste collé aux vraies couleurs, et les votes sont transposés dans le nouveau repère.
[DefaultExecutionOrder(100)]   // après les lecteurs (YoloFaceReader / CubeFaceDetector) de la même frame
public class CubeOverlayCorrection : MonoBehaviour
{
    [Tooltip("Source des couleurs de face : YoloFaceReader (recommandé) ou CubeFaceDetector (HSV)")]
    public FaceObservationSource detector;
    [Tooltip("L'objet à tourner : parent des 6 étiquettes, pivot au centre du cube. Il peut être sous un parent " +
             "tourné : l'orientation de repos et l'axe des étiquettes sont relevés au démarrage.")]
    public Transform overlay;

    [Header("Vote")]
    [Tooltip("Facteur d'oubli appliqué aux votes à chaque nouvelle lecture (1 = pas d'oubli)")]
    [Range(0.5f, 1f)] public float decay = 0.9f;
    [Tooltip("Pénalité pour les orientations incompatibles avec une observation (fraction du poids)")]
    [Range(0f, 1f)] public float contradictionPenalty = 0.5f;
    [Tooltip("Vote minimal de la meilleure orientation avant de l'appliquer")]
    public float minVotes = 2f;
    [Tooltip("Marge (en votes) dont la meilleure orientation doit dépasser l'orientation courante pour la remplacer")]
    public float switchMargin = 1f;
    [Tooltip("Remet les votes à zéro quand Vuforia perd le cube (NO_POSE)")]
    public bool resetOnTrackingLost = true;
    [Tooltip("Cache l'overlay tant qu'aucune orientation n'est confirmée")]
    public bool hideUntilConfirmed = false;

    [Header("Sauts de pose symétriques de Vuforia")]
    [Tooltip("Compense les sauts de pose de Vuforia vers une pose symétrique du cube (quart ou demi-tour)")]
    public bool compensatePoseJumps = true;
    [Tooltip("Rotation minimale (degrés) entre deux frames pour soupçonner un saut")]
    [Range(30f, 90f)] public float jumpMinAngle = 45f;
    [Tooltip("Écart maximal (degrés) entre la rotation constatée et une rotation du cube pour conclure à un saut")]
    [Range(5f, 40f)] public float jumpTolerance = 20f;

    readonly float[] votes = new float[24];
    readonly float[] remapBuffer = new float[24];
    int current = -1;          // index dans CubeGeometry.Rotations, -1 = jamais confirmé
    bool confirmed;            // faux après une remise à zéro : la prochaine orientation majoritaire s'applique sans marge
    int lastVersion = -1;
    bool hadPose;

    // Repères relevés au démarrage.
    Transform target;                                   // transform du Model Target
    Quaternion restInTarget = Quaternion.identity;      // orientation de repos de l'overlay dans le repère du target
    Quaternion parentInTarget = Quaternion.identity;    // orientation du parent de l'overlay dans le repère du target
    readonly Dictionary<CubeColor, Vector3> faceAxes = new();   // axe (repère target) de chaque étiquette au repos

    // Suivi des sauts de pose.
    Quaternion lastCamFromTarget;
    bool lastPoseValid;
    int lastJumpFrame = -1;

    /// Orientation appliquée, dans le repère du Model Target (identité tant qu'aucune n'est confirmée).
    public Quaternion Applied => current >= 0 ? CubeGeometry.Rotations[current] : Quaternion.identity;
    public bool IsConfirmed => confirmed;
    /// Nombre de sauts de pose compensés depuis le démarrage (debug).
    public int PoseJumps { get; private set; }

    /// Axe (repère du Model Target) où l'overlay affiche la couleur c, avec l'orientation appliquée.
    public Vector3 AxisOf(CubeColor c) =>
        faceAxes.TryGetValue(c, out var a) ? CubeGeometry.SnapToAxis(Applied * a) : Vector3.zero;

    /// Couleur que l'overlay affiche sur l'axe a (repère du Model Target), avec l'orientation appliquée.
    public CubeColor ColorOn(Vector3 axis) => CubeGeometry.ColorOnAxis(Applied, axis, faceAxes);

    void Start()
    {
        if (detector == null || overlay == null || detector.modelTarget == null)
        {
            Debug.LogError($"[CubeOverlayCorrection] '{name}' : 'detector' (avec son modelTarget) et 'overlay' " +
                           "doivent être assignés. Composant désactivé.");
            enabled = false;
            return;
        }
        target = detector.modelTarget.transform;
        if (!overlay.IsChildOf(target))
            Debug.LogWarning($"[CubeOverlayCorrection] '{overlay.name}' n'est pas sous le Model Target '{target.name}' : " +
                             "il ne suivra pas le cube.");
        CalibrateOverlay();
    }

    /// Relève l'orientation de repos de l'overlay et l'axe de ses étiquettes, dans le repère du Model Target.
    void CalibrateOverlay()
    {
        Quaternion toTarget = Quaternion.Inverse(target.rotation);
        restInTarget = toTarget * overlay.rotation;
        parentInTarget = overlay.parent != null ? toTarget * overlay.parent.rotation : Quaternion.identity;

        Vector3 pivot = target.InverseTransformPoint(overlay.position);
        float half = Mathf.Max(detector.halfSize, 1e-4f);
        if (pivot.magnitude > 0.25f * half)
            Debug.LogWarning($"[CubeOverlayCorrection] le pivot de '{overlay.name}' est à {pivot * 1000f} mm du centre " +
                             "du Model Target : les étiquettes tourneront autour d'un mauvais point.");

        faceAxes.Clear();
        foreach (Transform t in overlay.GetComponentsInChildren<Transform>(true))
        {
            if (t == overlay || !TryParseFaceColor(t.name, out var color)) continue;
            Vector3 offset = toTarget * (t.position - overlay.position);
            if (offset.sqrMagnitude < 1e-10f) continue;   // étiquette au pivot : pas d'axe
            Vector3 axis = CubeGeometry.SnapToAxis(offset);
            if (faceAxes.ContainsKey(color)) continue;   // garde la première étiquette de cette couleur
            faceAxes[color] = axis;
        }

        if (!AreValidFaceAxes(faceAxes, out string why))
        {
            Debug.LogWarning($"[CubeOverlayCorrection] étiquettes de '{overlay.name}' illisibles ({why}) : " +
                             "axes par défaut CubeGeometry.PrefabAxes utilisés.");
            faceAxes.Clear();
            foreach (var kv in CubeGeometry.PrefabAxes) faceAxes[kv.Key] = kv.Value;
        }
        else if (!CubeGeometry.HasStandardChirality(faceAxes))
        {
            Debug.LogWarning($"[CubeOverlayCorrection] les étiquettes de '{overlay.name}' forment l'image miroir du " +
                             "schéma standard (Blanc en haut, Vert devant → Rouge à droite). Si le vrai cube est standard, " +
                             "jamais 3 faces lues ne correspondront : inverser deux étiquettes opposées dans le prefab.");
        }
    }

    static bool AreValidFaceAxes(Dictionary<CubeColor, Vector3> axes, out string why)
    {
        why = null;
        if (axes.Count != 6) { why = $"{axes.Count} étiquette(s) reconnue(s) sur 6"; return false; }
        var used = new HashSet<Vector3>(axes.Values);
        if (used.Count != 6) { why = "deux étiquettes sur le même axe"; return false; }
        return true;
    }

    /// « WhiteFace », « White », « Blanc », « BLANC_label »… → couleur.
    static bool TryParseFaceColor(string objectName, out CubeColor color)
    {
        string n = objectName.ToLowerInvariant();
        (string key, CubeColor c)[] names =
        {
            ("white", CubeColor.White), ("blanc", CubeColor.White),
            ("yellow", CubeColor.Yellow), ("jaune", CubeColor.Yellow),
            ("green", CubeColor.Green), ("vert", CubeColor.Green),
            ("blue", CubeColor.Blue), ("bleu", CubeColor.Blue),
            ("orange", CubeColor.Orange),
            ("red", CubeColor.Red), ("rouge", CubeColor.Red),
        };
        foreach (var (key, c) in names)
            if (n.StartsWith(key)) { color = c; return true; }
        color = CubeColor.Unknown;
        return false;
    }

    void LateUpdate()
    {
        bool hasPose = detector.HasPose;
        if (resetOnTrackingLost && hadPose && !hasPose) ResetVotes();
        hadPose = hasPose;

        if (compensatePoseJumps) TrackPoseJumps(hasPose);

        if (detector.ObservationVersion != lastVersion)
        {
            lastVersion = detector.ObservationVersion;
            // Une lecture faite avant un saut de pose est exprimée dans l'ancien repère : on l'ignore.
            if (detector.Observations.Count > 0 && detector.ObservationFrame >= lastJumpFrame) Vote();
        }

        ApplyRotation();
        if (hideUntilConfirmed) SetOverlayVisible(confirmed);
    }

    /// overlay dans le repère du target = Applied · repos. Converti en rotation locale (le parent peut être tourné).
    /// On utilise l'orientation du parent relevée au repos, et non sa rotation courante : si CubeOverlayStabilizer
    /// lisse la racine de l'overlay, les étiquettes restent solidaires de cette racine lissée.
    void ApplyRotation()
    {
        overlay.localRotation = Quaternion.Inverse(parentInTarget) * Applied * restInTarget;
    }

    /// Détecte un saut de la pose Vuforia vers une pose symétrique et transpose l'orientation et les votes.
    void TrackPoseJumps(bool hasPose)
    {
        var vb = VuforiaBehaviour.Instance;
        if (!hasPose || vb == null) { lastPoseValid = false; return; }

        // Pose du cube dans le repère caméra : insensible aux mouvements de la caméra elle-même.
        Quaternion camFromTarget = Quaternion.Inverse(vb.transform.rotation) * target.rotation;
        if (lastPoseValid)
        {
            // camFromTarget = lastCamFromTarget · delta (delta exprimé dans l'ancien repère du target).
            Quaternion delta = Quaternion.Inverse(lastCamFromTarget) * camFromTarget;
            if (Quaternion.Angle(Quaternion.identity, delta) > jumpMinAngle)
            {
                int s = CubeGeometry.NearestRotation(delta, out float err);
                if (err < jumpTolerance) OnPoseJump(CubeGeometry.Rotations[s]);
            }
        }
        lastCamFromTarget = camFromTarget;
        lastPoseValid = true;
    }

    /// Le repère du target a tourné de S : une direction physique d'axe a dans l'ancien repère a pour axe
    /// S⁻¹·a dans le nouveau. L'hypothèse R (couleur c sur R·axe_c) devient donc S⁻¹·R.
    void OnPoseJump(Quaternion s)
    {
        Quaternion inv = Quaternion.Inverse(s);
        var rots = CubeGeometry.Rotations;
        System.Array.Clear(remapBuffer, 0, remapBuffer.Length);
        for (int h = 0; h < rots.Length; h++)
            remapBuffer[CubeGeometry.NearestRotation(inv * rots[h], out _)] = votes[h];
        System.Array.Copy(remapBuffer, votes, votes.Length);

        // Jamais confirmée : l'overlay affiche l'identité, qui suit aussi la vraie orientation.
        current = CubeGeometry.NearestRotation(inv * (current >= 0 ? rots[current] : Quaternion.identity), out _);
        lastJumpFrame = Time.frameCount;
        PoseJumps++;
        Debug.Log($"[CubeOverlayCorrection] saut de pose symétrique de Vuforia compensé " +
                  $"({Quaternion.Angle(Quaternion.identity, s):0}°)");
    }

    void Vote()
    {
        var rotations = CubeGeometry.Rotations;
        for (int h = 0; h < votes.Length; h++)
        {
            votes[h] *= decay;
            foreach (var o in detector.Observations)
            {
                if (!faceAxes.TryGetValue(o.color, out var colorAxis)) continue;   // Unknown
                Vector3 axis = CubeGeometry.SnapToAxis(o.axis);
                // Hypothèse h : la couleur c est sur l'axe R_h · axe_c (repère du Model Target).
                if (Vector3.Dot(rotations[h] * colorAxis, axis) > 0.9f)
                    votes[h] += o.weight;
                else
                    votes[h] -= contradictionPenalty * o.weight;
            }
            if (votes[h] < 0f) votes[h] = 0f;
        }

        int best = 0;
        for (int h = 1; h < votes.Length; h++) if (votes[h] > votes[best]) best = h;

        if (votes[best] < minVotes) return;
        if (!confirmed || current < 0 || (best != current && votes[best] > votes[current] + switchMargin))
        {
            current = best;
            confirmed = true;
        }
    }

    /// Efface les votes. L'orientation affichée est gardée jusqu'à la prochaine orientation majoritaire,
    /// qui sera appliquée sans exiger de marge (le cube a pu être retourné pendant la perte du suivi).
    public void ResetVotes()
    {
        System.Array.Clear(votes, 0, votes.Length);
        confirmed = false;
        lastPoseValid = false;
    }

    void SetOverlayVisible(bool visible)
    {
        foreach (var r in overlay.GetComponentsInChildren<Renderer>(true)) r.enabled = visible;
        foreach (var c in overlay.GetComponentsInChildren<Canvas>(true)) c.enabled = visible;
    }
}
