using UnityEngine;
using Vuforia;

/// Stabilise l'affichage de l'overlay sans toucher à la pose du Model Target (à mettre sur le GameObject du ModelTarget).
///
/// 1. Lissage : un petit cube de 5,7 cm suivi par une webcam tremble de quelques millimètres et degrés d'une frame
///    à l'autre. La racine de l'overlay suit la pose Vuforia à travers un filtre « One-Euro » : très lissé quand
///    le cube est immobile, presque sans retard quand il bouge vite. Les grands sauts (saut de pose symétrique,
///    reprise du suivi) sont appliqués d'un coup, en même temps que la compensation de CubeOverlayCorrection.
///    YoloFaceReader et CubeFaceDetector continuent de lire la pose brute du Model Target, qui correspond à l'image.
/// 2. Pose figée : sans suivi de l'appareil (éditeur + webcam), EXTENDED_TRACKED garde la dernière pose : l'overlay
///    resterait en l'air quand on bouge le cube. Il est masqué après « extendedGrace » secondes hors TRACKED.
///    Les courtes bascules TRACKED → EXTENDED_TRACKED → TRACKED ne le font donc plus clignoter.
/// Voir cube_tracking.md.
[DefaultExecutionOrder(110)]   // après Vuforia (Update) et CubeOverlayCorrection (100)
public class CubeOverlayStabilizer : MonoBehaviour
{
    [Tooltip("Le Model Target (par défaut : celui de ce GameObject)")]
    public ObserverBehaviour modelTarget;
    [Tooltip("Racine de l'overlay, enfant du Model Target (ex. CubeOverlay). Ne pas mettre ce composant dessus : " +
             "il est désactivé quand il est masqué.")]
    public Transform overlayRoot;

    [Header("Lissage (filtre One-Euro)")]
    public bool smoothPose = true;
    [Tooltip("Fréquence de coupure au repos (Hz) : plus bas = plus lisse, mais plus de retard")]
    [Range(0.1f, 10f)] public float minCutoff = 1.5f;
    [Tooltip("Hausse de la fréquence de coupure avec la vitesse de translation (Hz par m/s)")]
    public float positionBeta = 40f;
    [Tooltip("Hausse de la fréquence de coupure avec la vitesse de rotation (Hz par °/s)")]
    public float rotationBeta = 0.05f;
    [Tooltip("Au-delà de cet écart (°) entre la pose lissée et la pose brute, on saute directement")]
    public float snapAngle = 35f;
    [Tooltip("Au-delà de cet écart (m) entre la pose lissée et la pose brute, on saute directement")]
    public float snapDistance = 0.04f;

    [Header("Visibilité")]
    [Tooltip("Masque l'overlay quand le cube n'est plus TRACKED depuis plus de extendedGrace secondes")]
    public bool hideWhenNotTracked = true;
    [Tooltip("Durée (s) pendant laquelle on garde l'overlay en EXTENDED_TRACKED / LIMITED. " +
             "Sur téléphone avec suivi de l'appareil (ARCore) et cube posé, on peut l'augmenter.")]
    [Min(0f)] public float extendedGrace = 0.4f;

    Vector3 restLocalPos;
    Quaternion restLocalRot;
    Vector3 pos, posSpeed, prevRawPos;
    Quaternion rot, prevRawRot;
    float rotSpeed;
    bool hasFiltered;
    float lastTrackedTime = float.NegativeInfinity;

    /// Vrai si l'overlay est actuellement affiché par ce composant.
    public bool Visible { get; private set; } = true;

    void Start()
    {
        if (modelTarget == null) modelTarget = GetComponent<ObserverBehaviour>();
        if (modelTarget == null || overlayRoot == null || !overlayRoot.IsChildOf(modelTarget.transform) ||
            overlayRoot == modelTarget.transform || transform.IsChildOf(overlayRoot))
        {
            Debug.LogError($"[CubeOverlayStabilizer] '{name}' : 'overlayRoot' doit être un enfant du Model Target, " +
                           "et ce composant ne doit pas être dessous. Composant désactivé.");
            enabled = false;
            return;
        }
        // Pose voulue de l'overlay par rapport au Model Target (celle de la scène).
        restLocalPos = overlayRoot.localPosition;
        restLocalRot = overlayRoot.localRotation;
    }

    void LateUpdate()
    {
        Transform target = modelTarget.transform;
        Status status = modelTarget.TargetStatus.Status;
        if (status == Status.TRACKED) lastTrackedTime = Time.time;

        bool visible = !hideWhenNotTracked || status == Status.TRACKED ||
                       (status != Status.NO_POSE && Time.time - lastTrackedTime <= extendedGrace);
        if (visible != Visible)
        {
            Visible = visible;
            overlayRoot.gameObject.SetActive(visible);
            if (visible) hasFiltered = false;   // réapparition : on part de la pose courante
        }
        if (status == Status.NO_POSE) hasFiltered = false;

        // Pose brute voulue (monde) : celle qu'aurait l'overlay s'il suivait le Model Target sans lissage.
        Vector3 rawPos = target.TransformPoint(restLocalPos);
        Quaternion rawRot = target.rotation * restLocalRot;

        if (!smoothPose || !visible) { SetPose(rawPos, rawRot); hasFiltered = false; return; }

        float dt = Time.deltaTime;
        if (!hasFiltered || dt <= 0f ||
            Quaternion.Angle(rot, rawRot) > snapAngle || Vector3.Distance(pos, rawPos) > snapDistance)
        {
            pos = rawPos; rot = rawRot; posSpeed = Vector3.zero; rotSpeed = 0f;
            prevRawPos = rawPos; prevRawRot = rawRot;
            hasFiltered = true;
        }
        else
        {
            // Vitesse de la pose brute (filtrée à 1 Hz), puis fréquence de coupure adaptée à la vitesse.
            float dAlpha = Alpha(1f, dt);
            posSpeed = Vector3.Lerp(posSpeed, (rawPos - prevRawPos) / dt, dAlpha);
            rotSpeed = Mathf.Lerp(rotSpeed, Quaternion.Angle(prevRawRot, rawRot) / dt, dAlpha);
            prevRawPos = rawPos; prevRawRot = rawRot;

            pos = Vector3.Lerp(pos, rawPos, Alpha(minCutoff + positionBeta * posSpeed.magnitude, dt));
            rot = Quaternion.Slerp(rot, rawRot, Alpha(minCutoff + rotationBeta * rotSpeed, dt));
        }
        SetPose(pos, rot);
    }

    void SetPose(Vector3 p, Quaternion r) => overlayRoot.SetPositionAndRotation(p, r);

    // Coefficient d'un filtre passe-bas du 1er ordre de fréquence de coupure « cutoff » (Hz), pour un pas dt.
    static float Alpha(float cutoff, float dt)
    {
        float tau = 1f / (2f * Mathf.PI * Mathf.Max(cutoff, 1e-3f));
        return 1f / (1f + tau / dt);
    }
}
