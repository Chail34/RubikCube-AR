using UnityEngine;
using Vuforia;

/// Surveille et mesure le suivi Vuforia du cube (à mettre sur le GameObject du ModelTarget).
/// - Au démarrage de Vuforia : corrige le mode Guide View d'un Advanced Model Target (qui n'a pas de Guide View :
///   sinon Vuforia logue « Failed to get the active Guide View » à chaque frame), compare la taille du Model Target
///   au halfSize des lecteurs de couleur, et affiche les intrinsèques de la caméra.
/// - Pendant le suivi : temps passé dans chaque statut, nombre de pertes, durée moyenne d'un suivi,
///   bascules TRACKED ↔ EXTENDED_TRACKED par minute, FPS. Résumé dans la Console et (option) à l'écran.
/// - Explique une seule fois les statuts problématiques (WRONG_SCALE, EXCESSIVE_MOTION…), au lieu de les répéter.
/// Voir cube_tracking.md.
public class CubeTrackingMonitor : MonoBehaviour
{
    [Tooltip("Le Model Target surveillé (par défaut : celui de ce GameObject)")]
    public ModelTargetBehaviour modelTarget;

    [Tooltip("Passe en NoGuideView un Advanced Model Target réglé avec une Guide View (non supportée)")]
    public bool fixGuideViewMode = true;

    [Tooltip("Résumé dans la Console toutes les N secondes (0 = jamais)")]
    [Min(0)] public float summaryInterval = 10f;

    [Tooltip("Affiche les statistiques en haut à gauche de l'écran")]
    public bool showOnScreen = true;

    [Tooltip("Avertit si les FPS restent sous ce seuil : dans l'éditeur, Vuforia reçoit les images de la webcam " +
             "par le thread principal, des FPS bas dégradent directement le suivi")]
    public float minFps = 20f;

    /// Statistiques depuis le lancement (ou le dernier ResetStats).
    public float TrackedTime { get; private set; }
    public float ExtendedTime { get; private set; }
    public float LimitedTime { get; private set; }
    public float NoPoseTime { get; private set; }
    public int TrackingSegments { get; private set; }   // nombre de passages à TRACKED
    public int Losses { get; private set; }             // nombre de passages à NO_POSE après un suivi
    public float Fps { get; private set; }

    public float TrackedRatio
    {
        get { float t = TrackedTime + ExtendedTime + LimitedTime + NoPoseTime; return t > 0 ? TrackedTime / t : 0f; }
    }

    Status lastStatus = Status.NO_POSE;
    StatusInfo lastInfo = StatusInfo.NORMAL;
    float statsStart, nextSummary, lowFpsSince = -1f;
    bool warnedLowFps;
    readonly System.Collections.Generic.HashSet<StatusInfo> explained = new();
    GUIStyle style;

    void Awake()
    {
        if (modelTarget == null) modelTarget = GetComponent<ModelTargetBehaviour>();
    }

    void Start()
    {
        if (modelTarget == null)
        {
            Debug.LogError($"[CubeTrackingMonitor] '{name}' : aucun ModelTargetBehaviour. Composant désactivé.");
            enabled = false;
            return;
        }
        VuforiaApplication.Instance.OnVuforiaStarted += OnVuforiaStarted;
        if (VuforiaApplication.Instance.IsRunning) OnVuforiaStarted();
        modelTarget.OnTargetStatusChanged += OnStatusChanged;
        ResetStats();
    }

    void OnDestroy()
    {
        if (VuforiaApplication.Instance != null) VuforiaApplication.Instance.OnVuforiaStarted -= OnVuforiaStarted;
        if (modelTarget != null) modelTarget.OnTargetStatusChanged -= OnStatusChanged;
    }

    public void ResetStats()
    {
        TrackedTime = ExtendedTime = LimitedTime = NoPoseTime = 0f;
        TrackingSegments = Losses = 0;
        statsStart = Time.unscaledTime;
        nextSummary = Time.unscaledTime + summaryInterval;
    }

    void OnVuforiaStarted()
    {
        // 1. Guide View : un Advanced Model Target (base entraînée 360°) n'en a pas.
        if (fixGuideViewMode && modelTarget.GetNumGuideViews() == 0 &&
            modelTarget.GuideViewMode != ModelTargetBehaviour.GuideViewDisplayMode.NoGuideView)
        {
            Debug.LogWarning($"[CubeTrackingMonitor] '{modelTarget.TargetName}' est un Advanced Model Target (aucune " +
                             $"Guide View) mais le mode d'affichage est {modelTarget.GuideViewMode} : passage en NoGuideView " +
                             "(sinon erreur « Failed to get the active Guide View » à chaque frame). " +
                             "Menu Tools/Tracking/Apply Tracking Fixes pour l'enregistrer dans la scène.");
            modelTarget.GuideViewMode = ModelTargetBehaviour.GuideViewDisplayMode.NoGuideView;
        }

        // 2. Taille du Model Target ↔ halfSize des lecteurs (projection des stickers).
        Vector3 size = modelTarget.GetSize();
        float edge = Mathf.Max(size.x, Mathf.Max(size.y, size.z));
        foreach (var reader in GetComponentsInChildren<FaceObservationSource>(true))
        {
            if (reader.modelTarget != modelTarget || edge <= 0f) continue;
            float ratio = 2f * reader.halfSize / edge;
            if (Mathf.Abs(ratio - 1f) > 0.03f)
                Debug.LogWarning($"[CubeTrackingMonitor] {reader.GetType().Name}.halfSize = {reader.halfSize:0.0000} m, " +
                                 $"mais le Model Target mesure {edge * 1000f:0.0} mm (demi-arête {edge / 2f:0.0000}) : " +
                                 "les centres projetés seront décalés.");
        }

        // 3. Caméra : les intrinsèques servent au suivi ET à la projection des stickers.
        var cam = VuforiaBehaviour.Instance != null ? VuforiaBehaviour.Instance.CameraDevice : null;
        if (cam != null)
        {
            var intr = cam.GetCameraIntrinsics();
            Debug.Log($"[CubeTrackingMonitor] caméra {intr.Size.x}×{intr.Size.y}, focale {intr.FocalLength}, " +
                      $"champ {intr.FieldOfViewInDeg.x:0}°×{intr.FieldOfViewInDeg.y:0}°, Model Target {edge * 1000f:0.0} mm.");
            if (Application.isEditor)
                Debug.Log("[CubeTrackingMonitor] éditeur + webcam : Vuforia utilise un profil générique (« genericPC ») " +
                          "si la webcam n'est pas dans sa liste. Les intrinsèques sont alors approximatives : pose moins " +
                          "précise, WRONG_SCALE possible. Le suivi de référence se mesure sur téléphone.");
        }
    }

    void OnStatusChanged(ObserverBehaviour _, TargetStatus st)
    {
        if (st.Status == Status.TRACKED && lastStatus != Status.TRACKED) TrackingSegments++;
        if (st.Status == Status.NO_POSE && lastStatus != Status.NO_POSE) Losses++;
        if (st.StatusInfo != lastInfo) Explain(st.StatusInfo);
        lastStatus = st.Status;
        lastInfo = st.StatusInfo;
    }

    void Explain(StatusInfo info)
    {
        if (!explained.Add(info)) return;   // une seule explication par statut
        string why = info switch
        {
            StatusInfo.WRONG_SCALE =>
                "WRONG_SCALE : la taille apparente du cube ne correspond pas à celle du Model Target " +
                $"({modelTarget.GetSize().x * 1000f:0.0} mm). Causes : cube réel d'une autre taille (le mesurer et " +
                "régénérer la cible, ou corriger sa taille dans l'inspecteur), ou intrinsèques de webcam génériques " +
                "dans l'éditeur. Le suivi reste utilisable, mais la profondeur est fausse.",
            StatusInfo.EXCESSIVE_MOTION => "EXCESSIVE_MOTION : le cube bouge trop vite (flou de mouvement). Tourner plus lentement.",
            StatusInfo.INSUFFICIENT_LIGHT => "INSUFFICIENT_LIGHT : pas assez de lumière.",
            StatusInfo.INSUFFICIENT_FEATURES => "INSUFFICIENT_FEATURES : pas assez de contours visibles (fond uni noir, doigts sur les arêtes ?).",
            StatusInfo.RELOCALIZING => "RELOCALIZING : Vuforia cherche à retrouver le cube.",
            StatusInfo.RECOMMENDING_GUIDANCE => "RECOMMENDING_GUIDANCE : Vuforia n'arrive pas à reconnaître le cube : le rapprocher (15-25 cm), éclairer, fond contrasté.",
            _ => null
        };
        if (why != null) Debug.LogWarning($"[CubeTrackingMonitor] {why}");
    }

    void Update()
    {
        float dt = Time.unscaledDeltaTime;
        if (dt > 0f) Fps = Fps <= 0f ? 1f / dt : Mathf.Lerp(Fps, 1f / dt, 0.05f);

        switch (modelTarget.TargetStatus.Status)
        {
            case Status.TRACKED: TrackedTime += dt; break;
            case Status.EXTENDED_TRACKED: ExtendedTime += dt; break;
            case Status.LIMITED: LimitedTime += dt; break;
            default: NoPoseTime += dt; break;
        }

        CheckFps();

        if (summaryInterval > 0f && Time.unscaledTime >= nextSummary)
        {
            nextSummary = Time.unscaledTime + summaryInterval;
            Debug.Log($"[CubeTrackingMonitor] {Summary()}");
        }
    }

    void CheckFps()
    {
        if (Fps >= minFps || Time.unscaledTime - statsStart < 3f) { lowFpsSince = -1f; return; }
        if (lowFpsSince < 0f) lowFpsSince = Time.unscaledTime;
        if (!warnedLowFps && Time.unscaledTime - lowFpsSince > 3f)
        {
            warnedLowFps = true;
            Debug.LogWarning($"[CubeTrackingMonitor] {Fps:0} FPS depuis 3 s (seuil {minFps:0}) : le suivi en souffre. " +
                             "Augmenter RunYOLO.inferenceInterval, ou passer le backend en GPU si possible.");
        }
    }

    /// Une ligne de statistiques : utile pour comparer deux réglages (même geste, même éclairage).
    public string Summary()
    {
        float total = TrackedTime + ExtendedTime + LimitedTime + NoPoseTime;
        float minutes = Mathf.Max(total / 60f, 1e-3f);
        float meanSegment = TrackingSegments > 0 ? TrackedTime / TrackingSegments : 0f;
        return $"suivi {modelTarget.TargetStatus.Status} ({modelTarget.TargetStatus.StatusInfo}) | " +
               $"TRACKED {100f * TrackedRatio:0}% · EXTENDED {Pct(ExtendedTime, total)}% · NO_POSE {Pct(NoPoseTime, total)}% " +
               $"sur {total:0} s | {TrackingSegments} suivi(s), moyenne {meanSegment:0.0} s, " +
               $"{TrackingSegments / minutes:0} reprise(s)/min, {Losses} perte(s) | {Fps:0} FPS";
    }

    static string Pct(float t, float total) => total > 0 ? (100f * t / total).ToString("0") : "0";

    void OnGUI()
    {
        if (!showOnScreen || modelTarget == null) return;
        style ??= new GUIStyle(GUI.skin.label) { fontSize = 18, wordWrap = true, normal = { textColor = Color.yellow } };
        GUI.Label(new Rect(10, Screen.height - 60, Screen.width - 20, 55), Summary(), style);
    }
}
