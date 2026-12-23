using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using Image = UnityEngine.UI.Image;
using Vuforia;

/// Lit la couleur du sticker central de chaque face visible à partir des détections YOLO (RunYOLO.Detections).
/// Pour chaque face tournée vers la caméra, le centre de la face est projeté dans l'image caméra
/// (intrinsèques Vuforia + pose du Model Target AU MOMENT de l'image analysée), puis associé au sticker
/// YOLO le plus proche. Les observations (axe, couleur, score) alimentent CubeOverlayCorrection.
/// Remplace CubeFaceDetector (seuils HSV) pour l'orientation de l'overlay.
public class YoloFaceReader : FaceObservationSource
{
    [Tooltip("Le RunYOLO qui analyse l'image de la caméra Vuforia")]
    public RunYOLO yolo;

    [Tooltip("Distance max entre le centre projeté et le sticker, en fraction de la taille projetée d'un sticker")]
    [Range(0.1f, 1.5f)] public float matchRadius = 0.5f;

    [Header("Debug")]
    [Tooltip("Dessine les centres de face projetés sur l'image de RunYOLO (croix cyan = face lue, grise = rien trouvé). " +
             "Ils doivent tomber au milieu des carrés centraux : sinon, la projection ou flipInputY est à corriger.")]
    public bool debugDraw = true;

    /// Résumé de la dernière lecture (affiché sur l'image si debugDraw) : pourquoi rien n'est lu, ou combien de faces.
    public string DebugStatus { get; private set; } = "";

    // Historique de la pose cube → caméra, indexé par Time.frameCount : l'inférence a 1 à 2 frames de retard,
    // il faut donc projeter avec la pose de l'image analysée, pas avec la pose courante.
    struct PoseSample { public int frame; public bool tracked; public Matrix4x4 camFromCube; }
    const int HistoryLength = 16;
    readonly PoseSample[] history = new PoseSample[HistoryLength];

    int lastReadFrame = -1;
    readonly HashSet<CubeColor> seen = new(), duplicated = new();
    readonly List<RectTransform> markers = new();
    Text statusLabel;
    float nextStatusLog;

    void Start()
    {
        if (yolo == null) yolo = FindAnyObjectByType<RunYOLO>();
        if (yolo == null || modelTarget == null)
        {
            Debug.LogError($"[YoloFaceReader] '{name}' : 'yolo' et 'modelTarget' doivent être assignés. Composant désactivé.");
            enabled = false;
        }
    }

    // LateUpdate : la pose Vuforia de la frame est à jour, et l'image de cette frame est celle que RunYOLO a lue en Update.
    void LateUpdate()
    {
        RecordPose();

        if (yolo.DetectionsFrame < 0) SetStatus("en attente de la première inférence YOLO");
        else if (yolo.DetectionsFrame != lastReadFrame)
        {
            lastReadFrame = yolo.DetectionsFrame;
            Read(yolo.DetectionsFrame);
        }
        UpdateStatusLabel();
    }

    void RecordPose()
    {
        var vb = VuforiaBehaviour.Instance;
        ref var s = ref history[Time.frameCount % HistoryLength];
        s.frame = Time.frameCount;
        s.tracked = IsTracked && vb != null;
        if (s.tracked) s.camFromCube = vb.transform.worldToLocalMatrix * modelTarget.transform.localToWorldMatrix;
    }

    void Read(int frame)
    {
        Observations.Clear();
        ObservationFrame = frame;
        HideMarkers();

        ref var pose = ref history[frame % HistoryLength];
        if (pose.frame != frame || !pose.tracked)
        {
            // Lecture vide : le cube n'était pas suivi sur cette image (rien à projeter, donc aucun losange).
            var st = modelTarget.TargetStatus;
            SetStatus(pose.frame != frame
                ? $"pose de l'image {frame} perdue (inférence trop lente : > {HistoryLength} frames)"
                : st.Status == Status.NO_POSE
                    ? $"cube non suivi par Vuforia ({st.Status} / {st.StatusInfo}) : montre le cube entier à 15-25 cm, " +
                      "bien éclairé, sur un fond contrasté"
                    : $"pose Vuforia peu fiable ({st.Status} / {st.StatusInfo}) : couleurs lues seulement en TRACKED");
            ObservationVersion++;
            return;
        }

        string problem = CubeGeometry.ProjectionProblem();
        if (problem != null)
        {
            SetStatus(problem);
            ObservationVersion++;
            return;
        }

        Vector2 imageSize = yolo.SourceSize;
        Matrix4x4 m = pose.camFromCube;
        int markerIndex = 0, facing = 0;

        foreach (var axis in CubeGeometry.FaceAxes)
        {
            Vector3 centerCam = m.MultiplyPoint3x4(axis * halfSize);
            Vector3 normalCam = m.MultiplyVector(axis).normalized;
            if (Vector3.Dot(normalCam, -centerCam.normalized) < minFacing) continue;   // caméra à l'origine

            facing++;
            if (!CubeGeometry.TryProjectCameraPoint(centerCam, imageSize, out var center)) continue;

            // Taille projetée d'un sticker (distance entre le centre et le sticker voisin).
            Vector3 neighbourCam = m.MultiplyPoint3x4(CubeGeometry.StickerCenter(axis, 2, 1, halfSize));
            if (!CubeGeometry.TryProjectCameraPoint(neighbourCam, imageSize, out var neighbour)) continue;
            float maxDist = matchRadius * Vector2.Distance(center, neighbour);

            int best = -1; float bestDist = maxDist;
            for (int i = 0; i < yolo.Detections.Count; i++)
            {
                var d = yolo.Detections[i];
                if (!d.IsSticker) continue;
                float dist = Vector2.Distance(d.center, center);
                if (dist < bestDist) { bestDist = dist; best = i; }
            }

            if (best >= 0)
            {
                var d = yolo.Detections[best];
                Observations.Add(new FaceObservation { axis = axis, color = d.color, weight = d.score });
            }
            if (debugDraw) DrawMarker(markerIndex++, center, best >= 0 ? Color.cyan : Color.gray);
        }

        // Les 6 centres ont des couleurs différentes : une même couleur sur 2 faces veut dire qu'au moins
        // une lecture est fausse. On écarte cette couleur, les autres faces lues restent utilisables.
        seen.Clear(); duplicated.Clear();
        foreach (var o in Observations) if (!seen.Add(o.color)) duplicated.Add(o.color);
        foreach (var c in duplicated) Observations.RemoveAll(o => o.color == c);
        int ambiguous = duplicated.Count;

        SetStatus(facing == 0
            ? $"cube suivi, mais aucune face assez tournée vers la caméra (minFacing = {minFacing:0.00})"
            : $"cube suivi : {facing} face(s) visible(s), {Observations.Count} lue(s)" +
              (ambiguous > 0 ? $", {ambiguous} couleur(s) en double écartée(s)" : ""));
        ObservationVersion++;
    }

    void SetStatus(string status)
    {
        DebugStatus = status;
        if (!debugDraw) return;
        if (Time.time >= nextStatusLog)   // une fois toutes les 2 s, pour ne pas inonder la Console
        {
            nextStatusLog = Time.time + 2f;
            Debug.Log($"[YoloFaceReader] {status}");
        }
    }

    // Texte en haut de l'image de RunYOLO : visible même quand aucun losange ne peut être dessiné.
    void UpdateStatusLabel()
    {
        if (!debugDraw || yolo.displayImage == null)
        {
            if (statusLabel != null) statusLabel.gameObject.SetActive(false);
            if (!debugDraw) HideMarkers();
            return;
        }
        if (statusLabel == null)
        {
            var go = new GameObject("FaceReaderStatus", typeof(RectTransform), typeof(CanvasRenderer), typeof(Text));
            go.transform.SetParent(yolo.displayImage.transform, false);
            statusLabel = go.GetComponent<Text>();
            statusLabel.font = yolo.font != null ? yolo.font : Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            statusLabel.fontSize = 28;
            statusLabel.color = Color.cyan;
            statusLabel.raycastTarget = false;
            statusLabel.horizontalOverflow = HorizontalWrapMode.Wrap;
            statusLabel.verticalOverflow = VerticalWrapMode.Overflow;
            var rt = statusLabel.rectTransform;
            rt.anchorMin = new Vector2(0, 1); rt.anchorMax = new Vector2(1, 1); rt.pivot = new Vector2(0.5f, 1);
            rt.offsetMin = new Vector2(10, -80); rt.offsetMax = new Vector2(-10, -10);
        }
        statusLabel.gameObject.SetActive(true);
        statusLabel.transform.SetAsLastSibling();
        statusLabel.text = DebugStatus;
    }

    void DrawMarker(int index, Vector2 sourcePixel, Color color)
    {
        if (yolo.displayImage == null) return;
        RectTransform rt;
        if (index < markers.Count) rt = markers[index];
        else
        {
            var go = new GameObject("FaceCenterMarker", typeof(RectTransform), typeof(CanvasRenderer), typeof(Image));
            go.transform.SetParent(yolo.displayImage.transform, false);
            go.GetComponent<Image>().raycastTarget = false;
            rt = go.GetComponent<RectTransform>();
            rt.sizeDelta = new Vector2(16, 16);
            rt.localRotation = Quaternion.Euler(0, 0, 45);
            markers.Add(rt);
        }
        rt.gameObject.SetActive(true);
        rt.SetAsLastSibling();
        rt.localPosition = yolo.SourceToDisplay(sourcePixel);
        rt.GetComponent<Image>().color = color;
    }

    void HideMarkers()
    {
        foreach (var m in markers) if (m != null) m.gameObject.SetActive(false);
    }
}
