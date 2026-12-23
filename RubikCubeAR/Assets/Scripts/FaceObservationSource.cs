using System.Collections.Generic;
using UnityEngine;
using Vuforia;

/// Lecture de la couleur du sticker central d'une face : "la face d'axe local 'axis' porte 'color'".
public struct FaceObservation
{
    public Vector3 axis;        // axe local du Model Target (±X, ±Y, ±Z)
    public CubeColor color;
    public float weight;        // confiance (score YOLO, 1 pour la lecture HSV)
}

/// Source d'observations des couleurs des faces, consommée par CubeOverlayCorrection.
/// Implémentée par CubeFaceDetector (seuils HSV) et YoloFaceReader (détections YOLO).
public abstract class FaceObservationSource : MonoBehaviour
{
    [Tooltip("Le GameObject du ModelTarget Vuforia (PAS le prefab overlay)")]
    public ObserverBehaviour modelTarget;

    [Tooltip("Demi-arête du cube réel, en mètres. 0.0286 = demi-taille du Model Target RubikCubeResized (57,2 mm). " +
             "À ajuster si la mesure du cube réel diffère.")]
    public float halfSize = 0.0286f;

    [Tooltip("Lecture d'une face seulement si sa normale est assez tournée vers la caméra (1 = de face)")]
    [Range(0f, 1f)] public float minFacing = 0.4f;

    /// Observations de la dernière lecture.
    public readonly List<FaceObservation> Observations = new();

    /// Incrémenté à chaque nouvelle lecture : CubeOverlayCorrection ne vote qu'une fois par lecture.
    public int ObservationVersion { get; protected set; }

    /// Time.frameCount de l'image d'où viennent les Observations (axes exprimés dans le repère du Model Target
    /// de CETTE frame). Sert à écarter une lecture antérieure à un saut de pose symétrique de Vuforia.
    public int ObservationFrame { get; protected set; } = -1;

    /// Vrai si le Model Target est suivi (statut TRACKED) : la pose est assez fiable pour lire les couleurs.
    public bool IsTracked => modelTarget != null && modelTarget.TargetStatus.Status == Status.TRACKED;

    /// Vrai si Vuforia fournit une pose (TRACKED, EXTENDED_TRACKED ou LIMITED), même peu précise :
    /// l'overlay reste affiché et son orientation est conservée. Faux = cube perdu (NO_POSE).
    public bool HasPose => modelTarget != null && modelTarget.TargetStatus.Status != Status.NO_POSE;
}
