using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Vuforia;

/// Menu Tools/Tracking : applique dans SampleScene les corrections de suivi décrites dans cube_tracking.md.
public static class TrackingSetupTools
{
    const string VuforiaScenePath = "Assets/Scenes/SampleScene.unity";

    [MenuItem("Tools/Tracking/Apply Tracking Fixes to SampleScene")]
    public static void ApplyTrackingFixes()
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        Scene scene = EditorSceneManager.OpenScene(VuforiaScenePath, OpenSceneMode.Single);

        var done = new List<string>();
        int targets = 0;
        foreach (var root in scene.GetRootGameObjects())
        foreach (var mt in root.GetComponentsInChildren<ModelTargetBehaviour>(true))
        {
            targets++;
            var go = mt.gameObject;

            // 1. Advanced Model Target (base entraînée, aucune Guide View) → NoGuideView.
            var so = new SerializedObject(mt);
            var mode = so.FindProperty("mGuideViewDisplayMode");
            var dataSet = so.FindProperty("mDataSetPath");
            if (mode != null && dataSet != null && IsAdvancedDataSet(dataSet.stringValue) &&
                mode.intValue != (int)ModelTargetBehaviour.GuideViewDisplayMode.NoGuideView)
            {
                mode.intValue = (int)ModelTargetBehaviour.GuideViewDisplayMode.NoGuideView;
                so.ApplyModifiedProperties();
                done.Add($"{go.name} : Guide View → NoGuideView (base Advanced, sans Guide View)");
            }

            // 2. Moniteur de suivi.
            if (go.GetComponent<CubeTrackingMonitor>() == null)
            {
                Undo.AddComponent<CubeTrackingMonitor>(go).modelTarget = mt;
                done.Add($"{go.name} : CubeTrackingMonitor ajouté");
            }

            // 3. Stabilisateur de l'overlay : racine = enfant direct du Model Target qui contient l'overlay orienté.
            var correction = go.GetComponentInChildren<CubeOverlayCorrection>(true);
            if (correction != null && correction.overlay != null && go.GetComponent<CubeOverlayStabilizer>() == null)
            {
                Transform overlayRoot = correction.overlay;
                while (overlayRoot.parent != null && overlayRoot.parent != go.transform) overlayRoot = overlayRoot.parent;
                if (overlayRoot.parent == go.transform)
                {
                    var stab = Undo.AddComponent<CubeOverlayStabilizer>(go);
                    stab.modelTarget = mt;
                    stab.overlayRoot = overlayRoot;
                    done.Add($"{go.name} : CubeOverlayStabilizer ajouté (racine '{overlayRoot.name}')");
                }
            }

            // 4. halfSize des lecteurs = demi-taille du Model Target, s'ils sont encore à une valeur très différente.
            var lengthProp = so.FindProperty("mLength");
            float edge = lengthProp != null ? lengthProp.floatValue : 0f;
            foreach (var reader in go.GetComponentsInChildren<FaceObservationSource>(true))
            {
                if (edge <= 0f || Mathf.Abs(2f * reader.halfSize / edge - 1f) <= 0.03f) continue;
                Undo.RecordObject(reader, "Tracking fixes");
                reader.halfSize = edge / 2f;
                done.Add($"{reader.GetType().Name}.halfSize → {edge / 2f:0.0000} m");
            }
        }

        if (targets == 0)
        {
            EditorUtility.DisplayDialog("Tracking", $"Aucun ModelTargetBehaviour dans {VuforiaScenePath}.", "OK");
            return;
        }
        EditorSceneManager.MarkSceneDirty(scene);
        EditorSceneManager.SaveScene(scene);
        EditorUtility.DisplayDialog("Tracking — ✅ Succès",
            done.Count == 0
                ? "✅ Rien à changer : les corrections de suivi sont déjà appliquées."
                : "✅ Succès, scène enregistrée :\n\n• " + string.Join("\n• ", done), "OK");
    }

    /// Base Advanced (reconnaissance entraînée 360°) : point d'entrée « (none) » entraîné, aucune Guide View.
    static bool IsAdvancedDataSet(string dataSetPath)
    {
        string path = Path.Combine(Application.streamingAssetsPath, dataSetPath);
        if (!File.Exists(path)) return false;
        string xml = File.ReadAllText(path);
        return xml.Contains("trained=\"yes\"") && !xml.Contains("image=");
    }
}
