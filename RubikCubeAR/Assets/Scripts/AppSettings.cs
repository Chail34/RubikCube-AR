using UnityEngine;
using UnityEngine.InputSystem;

/// Réglages globaux de l'application (auparavant dans RunYOLO) : orientation paysage, FPS cible,
/// touche Échap pour quitter. Créé automatiquement au lancement, quelle que soit la scène : rien à ajouter aux scènes.
public class AppSettings : MonoBehaviour
{
    public const int TargetFrameRate = 60;
    public const ScreenOrientation Orientation = ScreenOrientation.LandscapeLeft;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Bootstrap()
    {
        if (FindAnyObjectByType<AppSettings>() != null) return;   // Domain Reload désactivé : déjà créé
        var go = new GameObject(nameof(AppSettings));
        DontDestroyOnLoad(go);
        go.AddComponent<AppSettings>();
    }

    void Awake()
    {
        Application.targetFrameRate = TargetFrameRate;
        Screen.orientation = Orientation;
    }

    void Update()
    {
        if (Keyboard.current != null && Keyboard.current.escapeKey.wasPressedThisFrame)
            Application.Quit();
    }
}
