using System;
using System.Collections.Generic;
using System.IO;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.InputSystem;
using UnityEngine.Video;
using Vuforia;

/*
 *  YOLO (OBB) Inference Script
 *  ===========================
 *
 *  Adapted from the Unity "inference-engine-yolo" sample for the rubik-yolo model,
 *  which is a YOLOv8n-OBB (oriented bounding boxes) model.
 *
 *  Raw model output: (1, 4 + numClasses + 1, 8400)
 *      rows [0..4)              : cx, cy, w, h   (pixels, in the 640x640 letterboxed input)
 *      rows [4..4+numClasses)   : class scores (already sigmoid'ed)
 *      row  [4+numClasses]      : rotation angle (radians, clockwise in image space)
 *
 *  A standard (non-OBB) YOLO output is (1, 4 + numClasses, 8400): set "isOBB" to false for it.
 *
 *  Sources d'image : caméra Vuforia (SampleScene), vidéo de StreamingAssets ou webcam (YoloTest, banc de test
 *  reproductible). Si "Vuforia" est choisi mais qu'il n'y a pas de VuforiaBehaviour dans la scène, la vidéo est utilisée.
 *
 *  Résultat exploitable : la liste "Detections", en pixels de l'image source (origine en haut à gauche).
 *  Capture pour le dataset : touche C, méthode CaptureFrame() (bouton UI) ou capture automatique (autoCaptureInterval).
 *
 *  Backend : sous Direct3D 12, GPUCompute passe par DirectML (Inference Engine 2.6), qui fait planter l'éditeur
 *  avec ce graphe (voir problems.md). RunYOLO bascule alors automatiquement sur le CPU, sauf si allowDirectML est coché.
 *
 *  NMS : un premier NMS axe-aligné (large) est compilé dans le graphe, puis un NMS sur boîtes orientées (IoU rotatif)
 *  est fait en C# sur les quelques boîtes restantes.
 *
 *  Orientation de l'écran, FPS cible et touche Échap : voir AppSettings.
 */

public class RunYOLO : MonoBehaviour
{
    public enum InputSource { Vuforia, Video, Webcam }

    [Tooltip("Drag a YOLO model .onnx file here")]
    public ModelAsset modelAsset;

    [Tooltip("Drag the classes.txt here (one class per line, same order as data.yaml)")]
    public TextAsset classesAsset;

    [Tooltip("Create a Raw Image in the scene and link it here")]
    public RawImage displayImage;

    [Tooltip("Border box texture (optional: a frame is generated if empty)")]
    public Texture2D borderTexture;

    [Tooltip("Select an appropriate font for the labels")]
    public Font font;

    [Tooltip("True for a YOLO-OBB model (extra angle channel at the end of the output)")]
    public bool isOBB = true;

    [Tooltip("Backend used to run the model")]
    public BackendType backend = BackendType.GPUCompute;

    [Tooltip("Autoriser GPUCompute sous Direct3D 12 (DirectML). Désactivé : bascule sur CPU, car DirectML fait planter " +
             "l'éditeur avec ce modèle (Failed to create dml operator).")]
    public bool allowDirectML = false;

    [Tooltip("Exécute une fois le modèle brut au démarrage pour vérifier classes.txt / isOBB. " +
             "Coûteux au lancement : activé seulement dans l'éditeur.")]
    public bool validateModelInEditor = true;

    [Tooltip("Log the number of detections and the best score once per second")]
    public bool logDiagnostics = true;

    [Header("Source d'image")]
    [Tooltip("Vuforia = caméra AR ; Video = fichier de StreamingAssets ; Webcam = première webcam")]
    public InputSource inputSource = InputSource.Vuforia;

    [Tooltip("Fichier vidéo dans StreamingAssets (source Video)")]
    public string videoFilename = "cube.mp4";

    [Tooltip("Retourne l'image verticalement avant le modèle. À régler en comparant une capture (touche C) " +
             "aux images d'entraînement : le cube doit être à l'endroit.")]
    public bool flipInputY = false;

    [Header("Performance")]
    [Tooltip("Lancer une inférence toutes les N frames (1 = chaque frame)")]
    [Min(1)] public int inferenceInterval = 3;

    [Header("Capture pour le dataset")]
    [Tooltip("Capture automatique toutes les N secondes (0 = désactivé). Pratique sur téléphone.")]
    [Min(0)] public float autoCaptureInterval = 0f;

    /// Détection exprimée en pixels de l'image source (après flipInputY), origine en haut à gauche.
    public struct Detection
    {
        public Vector2 center;
        public Vector2 size;
        public float angle;         // radians, sens horaire dans l'image
        public float score;
        public int classID;
        public string label;
        public CubeColor color;     // Unknown pour "cube face" / "side_face"
        public bool IsSticker => color != CubeColor.Unknown;
    }

    /// Détections de la dernière inférence terminée.
    public readonly List<Detection> Detections = new();
    /// Taille de l'image source correspondant à Detections.
    public Vector2Int SourceSize { get; private set; }
    /// Time.frameCount de l'image source utilisée pour Detections.
    public int DetectionsFrame { get; private set; } = -1;

    private Transform displayLocation;
    private Worker worker;
    private string[] labels;
    private CubeColor[] labelColors;
    private RenderTexture targetRT;   // 640x640 letterboxed model input
    private RenderTexture resizeRT;   // source frame resized to fit inside 640x640
    private Sprite borderSprite;
    private Tensor<float> inputTensor;
    private bool inferenceRunning;

    //Image size for the model
    private const int imageWidth = 640;
    private const int imageHeight = 640;

    // Ultralytics pads with gray (114, 114, 114)
    static readonly Color letterboxColor = new Color(114f / 255f, 114f / 255f, 114f / 255f, 1f);

    // Sources
    Texture2D camTex;
    VideoPlayer video;
    WebCamTexture webcam;
    Texture currentSource;
    float lbScale;
    Vector2Int lbPad;

    float nextAutoCapture;
    int captureIndex;

    List<GameObject> boxPool = new();

    [Tooltip("Intersection over union threshold used for non-maximum suppression (IoU sur boîtes orientées)")]
    [SerializeField, Range(0, 1)]
    float iouThreshold = 0.5f;

    [Tooltip("Seuil du premier NMS axe-aligné, dans le graphe. Plus large que iouThreshold : il ne doit retirer que " +
             "les doublons évidents, le NMS rotatif en C# fait le reste.")]
    [SerializeField, Range(0, 1)]
    float axisAlignedIouThreshold = 0.7f;

    [Tooltip("Confidence score threshold used for non-maximum suppression")]
    [SerializeField, Range(0, 1)]
    float scoreThreshold = 0.4f;

    Tensor<float> centersToCorners;
    float nextLogTime;
    int[] classGroups;          // groupe de NMS par classe : 0 = stickers, 1.. = classes de face
    float displayedScale = 1f;  // letterbox de l'image actuellement affichée
    Vector2Int displayedPad;
    readonly List<Candidate> candidates = new();

    struct Candidate { public float cx, cy, w, h, angle, score; public int id; }

    //bounding box data (display space)
    public struct BoundingBox
    {
        public float centerX;
        public float centerY;
        public float width;
        public float height;
        public float angle;     // radians, clockwise in image space
        public float score;
        public int classID;
        public string label;
    }

    void Start()
    {
        //Parse neural net labels. Handles CRLF line endings and a trailing empty line.
        labels = classesAsset.text.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
        labelColors = new CubeColor[labels.Length];
        for (int i = 0; i < labels.Length; i++)
        {
            labels[i] = labels[i].Trim();
            labelColors[i] = LabelToColor(labels[i]);
        }

        backend = ResolveBackend(backend);
        LoadModel();

        targetRT = new RenderTexture(imageWidth, imageHeight, 0);
        inputTensor = new Tensor<float>(new TensorShape(1, 3, imageHeight, imageWidth));

        displayLocation = displayImage.transform;

        SetupInput();

        if (borderTexture == null) borderTexture = GenerateBorderTexture();
        borderSprite = Sprite.Create(borderTexture, new Rect(0, 0, borderTexture.width, borderTexture.height),
                                     new Vector2(0.5f, 0.5f), 100f, 0, SpriteMeshType.FullRect, new Vector4(4, 4, 4, 4));
    }

    /// Nom de classe -> couleur du cube ("Blue" -> CubeColor.Blue). Unknown pour les classes de face.
    public static CubeColor LabelToColor(string label) =>
        Enum.TryParse(label, true, out CubeColor c) && c != CubeColor.Unknown ? c : CubeColor.Unknown;

    // GPUCompute + Direct3D 12 = DirectML (GfxDeviceBackend) dans Inference Engine 2.6 : crash natif avec ce graphe.
    BackendType ResolveBackend(BackendType requested)
    {
        if (requested == BackendType.GPUCompute && !allowDirectML && SystemInfo.supportsMachineLearning &&
            SystemInfo.graphicsDeviceType == UnityEngine.Rendering.GraphicsDeviceType.Direct3D12)
        {
            Debug.LogWarning("[RunYOLO] GPUCompute sous Direct3D 12 utiliserait DirectML, qui fait planter Unity avec ce modèle : " +
                             "bascule sur le CPU. Pour rester sur GPU : Project Settings > Player > Direct3D11 en premier.");
            return BackendType.CPU;
        }
        return requested;
    }

    void LoadModel()
    {
        var model1 = ModelLoader.Load(modelAsset);
        int numClasses = labels.Length;

        if (Application.isEditor && validateModelInEditor) ValidateOutputShape(model1, numClasses);

        centersToCorners = new Tensor<float>(new TensorShape(4, 4),
        new float[]
        {
                    1,      0,      1,      0,
                    0,      1,      0,      1,
                    -0.5f,  0,      0.5f,   0,
                    0,      -0.5f,  0,      0.5f
        });

        // NMS groups: the 6 sticker colours compete with each other (a sticker has only one colour),
        // but each face class (cube face, side_face) is in its own group so that it never suppresses
        // the stickers it contains. Groups are separated by shifting the boxes far away (4096 px > 640).
        var groupOffsets = new float[numClasses];
        classGroups = new int[numClasses];
        int group = 0;
        for (int c = 0; c < numClasses; c++)
        {
            classGroups[c] = labelColors[c] != CubeColor.Unknown ? 0 : ++group;
            groupOffsets[c] = classGroups[c] * 4096f;
        }

        // Post-processing added on top of the raw model:
        // split the output into boxes / class scores / angle, then run NMS.
        var graph = new FunctionalGraph();
        var inputs = graph.AddInputs(model1);
        var modelOutput = Functional.Forward(model1, inputs)[0];                         //shape=(1, 4+nc(+1), 8400)
        var boxCoords = modelOutput[0, 0..4, ..].Transpose(0, 1);                         //shape=(8400,4)
        // Only the class rows: the angle row must NOT be part of the score max/argmax.
        var allScores = modelOutput[0, 4..(4 + numClasses), ..];                          //shape=(nc,8400)
        var scores = Functional.ReduceMax(allScores, 0);                                  //shape=(8400)
        var classIDs = Functional.ArgMax(allScores, 0);                                   //shape=(8400)
        var boxCorners = Functional.MatMul(boxCoords, Functional.Constant(centersToCorners)); //shape=(8400,4)
        var offsets = Functional.IndexSelect(Functional.Constant(groupOffsets), 0, classIDs).Unsqueeze(1); //shape=(8400,1)
        // First, loose axis-aligned NMS (oriented boxes at 45° overlap a lot in axis-aligned IoU);
        // the oriented NMS is done in C# on the few remaining boxes (RotatedNMS).
        var indices = Functional.NMS(boxCorners + offsets, scores, axisAlignedIouThreshold, scoreThreshold); //shape=(N)
        var coords = Functional.IndexSelect(boxCoords, 0, indices);                       //shape=(N,4)
        var labelIDs = Functional.IndexSelect(classIDs, 0, indices);                      //shape=(N)
        var keptScores = Functional.IndexSelect(scores, 0, indices);                      //shape=(N)

        if (isOBB)
        {
            var angles = modelOutput[0, 4 + numClasses, ..];                              //shape=(8400)
            var keptAngles = Functional.IndexSelect(angles, 0, indices);                  //shape=(N)
            worker = new Worker(graph.Compile(coords, labelIDs, keptScores, keptAngles), backend);
        }
        else
        {
            worker = new Worker(graph.Compile(coords, labelIDs, keptScores), backend);
        }
    }

    // Runs the raw model once on a blank image to check that classes.txt / isOBB match the model output.
    void ValidateOutputShape(Model model, int numClasses)
    {
        using var probe = new Worker(model, backend);
        using var blank = new Tensor<float>(new TensorShape(1, 3, imageHeight, imageWidth));
        probe.Schedule(blank);
        var shape = probe.PeekOutput().shape;
        int expected = 4 + numClasses + (isOBB ? 1 : 0);
        if (shape.rank != 3 || shape[1] != expected)
            Debug.LogError($"[RunYOLO] Model output shape {shape} does not match {numClasses} classes " +
                           $"(isOBB={isOBB}, expected (1, {expected}, N)). Check classes.txt and the isOBB flag.");
        else
            Debug.Log($"[RunYOLO] Model output {shape}, {numClasses} classes, OBB={isOBB}.");
    }

    void SetupInput()
    {
        if (inputSource == InputSource.Vuforia && FindAnyObjectByType<VuforiaBehaviour>() == null)
        {
            Debug.LogWarning("[RunYOLO] No VuforiaBehaviour in the scene: falling back to the video source.");
            inputSource = InputSource.Video;
        }

        switch (inputSource)
        {
            case InputSource.Vuforia:
                VuforiaApplication.Instance.OnVuforiaStarted += OnVuforiaStarted;
                if (VuforiaApplication.Instance.IsRunning) OnVuforiaStarted();
                break;

            case InputSource.Video:
                video = gameObject.AddComponent<VideoPlayer>();
                video.renderMode = VideoRenderMode.APIOnly;
                video.source = VideoSource.Url;
                video.url = Path.Join(Application.streamingAssetsPath, videoFilename);
                video.audioOutputMode = VideoAudioOutputMode.None;
                video.isLooping = true;
                video.Play();
                break;

            case InputSource.Webcam:
                webcam = new WebCamTexture(1280, 720);
                webcam.Play();
                break;
        }
    }

    void OnVuforiaStarted() =>
        VuforiaBehaviour.Instance.CameraDevice.SetFrameFormat(PixelFormat.RGB888, true);

    private void Update()
    {
        if (inferenceRunning || Time.frameCount % inferenceInterval != 0)
            return;

        currentSource = AcquireFrame();
        if (currentSource == null) return;

        bool captureRequested = Keyboard.current != null && Keyboard.current.cKey.wasPressedThisFrame;
        if (autoCaptureInterval > 0 && Time.time >= nextAutoCapture)
        {
            nextAutoCapture = Time.time + autoCaptureInterval;
            captureRequested = true;
        }

        ExecuteML();

        if (captureRequested) CaptureFrame();
    }

    // Returns the current source frame, or null if none is available yet.
    Texture AcquireFrame()
    {
        switch (inputSource)
        {
            case InputSource.Vuforia:
                if (!VuforiaApplication.Instance.IsRunning) return null;
                var img = VuforiaBehaviour.Instance.CameraDevice.GetCameraImage(PixelFormat.RGB888);
                if (img == null) return null;   // Vuforia not started yet
                if (camTex == null || camTex.width != img.Width || camTex.height != img.Height)
                    camTex = new Texture2D(img.Width, img.Height, TextureFormat.RGB24, false);
                img.CopyToTexture(camTex, false);
                return camTex;

            case InputSource.Video:
                return video != null && video.isPrepared ? video.texture : null;

            case InputSource.Webcam:
                return webcam != null && webcam.width > 16 ? webcam : null;   // width is 16 until the first frame
        }
        return null;
    }

    bool FlipSource => flipInputY ^ (webcam != null && webcam.videoVerticallyMirrored);

    // Letterbox like ultralytics: keep the aspect ratio, fit into 640x640, pad with gray.
    // Returns the scale and padding so boxes can be mapped back to the source image.
    public void Letterbox(Texture source, out float scale, out Vector2Int pad)
    {
        scale = Mathf.Min((float)imageWidth / source.width, (float)imageHeight / source.height);
        int w = Mathf.Clamp(Mathf.RoundToInt(source.width * scale), 1, imageWidth);
        int h = Mathf.Clamp(Mathf.RoundToInt(source.height * scale), 1, imageHeight);
        pad = new Vector2Int((imageWidth - w) / 2, (imageHeight - h) / 2);

        if (resizeRT == null || resizeRT.width != w || resizeRT.height != h)
        {
            if (resizeRT != null) resizeRT.Release();
            resizeRT = new RenderTexture(w, h, 0, targetRT.format);
        }
        BlitOriented(source, resizeRT);

        var prev = RenderTexture.active;
        RenderTexture.active = targetRT;
        GL.Clear(false, true, letterboxColor);
        RenderTexture.active = prev;

        // The padding is (almost) symmetric, so the bottom-left origin of CopyTexture does not matter.
        Graphics.CopyTexture(resizeRT, 0, 0, 0, 0, w, h, targetRT, 0, 0, pad.x, pad.y);
    }

    void BlitOriented(Texture source, RenderTexture dest)
    {
        if (FlipSource) Graphics.Blit(source, dest, new Vector2(1, -1), new Vector2(0, 1));
        else Graphics.Blit(source, dest);
    }

    public void ExecuteML()
    {
        Letterbox(currentSource, out lbScale, out lbPad);   // keep these to map boxes back to source pixels
        TextureConverter.ToTensor(targetRT, inputTensor, default);
        RunInferenceAsync(new Vector2Int(currentSource.width, currentSource.height), lbScale, lbPad, Time.frameCount);
    }

    // Asynchronous readback: the main thread is not blocked while the GPU runs the model.
    async void RunInferenceAsync(Vector2Int sourceSize, float scale, Vector2Int pad, int frame)
    {
        inferenceRunning = true;
        try
        {
            worker.Schedule(inputTensor);

            using var output = await (worker.PeekOutput("output_0") as Tensor<float>).ReadbackAndCloneAsync();
            if (worker == null) return;
            using var labelIDs = await (worker.PeekOutput("output_1") as Tensor<int>).ReadbackAndCloneAsync();
            if (worker == null) return;
            using var scores = await (worker.PeekOutput("output_2") as Tensor<float>).ReadbackAndCloneAsync();
            if (worker == null) return;
            using var angles = isOBB ? await (worker.PeekOutput("output_3") as Tensor<float>).ReadbackAndCloneAsync() : null;
            if (worker == null || this == null) return;

            displayImage.texture = targetRT;
            displayedScale = scale;
            displayedPad = pad;
            ClearAnnotations();
            Detections.Clear();
            SourceSize = sourceSize;
            DetectionsFrame = frame;

            float displayWidth = displayImage.rectTransform.rect.width;
            float displayHeight = displayImage.rectTransform.rect.height;

            float scaleX = displayWidth / imageWidth;
            float scaleY = displayHeight / imageHeight;

            candidates.Clear();
            for (int n = 0; n < Mathf.Min(output.shape[0], 300); n++)
                candidates.Add(new Candidate
                {
                    cx = output[n, 0], cy = output[n, 1], w = output[n, 2], h = output[n, 3],
                    angle = angles != null ? angles[n] : 0f, score = scores[n], id = labelIDs[n],
                });
            RotatedNMS(candidates, iouThreshold);

            int boxesFound = candidates.Count;
            float bestScore = 0;
            for (int n = 0; n < Mathf.Min(boxesFound, 200); n++)
            {
                var c = candidates[n];
                int id = c.id;
                string label = id >= 0 && id < labels.Length ? labels[id] : $"class {id}";

                // 640x640 letterboxed coordinates -> source image pixels (origin top-left)
                Detections.Add(new Detection
                {
                    center = new Vector2((c.cx - pad.x) / scale, (c.cy - pad.y) / scale),
                    size = new Vector2(c.w / scale, c.h / scale),
                    angle = c.angle,
                    score = c.score,
                    classID = id,
                    label = label,
                    color = id >= 0 && id < labelColors.Length ? labelColors[id] : CubeColor.Unknown,
                });

                var box = new BoundingBox
                {
                    centerX = c.cx * scaleX - displayWidth / 2,
                    centerY = c.cy * scaleY - displayHeight / 2,
                    width = c.w * scaleX,
                    height = c.h * scaleY,
                    angle = c.angle,
                    score = c.score,
                    classID = id,
                    label = label,
                };
                bestScore = Mathf.Max(bestScore, box.score);
                DrawBox(box, n, displayHeight * 0.03f);
            }

            if (logDiagnostics && Time.time >= nextLogTime)
            {
                nextLogTime = Time.time + 1f;
                Debug.Log($"[RunYOLO] {boxesFound} detections, best score {bestScore:0.00}");
            }
        }
        finally
        {
            inferenceRunning = false;
        }
    }

    /// Pixel de l'image source (origine en haut à gauche) -> position locale dans displayImage
    /// (pour dessiner par-dessus l'image affichée, ex. les centres projetés de YoloFaceReader).
    public Vector2 SourceToDisplay(Vector2 sourcePixel)
    {
        var rect = displayImage.rectTransform.rect;
        float x = (sourcePixel.x * displayedScale + displayedPad.x) * rect.width / imageWidth - rect.width / 2;
        float y = (sourcePixel.y * displayedScale + displayedPad.y) * rect.height / imageHeight - rect.height / 2;
        return new Vector2(x, -y);   // UI : y vers le haut
    }

    // NMS glouton sur boîtes orientées : une boîte est retirée si elle recouvre (IoU rotatif) une boîte
    // de meilleur score du même groupe (les 6 couleurs ensemble, chaque classe de face à part).
    void RotatedNMS(List<Candidate> boxes, float threshold)
    {
        boxes.Sort((a, b) => b.score.CompareTo(a.score));
        for (int i = 0; i < boxes.Count; i++)
        {
            int gi = GroupOf(boxes[i].id);
            for (int j = boxes.Count - 1; j > i; j--)
                if (GroupOf(boxes[j].id) == gi && RotatedIoU(boxes[i], boxes[j]) > threshold)
                    boxes.RemoveAt(j);
        }
    }

    int GroupOf(int id) => classGroups != null && id >= 0 && id < classGroups.Length ? classGroups[id] : -1;

    static readonly List<Vector2> clipA = new(), clipB = new();

    static float RotatedIoU(in Candidate a, in Candidate b)
    {
        // Rejet rapide par les cercles englobants.
        float ra = 0.5f * Mathf.Sqrt(a.w * a.w + a.h * a.h), rb = 0.5f * Mathf.Sqrt(b.w * b.w + b.h * b.h);
        float dx = a.cx - b.cx, dy = a.cy - b.cy;
        if (dx * dx + dy * dy >= (ra + rb) * (ra + rb)) return 0f;

        FillCorners(a, clipA);
        FillCorners(b, clipB);
        float inter = Mathf.Abs(PolygonArea(ClipConvex(clipA, clipB)));
        float union = a.w * a.h + b.w * b.h - inter;
        return union > 0f ? inter / union : 0f;
    }

    static void FillCorners(in Candidate c, List<Vector2> pts)
    {
        pts.Clear();
        float cos = Mathf.Cos(c.angle), sin = Mathf.Sin(c.angle), hw = c.w / 2, hh = c.h / 2;
        // Sens trigonométrique constant (requis par le découpage de Sutherland-Hodgman).
        pts.Add(new Vector2(c.cx + (-hw) * cos - (-hh) * sin, c.cy + (-hw) * sin + (-hh) * cos));
        pts.Add(new Vector2(c.cx + ( hw) * cos - (-hh) * sin, c.cy + ( hw) * sin + (-hh) * cos));
        pts.Add(new Vector2(c.cx + ( hw) * cos - ( hh) * sin, c.cy + ( hw) * sin + ( hh) * cos));
        pts.Add(new Vector2(c.cx + (-hw) * cos - ( hh) * sin, c.cy + (-hw) * sin + ( hh) * cos));
    }

    // Découpe le polygone convexe "subject" par le polygone convexe "clip" (Sutherland-Hodgman).
    static List<Vector2> ClipConvex(List<Vector2> subject, List<Vector2> clip)
    {
        var output = new List<Vector2>(subject);
        float orientation = Mathf.Sign(PolygonArea(clip));
        for (int e = 0; e < clip.Count && output.Count > 0; e++)
        {
            Vector2 c1 = clip[e], c2 = clip[(e + 1) % clip.Count];
            var input = output;
            output = new List<Vector2>(input.Count + 2);
            for (int i = 0; i < input.Count; i++)
            {
                Vector2 p = input[i], q = input[(i + 1) % input.Count];
                bool pIn = orientation * Cross(c2 - c1, p - c1) >= 0;
                bool qIn = orientation * Cross(c2 - c1, q - c1) >= 0;
                if (pIn) output.Add(p);
                if (pIn != qIn) output.Add(Intersect(p, q, c1, c2));
            }
        }
        return output;
    }

    static float Cross(Vector2 a, Vector2 b) => a.x * b.y - a.y * b.x;

    static Vector2 Intersect(Vector2 p, Vector2 q, Vector2 a, Vector2 b)
    {
        Vector2 r = q - p, s = b - a;
        float denom = Cross(r, s);
        if (Mathf.Abs(denom) < 1e-9f) return p;
        return p + r * (Cross(a - p, s) / denom);
    }

    static float PolygonArea(List<Vector2> poly)
    {
        float area = 0;
        for (int i = 0; i < poly.Count; i++) area += Cross(poly[i], poly[(i + 1) % poly.Count]);
        return area * 0.5f;
    }

    /// Sauvegarde l'image source (orientée comme pour le modèle) et l'entrée 640x640 du modèle.
    /// Éditeur : <projet>/Training/captures ; appareil : <persistentDataPath>/Captures.
    public void CaptureFrame()
    {
        if (currentSource == null) return;

        string dir = Application.isEditor
            ? Path.GetFullPath(Path.Combine(Application.dataPath, "..", "Training", "captures"))
            : Path.Combine(Application.persistentDataPath, "Captures");
        Directory.CreateDirectory(dir);
        string stamp = $"{DateTime.Now:yyyyMMdd_HHmmss}_{captureIndex++:000}";

        var full = RenderTexture.GetTemporary(currentSource.width, currentSource.height, 0);
        BlitOriented(currentSource, full);
        File.WriteAllBytes(Path.Combine(dir, $"frame_{stamp}.png"), EncodeRT(full));
        RenderTexture.ReleaseTemporary(full);

        File.WriteAllBytes(Path.Combine(dir, $"input_{stamp}.png"), EncodeRT(targetRT));
        Debug.Log($"[RunYOLO] Capture saved in {dir} ({stamp})");
    }

    static byte[] EncodeRT(RenderTexture rt)
    {
        var prev = RenderTexture.active;
        RenderTexture.active = rt;
        var tex = new Texture2D(rt.width, rt.height, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0);
        tex.Apply();
        RenderTexture.active = prev;
        byte[] png = tex.EncodeToPNG();
        Destroy(tex);
        return png;
    }

    // Simple 32x32 frame (white border, transparent inside) used when no border texture is assigned.
    static Texture2D GenerateBorderTexture()
    {
        const int size = 32, thickness = 3;
        var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
        var pixels = new Color32[size * size];
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
            {
                bool border = x < thickness || y < thickness || x >= size - thickness || y >= size - thickness;
                pixels[y * size + x] = border ? new Color32(255, 255, 255, 255) : new Color32(0, 0, 0, 0);
            }
        tex.SetPixels32(pixels);
        tex.Apply();
        return tex;
    }

    public static Color ClassColor(string label) => label switch
    {
        "Blue" => new Color(0.2f, 0.4f, 1f),
        "Green" => Color.green,
        "Orange" => new Color(1f, 0.55f, 0f),
        "Red" => Color.red,
        "White" => Color.white,
        "Yellow" => Color.yellow,
        _ => Color.magenta,     // cube face / others
    };

    public void DrawBox(BoundingBox box, int id, float fontSize)
    {
        //Create the bounding box graphic or get from pool
        GameObject panel;
        if (id < boxPool.Count)
        {
            panel = boxPool[id];
            panel.SetActive(true);
        }
        else
        {
            panel = CreateNewBox(Color.yellow);
        }
        //Set box position (UI y axis points up, image y axis points down)
        panel.transform.localPosition = new Vector3(box.centerX, -box.centerY);
        // Angle is clockwise in image space -> negative Z rotation in UI space
        panel.transform.localRotation = Quaternion.Euler(0, 0, -box.angle * Mathf.Rad2Deg);

        //Set box size
        RectTransform rt = panel.GetComponent<RectTransform>();
        rt.sizeDelta = new Vector2(box.width, box.height);

        var color = ClassColor(box.label);
        panel.GetComponent<UnityEngine.UI.Image>().color = color;

        //Set label text
        var label = panel.GetComponentInChildren<Text>();
        label.text = $"{box.label} {box.score:0.00}";
        label.color = color;
        label.fontSize = Mathf.Max(8, (int)fontSize);
    }

    public GameObject CreateNewBox(Color color)
    {
        //Create the box and set image

        var panel = new GameObject("ObjectBox");
        panel.AddComponent<CanvasRenderer>();
        UnityEngine.UI.Image img = panel.AddComponent< UnityEngine.UI.Image>();
        img.color = color;
        img.sprite = borderSprite;
        img.type = UnityEngine.UI.Image.Type.Sliced;
        img.raycastTarget = false;
        panel.transform.SetParent(displayLocation, false);

        //Create the label

        var text = new GameObject("ObjectLabel");
        text.AddComponent<CanvasRenderer>();
        text.transform.SetParent(panel.transform, false);
        Text txt = text.AddComponent<Text>();
        txt.font = font;
        txt.color = color;
        txt.fontSize = 40;
        txt.horizontalOverflow = HorizontalWrapMode.Overflow;
        txt.raycastTarget = false;

        RectTransform rt2 = text.GetComponent<RectTransform>();
        rt2.offsetMin = new Vector2(20, rt2.offsetMin.y);
        rt2.offsetMax = new Vector2(0, rt2.offsetMax.y);
        rt2.offsetMin = new Vector2(rt2.offsetMin.x, 0);
        rt2.offsetMax = new Vector2(rt2.offsetMax.x, 30);
        rt2.anchorMin = new Vector2(0, 0);
        rt2.anchorMax = new Vector2(1, 1);

        boxPool.Add(panel);
        return panel;
    }

    public void ClearAnnotations()
    {
        foreach (var box in boxPool)
        {
            box.SetActive(false);
        }
    }

    void OnDestroy()
    {
        if (inputSource == InputSource.Vuforia && VuforiaApplication.Instance != null)
            VuforiaApplication.Instance.OnVuforiaStarted -= OnVuforiaStarted;
        if (webcam != null) webcam.Stop();
        centersToCorners?.Dispose();
        inputTensor?.Dispose();
        worker?.Dispose();
        worker = null;
        if (resizeRT != null) resizeRT.Release();
        if (targetRT != null) targetRT.Release();
    }
}
