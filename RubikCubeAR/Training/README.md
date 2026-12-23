# Entraînement du modèle YOLO-OBB (détection des stickers)

Ce dossier est **hors de `Assets/`** : Unity ne l'importe pas. Il sert à rendre le modèle
`Assets/ONNX/best.onnx` reproductible (voir `../detection.md` §4-5).

**Protocole complet (capture, annotation, entraînement, mesure) : `../how_to_fix.md` §3-7.**

## Contenu

| Élément | Rôle | État |
|---|---|---|
| `data.yaml` | Classes et chemins du dataset | ✅ modèle d'après les métadonnées de `best.onnx` — à remplacer par l'original s'il existe |
| `dataset/` | Images + labels au format **YOLO OBB** (`images/{train,val,test}`, `labels/{train,val,test}`) | ❌ à ajouter (ou lien ci-dessous) — ignoré par git |
| `best.pt` | Poids PyTorch de l'entraînement actuel | ❌ à ajouter |
| `captures/` | Images capturées depuis l'application (touche **C** dans `RunYOLO`) | rempli automatiquement en éditeur — ignoré par git |
| `raw/<date>_<condition>/` | Captures triées par session, avant annotation (`how_to_fix.md` §3.3) | à créer — ignoré par git |
| `sessions.md` | Journal des sessions de capture (date, appareil, éclairage, fond, état du cube) | à créer |

**Lien vers le dataset (Roboflow / Drive) :** _à compléter_

## Définition des classes

| id | Classe | Définition |
|---|---|---|
| 0-5 | Blue, Green, Orange, Red, White, Yellow | Un sticker : boîte OBB serrée sur le sticker coloré (pas sur le plastique noir). |
| 6 | cube face | _à documenter_ |
| 7 | side_face | _à documenter_ |

## Capturer des images avec la vraie chaîne

- `RunYOLO` : touche **C**, méthode `CaptureFrame()` (à brancher sur un bouton UI) ou `autoCaptureInterval` > 0.
- Chaque capture produit deux images :
  - `frame_*.png` : image caméra complète, orientée comme pour le modèle → **à annoter** ;
  - `input_*.png` : l'entrée 640×640 réellement donnée au modèle → pour vérifier orientation / couleurs.
- En éditeur : `Training/captures/`. Sur téléphone : `<persistentDataPath>/Captures/`
  (Android : `/sdcard/Android/data/<package>/files/Captures`).

## Découpage

Découper **par session de capture / par vidéo**, jamais image par image (des frames voisines dans train et val
gonflent les scores). Garder `test/` figé pour comparer les versions.

## Entraînement

```bash
pip install ultralytics
yolo obb train model=yolov8n-obb.pt data=data.yaml imgsz=640 epochs=150 patience=30 \
     hsv_h=0.0 hsv_s=0.4 hsv_v=0.4 fliplr=0.5 flipud=0.0 degrees=15 mosaic=1.0
```

- `hsv_h=0.0` : **ne jamais décaler la teinte** (la valeur par défaut 0.015 peut transformer un orange en rouge).
- Lire `runs/obb/train*/confusion_matrix.png` : surveiller rouge↔orange et blanc↔jaune.
- `yolo11n-obb.pt` peut remplacer `yolov8n-obb.pt` (même taille) : comparer sur `test/`.

## Export vers Unity

```bash
yolo export model=runs/obb/trainX/weights/best.pt format=onnx imgsz=640 opset=17 simplify=True nms=False
```

- `nms=False` : `RunYOLO` ajoute son propre post-traitement ; la sortie doit rester `(1, 4+nc+1, 8400)`.
- Copier le `.onnx` dans `Assets/ONNX/best.onnx`, et mettre à jour `Assets/ONNX/classes.txt` si les classes changent
  (même ordre que `data.yaml`). `ValidateOutputShape` signale toute incohérence au lancement.
- Les noms des 6 couleurs doivent rester `Blue, Green, Orange, Red, White, Yellow` : `RunYOLO` les convertit
  en `CubeColor` par leur nom (les autres classes sont traitées comme des faces).

## Historique des modèles

| Date | Modèle | Données | % facettes correctes (banc vidéo) | FPS téléphone | Remarques |
|---|---|---|---|---|---|
| 2026-11-25 | yolov8n-obb (`best.onnx`) | ? | ? | ? | modèle actuel, réglages d'entraînement inconnus |
