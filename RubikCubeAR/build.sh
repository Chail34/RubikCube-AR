#!/usr/bin/env bash
# =============================================================================
#  build.sh — installe ce qu'il faut pour ouvrir RubikCubeAR sous Linux Mint
#             (ou Ubuntu / Debian) puis lance le projet dans l'éditeur Unity.
#
#  Usage :  ./build.sh [options]
#     --no-launch       installe / vérifie tout mais ne lance pas Unity
#     --android         installe aussi le module Android (SDK/NDK/JDK) pour
#                       générer un APK (le seul moyen de tester Vuforia depuis Linux)
#     --convert-video   crée Assets/StreamingAssets/cube.webm (VP8) à partir de
#                       cube.mp4 : l'éditeur Linux ne lit pas le H.264
#     --clean-library   supprime Library/ (cache Unity) avant de lancer : à utiliser
#                       si le projet a déjà été ouvert avec un .tgz Vuforia cassé
#     -h | --help       affiche cette aide
#
#  Rien dans le code du projet n'est modifié par ce script.
#  Voir portage.md pour les explications.
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------- paramètres
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$PROJECT_DIR/.." && pwd)"
VERSION_FILE="$PROJECT_DIR/ProjectSettings/ProjectVersion.txt"
VUFORIA_TGZ="$PROJECT_DIR/Packages/com.ptc.vuforia.engine-11.4.4.tgz"

UNITY_VERSION="$(sed -n 's/^m_EditorVersion: *//p' "$VERSION_FILE" | tr -d '\r')"
UNITY_CHANGESET="$(sed -n 's/^m_EditorVersionWithRevision: .*(\(.*\)).*/\1/p' "$VERSION_FILE" | tr -d '\r')"

LAUNCH=1; ANDROID=0; CONVERT_VIDEO=0; CLEAN_LIBRARY=0
for arg in "$@"; do
  case "$arg" in
    --no-launch)      LAUNCH=0 ;;
    --android)        ANDROID=1 ;;
    --convert-video)  CONVERT_VIDEO=1 ;;
    --clean-library)  CLEAN_LIBRARY=1 ;;
    -h|--help)        sed -n '2,19p' "$0"; exit 0 ;;
    *) echo "Option inconnue : $arg (voir --help)"; exit 1 ;;
  esac
done

info() { printf '\033[1;34m[build]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m  %s\n' "$*"; }
die()  { printf '\033[1;31m[err]\033[0m   %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -ne 0 ] || die "Ne pas lancer ce script avec sudo : il demandera le mot de passe lui-même."
command -v apt-get >/dev/null || die "Ce script vise Linux Mint / Ubuntu / Debian (apt)."
[ "$(uname -m)" = "x86_64" ] || die "L'éditeur Unity Linux n'existe qu'en x86_64."
[ -n "$UNITY_VERSION" ] || die "Version Unity introuvable dans $VERSION_FILE"

info "Projet        : $PROJECT_DIR"
info "Unity requis  : $UNITY_VERSION ($UNITY_CHANGESET)"

# ------------------------------------------------- 1. paquets système (apt)
# Choisit la variante « t64 » d'un paquet si elle existe (Mint 22 / Ubuntu 24.04).
pick() { if apt-cache show "${1}t64" >/dev/null 2>&1; then echo "${1}t64"; else echo "$1"; fi; }

info "1/6 Paquets système…"
sudo apt-get update -qq
PKGS=(git git-lfs curl wget gpg ca-certificates
      "$(pick libgtk-3-0)" "$(pick libasound2)" libnss3 libgbm1 libglu1-mesa
      libvulkan1 mesa-vulkan-drivers v4l-utils)
[ "$CONVERT_VIDEO" -eq 1 ] && PKGS+=(ffmpeg)
sudo apt-get install -y "${PKGS[@]}"

# Accès à la webcam (YoloTest en source Webcam) : groupe « video ».
if ! id -nG "$USER" | grep -qw video; then
  sudo usermod -aG video "$USER"
  warn "Ajouté au groupe 'video' : se déconnecter / reconnecter pour que la webcam soit accessible."
fi

# ------------------------------------------------- 2. Git LFS (cause n°1 des erreurs Vuforia)
info "2/6 Fichiers Git LFS…"
git -C "$REPO_DIR" lfs install --local >/dev/null
git -C "$REPO_DIR" lfs pull

# Un pointeur LFS fait ~130 octets ; le vrai package Vuforia fait ~130 Mo.
size=$(stat -c %s "$VUFORIA_TGZ" 2>/dev/null || echo 0)
if [ "$size" -lt 1000000 ]; then
  die "$VUFORIA_TGZ ne fait que $size octets : c'est encore un pointeur LFS.
       Vérifier le quota LFS du dépôt GitHub ou copier le fichier depuis une autre machine."
fi
info "    Vuforia .tgz OK ($((size / 1024 / 1024)) Mo)"

# ------------------------------------------------- 3. Unity Hub
info "3/6 Unity Hub…"
if ! command -v unityhub >/dev/null; then
  wget -qO - https://hub.unity3d.com/linux/keys/public \
    | gpg --dearmor | sudo tee /usr/share/keyrings/Unity_Technologies_ApS.gpg >/dev/null
  echo "deb [signed-by=/usr/share/keyrings/Unity_Technologies_ApS.gpg] https://hub.unity3d.com/linux/repos/deb stable main" \
    | sudo tee /etc/apt/sources.list.d/unityhub.list >/dev/null
  sudo apt-get update -qq
  sudo apt-get install -y unityhub
fi

# La CLI du Hub s'appelle « unityhub -- --headless … » ou « unityhub --headless … »
# selon la version : on teste les deux.
hub() {
  if unityhub -- --headless help >/dev/null 2>&1; then unityhub -- --headless "$@"
  else unityhub --headless "$@"; fi
}

# ------------------------------------------------- 4. Éditeur Unity (+ Android)
info "4/6 Éditeur Unity $UNITY_VERSION…"
find_editor() {
  local base
  for base in "$(hub install-path --get 2>/dev/null | tail -n1)" "$HOME/Unity/Hub/Editor"; do
    [ -n "$base" ] && [ -x "$base/$UNITY_VERSION/Editor/Unity" ] && { echo "$base/$UNITY_VERSION/Editor/Unity"; return; }
  done
}
UNITY_BIN="$(find_editor || true)"
if [ -z "$UNITY_BIN" ]; then
  hub install --version "$UNITY_VERSION" --changeset "$UNITY_CHANGESET"
  UNITY_BIN="$(find_editor || true)"
fi
[ -n "$UNITY_BIN" ] || die "Éditeur introuvable après installation. L'installer à la main depuis Unity Hub (Installs > Install Editor > Archive : $UNITY_VERSION)."
info "    Éditeur : $UNITY_BIN"

if [ "$ANDROID" -eq 1 ]; then
  info "    Module Android (SDK, NDK, OpenJDK)…"
  hub install-modules --version "$UNITY_VERSION" -m android --childModules || \
    warn "Installation du module Android échouée : l'ajouter depuis Unity Hub > Installs > $UNITY_VERSION > Add modules."
fi

# ------------------------------------------------- 5. Préparation du projet
info "5/6 Préparation du projet…"
if [ "$CLEAN_LIBRARY" -eq 1 ] && [ -d "$PROJECT_DIR/Library" ]; then
  info "    Suppression de Library/ (sera régénéré, premier import plus long)"
  rm -rf "$PROJECT_DIR/Library"
fi

if [ "$CONVERT_VIDEO" -eq 1 ]; then
  src="$PROJECT_DIR/Assets/StreamingAssets/cube.mp4"
  dst="$PROJECT_DIR/Assets/StreamingAssets/cube.webm"
  if [ -f "$src" ] && [ ! -f "$dst" ]; then
    info "    Conversion cube.mp4 -> cube.webm (VP8)"
    ffmpeg -loglevel error -i "$src" -c:v libvpx -b:v 4M -an "$dst"
    warn "Dans YoloTest, mettre RunYOLO > Video Filename = cube.webm (réglage de scène, pas de code)."
  fi
fi

# ------------------------------------------------- 6. Licence + lancement
info "6/6 Licence Unity…"
has_license() {
  [ -f "$HOME/.local/share/unity3d/Unity/Unity_lic.ulf" ] && return 0
  compgen -G "$HOME/.config/unity3d/Unity/licenses/*" >/dev/null && return 0
  return 1
}
if ! has_license; then
  warn "Aucune licence Unity trouvée. Unity Hub va s'ouvrir :"
  warn "  se connecter, puis Preferences > Licenses > Add > Get a free personal license."
  warn "Relancer ensuite ./build.sh"
  nohup unityhub >/dev/null 2>&1 &
  exit 0
fi

if [ "$LAUNCH" -eq 0 ]; then
  info "Terminé. Lancer plus tard avec : \"$UNITY_BIN\" -projectPath \"$PROJECT_DIR\""
  exit 0
fi

info "Lancement de Unity (le premier import peut prendre 10 à 20 min)…"
info "Rappel : sous Linux, Vuforia ne tourne PAS dans l'éditeur (pas de bibliothèque native Linux)."
info "         Travailler dans Assets/Scenes/YoloTest.unity, ou faire un build Android (voir portage.md)."
mkdir -p "$PROJECT_DIR/Logs"
exec "$UNITY_BIN" -projectPath "$PROJECT_DIR" -logFile "$PROJECT_DIR/Logs/Editor-linux.log"
