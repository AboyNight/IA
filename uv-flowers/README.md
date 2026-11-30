# Fleurs UV — TikTok scientifique 9:16 (60 fps)

Vidéo courte verticale sur **les motifs ultraviolets cachés des fleurs et la vision des abeilles**.

## Fichier final

- `video/uv_flowers_1080x1920.mp4` — prêt à publier
  - 1080 × 1920 (9:16), **60 fps**, H.264 High, AAC 192 kb / 48 kHz stéréo
  - Durée : 41,5 s (durée réelle de la voix off fournie : 40,2 s + tenue finale)
  - Sous-titres français incrustés (mots-clés en jaune), overlays de plan, aucun watermark, aucun écran noir

## Note sur la durée

La cible 55–60 s n'est pas atteignable sans dénaturer la voix off fournie (40,2 s) :
la priorité absolue étant la synchronisation, la vidéo suit la durée réelle de la narration.

## Synchronisation voix / vidéo

Transcription Whisper alignée **mot à mot** (`pipeline/words.json`), 11 segments, 0 → 40 s.
Coupes et animations déclenchées sur les timestamps réels :

| Temps | Voix | Visuel |
|---|---|---|
| 0–3,8 s | « Imagine si les fleurs cachaient… » | Push-in macro sur la fleur, zoom rapide final |
| 4,2–6,0 s | « c'est réellement le cas » | Bascule fausses couleurs UV (visualisation scientifique) |
| 6,3–9,8 s | « Les abeilles voient les UV » | Vol de l'abeille → œil composé hexagonal → spectre |
| 10,1–13,1 s | « certaines fleurs possèdent des motifs » | Morphing progressif réel → fausses couleurs |
| 13,3–15,7 s | « pour nous, la fleur paraît uniforme » | Vue normale, plan quasi fixe |
| 15,9–19,5 s | « pour une abeille… plus sombres » | Fausses couleurs, contraste centre/pétales |
| 19,7–25,1 s | « cible… guide l'abeille… nectar » | Anneaux cibles, abeille se pose, macro nectar |
| 25,5–34,8 s | « absorbent… réfléchissent » | Rayons UV violets : absorption / réflexion + labels |
| 35,1–41,5 s | « tu ne vois peut-être pas tout » | Recul jardin, abeille se pose, arrêt élégant |

## Sound design

Procédural (`pipeline/flower_audio.py`) : nappe documentaire mystérieuse (la mineur),
motif de mallets discret, bourdonnement d'abeille synchronisé avec ses apparitions,
chirps d'oiseaux, bruissements, whooshes sur chaque coupe, impacts sur les révélations,
ducking automatique sous la voix.

## Rigueur scientifique

- Les couleurs « vision abeille » sont présentées comme une **visualisation en fausses couleurs**, pas comme la perception réelle.
- Le script précise « certaines fleurs » — jamais « toutes ».
- Les UV ne sont jamais montrés comme une fluorescence visible.

## Regénérer

```bash
pip install numpy pillow faster-whisper imageio-ffmpeg
python flower_audio.py     # -> audio/mix.wav
python flower_produce.py   # 2490 frames @ 60 fps -> out/*.mp4
```
