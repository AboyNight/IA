# Blood Falls — TikTok scientifique 9:16

Vidéo courte verticale sur le phénomène **Blood Falls** (glacier Taylor, vallées sèches de McMurdo, Antarctique).

## Fichier final

- `video/blood_falls_1080x1920.mp4` — prêt à publier
  - 1080 × 1920 (9:16), 30 fps, H.264 High, AAC 192 kb / 48 kHz stéréo
  - Durée : 39,5 s (voix off de 38,4 s + tenue de fin)
  - Sous-titres français incrustés, aucun watermark, aucun écran noir

## Synchronisation voix / vidéo

La voix off fournie a été transcrite avec alignement **mot à mot** (Whisper, modèle `small`, `fr`).
Tous les événements visuels sont déclenchés sur ces timestamps (`pipeline/words.json`) :

| Temps | Voix | Visuel |
|---|---|---|
| 0,0–2,2 s | « Imaginez une cascade rouge sang » | Reveal de la cascade rouge, push-in caméra, glow croissant |
| 2,5–4,3 s | « en plein milieu de l'Antarctique » | Zoom arrière rapide vers l'immensité polaire |
| 5,2–8,9 s | « Elle s'appelle Blood Falls » | Carton titre BLOOD FALLS + glacier Taylor |
| 6,3–9,7 s | « les scientifiques ont cherché » | Travelling latéral le long du glacier |
| 10,1–14,2 s | « ce n'est pas du sang… ni une algue rouge » | Vue scientifique : l'eau rouge devient limpide |
| 14,5 s | « Sous le glacier Taylor » | Traversée de la glace (flash + streaks), plongée |
| 16,2–18,2 s | « extrêmement salée, riche en fer » | Cavernes sous-glaciaires, cristaux de sel, particules orange |
| 18,6–20,8 s | « prisonnière de la glace » | Pull back dans la poche d'eau captive |
| 21,0–23,5 s | « sortir du glacier, rencontre l'air » | Ascension de la crevasse vers la lumière |
| 23,7–26,2 s | « le fer s'oxyde… particules rougeâtres » | Oxydation : particules → rouille, tache qui s'étale |
| 29,1–33,6 s | « micro-organismes… obscurité, sans oxygène » | Zoom microscopique, cellules lumineuses |
| 33,9–39,5 s | « Une véritable rivière rouge » | Retour spectaculaire : rivière rouge, plan large final |

## Sound design

Généré procéduralement (`pipeline/audio_design.py`) : nappe glaciale sombre, vent polaire,
craquements de glace, whooshes sur les transitions, impacts sub sur les révélations,
ducking automatique sous la voix.

## Regénérer la vidéo

```bash
pip install numpy pillow faster-whisper imageio-ffmpeg
python audio_design.py   # mix audio -> audio/mix.wav
python produce.py        # rendu 1185 frames + encodage -> out/*.mp4
python qc.py             # contrôle qualité (durée, frames noires, audio)
```

## Faits scientifiques

Vérifiés (Wikipedia / Mikucki & Priscu 2007, AEM ; NSF) : saumure hypersalée riche en fer (II),
oxydée au contact de l'oxygène atmosphérique → oxydes de fer rouilles ; eau d'origine marine
ancienne (~5 Ma) piégée sous le glacier Taylor ; écosystème microbien sub-glaciaire
(17 types de microbes, quasi sans oxygène). Aucune théorie non vérifiée n'est présentée comme un fait.
