# Mnemiopsis leidyi — TikTok scientifique 9:16 (60 fps)

Vidéo courte verticale sur **la cténaire dont le pore anal n'apparaît que pendant l'expulsion des déchets, puis disparaît**.

## Fichier final

- `video/mnemiopsis_1080x1920.mp4` — prêt à publier
  - 1080 × 1920 (9:16), **60 fps**, H.264 High, AAC 192 kb / 48 kHz stéréo
  - Durée : 46,0 s (voix off réelle : 44,4 s + tenue finale)
  - Sous-titres français incrustés mot à mot (mots-clés en jaune), overlays de plan, horloge animée, aucun watermark, aucun écran noir

## Images réelles (v2)

Le montage utilise de **vraies photographies** de *Mnemiopsis leidyi* (Wikimedia Commons) avec
mouvements de caméra Ken Burns, transitions zoom-burst, neige marine en parallaxe, rayons
volumétriques et étalonnage cinéma. L'animation procédurale n'est utilisée que pour le pore
(aucune photo n'existe de ce moment) et les schémas scientifiques.

Crédits requis par les licences CC (à recopier en description TikTok) :

| Photo | Auteur | Licence |
|---|---|---|
| Ctenophora Mnemiopsis leidyi 2 | Yuliia Baiandina | CC BY 4.0 |
| Mnemiopsis leidyi | Sepulturka | CC BY 4.0 |
| Mnemiopsis leidyi (I0853) | Smithsonian Environmental Research Center | CC BY 2.0 |
| Mnemiopsis leidyi - Oslofjord, Norway | Vidar A | CC BY 2.0 |
| Mnemiopsis leidyi 001 / 004 / 007 | The jt | CC BY-SA 4.0 |
| Mnemiopsis leidyi 247259012 | shahar chaikin | CC BY 4.0 |
| Sea walnut, Boston Aquarium | Steven G. Johnson | CC BY-SA 3.0 |

Détails complets : `pipeline/photo_credits.json`. Téléchargement reproductible : `python3 cteno_fetch_photos.py`.

## Synchronisation voix / vidéo

Transcription Whisper alignée **mot à mot** (`pipeline/words.json`), 0 → 44,4 s.
8 plans / 12 sous-plans, coupes déclenchées sur les timestamps réels de la narration :

| Temps | Voix | Visuel |
|---|---|---|
| 0–2,0 s | « Cet animal marin… » | Photo réelle, push-in lent |
| 2,0–5,1 s | « …un anus qui apparaît puis disparaît » | Macro verticale réelle, push vers le pôle arrière |
| 5,1–6,9 s | « Et non, ce n'est pas une blague » | Photo réelle, travelling latéral |
| 6,9–9,6 s | « Il s'appelle Mnemiopsis leidyi » | Photo eau bleue + révélation du nom |
| 9,6–11,9 s | « …c'est une cténaire » | Photo aquarium + comparaison méduse / cténaire |
| 11,9–19,9 s | « Pendant longtemps… au microscope » | Vue microscope : champ circulaire, réticule, barre d'échelle |
| 19,9–24,5 s | « un minuscule pore s'ouvre » | Riser, macro réelle du pôle, pore animé ouvert à 23,2 s pile sur « s'ouvre » |
| 24,5–28,8 s | « ce pore se referme… invisible » | Fermeture synchro sur « se referme » (26,4 s), zoom arrière |
| 28,8–32,45 s | « toutes les 10 minutes » | Macro juvénile + horloge 10 MIN |
| 32,45–36,0 s | « chez les adultes… une heure » | Animal entier + horloge 1 H |
| 36,0–40,4 s | « structure corporelle temporaire » | Photo plein cadre, push-in |
| 40,4–46,0 s | « Imagine avoir un organe… » | Eau bleue, recul lent, tenue finale |

## Visualisations scientifiques

- Pore : représentation non graphique (ouverture sombre douce + ondes de surface) sur photo macro réelle.
- Horloges : intervalles observés (≈ 10 min chez les juvéniles, jusqu'à ≈ 1 h chez les adultes).
- Comparaison méduse / cténaire : schéma stylisé, pas une mesure physique.

## Sound design

Pad grave (ré mineur) documentaire, rumeur sous-marine, bulles, whoosh sur chaque coupe
(11 coupes), impacts sur les révélations, riser avant l'ouverture du pore, sons
d'ouverture/fermeture, tics d'horloge (plan 7), voix duckée au-dessus de la musique.

## Rendu

```bash
cd mnemiopsis/pipeline
python3 cteno_fetch_photos.py   # télécharge les photos CC (une fois)
python3 cteno_audio.py          # mix voix + musique + effets -> audio/mix.wav
python3 cteno_produce.py        # 2760 frames 1080x1920 @ 60 fps -> out/mnemiopsis_1080x1920.mp4
```

Prérequis : Python 3, numpy, Pillow, ffmpeg (police Montserrat dans `assets/fonts/`).
Rendu déterministe (timeline fixe, aucune capture d'écran, aucune interface à l'écran).
