# Mnemiopsis leidyi — TikTok scientifique 9:16 (60 fps)

Vidéo courte verticale sur **la cténaire dont le pore anal n'apparaît que pendant l'expulsion des déchets, puis disparaît**.

## Fichier final

- `video/mnemiopsis_1080x1920.mp4` — prêt à publier
  - 1080 × 1920 (9:16), **60 fps**, H.264 High, AAC 192 kb / 48 kHz stéréo
  - Durée : 46,0 s (voix off réelle : 44,4 s + tenue finale)
  - Sous-titres français incrustés mot à mot (mots-clés en jaune), overlays de plan, horloge animée, aucun watermark, aucun écran noir

## Synchronisation voix / vidéo

Transcription Whisper alignée **mot à mot** (`pipeline/words.json`), 44 mots de 0 à 44,4 s.
8 plans, coupes déclenchées sur les timestamps réels de la narration :

| Temps | Voix | Visuel |
|---|---|---|
| 0–5,1 s | « Cet animal marin possède un anus qui apparaît puis disparaît » | Push-in cinématique vers le pôle arrière du corps transparent |
| 5,1–6,9 s | « Et non, ce n'est pas une blague » | Plan large, nage lente, rangées de cils irisées |
| 6,9–11,9 s | « Il s'appelle Mnemiopsis leidyi… c'est une cténaire » | Révélation du nom + comparaison méduse / cténaire |
| 11,9–19,9 s | « Pendant longtemps… observé au microscope » | Vue microscope : champ circulaire, réticule, barre d'échelle |
| 19,9–24,5 s | « un minuscule pore s'ouvre » | Riser sonore, macro du pôle arrière, le pore s'ouvre à 23,2 s pile sur « s'ouvre » |
| 24,5–28,8 s | « ce pore se referme… devient invisible » | Fermeture synchro sur « se referme » (26,4 s), zoom arrière |
| 28,8–36,0 s | « toutes les 10 minutes… près d'une heure » | Juvénile puis adulte, horloges animées 10 MIN / 1 H |
| 36,0–46,0 s | « Imagine avoir un organe qui n'existe que lorsque tu en as besoin » | Macro finale, recul lent, tenue sur l'animal |

## Visualisations scientifiques

- Rangées de cils (plaques combs) : dégradé spectral glissant le long des méridiens — iridescence stylisée, pas une mesure physique.
- Pore : représentation non graphique (ouverture sombre douce + ondes de surface).
- Horloges : intervalles observés (≈ 10 min chez les juvéniles, jusqu'à ≈ 1 h chez les adultes).

## Sound design

Pad grave (ré mineur) documentaire, rumeur sous-marine, bulles, whoosh sur chaque coupe,
impacts sur les révélations, riser avant l'ouverture du pore, sons d'ouverture/fermeture,
tics d'horloge (plan 7), voix duckée au-dessus de la musique.

## Rendu

```bash
cd mnemiopsis/pipeline
python3 cteno_audio.py      # mix voix + musique + effets -> audio/mix.wav
python3 cteno_produce.py    # 2760 frames 1080x1920 @ 60 fps -> out/mnemiopsis_1080x1920.mp4
```

Prérequis : Python 3, numpy, Pillow, ffmpeg (police Montserrat dans `assets/fonts/`).
Rendu déterministe (timeline fixe, aucune capture d'écran, aucune interface à l'écran).
