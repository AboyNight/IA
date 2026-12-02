# Comment fonctionne une IA — TikTok scientifique 9:16 (60 fps, sans voix off)

Vidéo courte verticale qui explique **tout le fonctionnement d'une IA** : tokens, vecteurs,
réseau de neurones, calculs (poids, somme, activation), prédiction du mot suivant, boucle
d'auto-régression, entraînement et descente de gradient — avec la punchline
« 100 milliards de multiplications par seconde ».

## Fichier final

- `video/ai_explained_1080x1920.mp4` — prêt à publier
  - 1080 × 1920 (9:16), **60 fps**, H.264 High, AAC 192 kb / 48 kHz stéréo
  - Durée : 60,0 s • **sans voix off** : narration 100 % textuelle (kinetic typography)
  - Aucun watermark, aucun écran noir, rendu 100 % procédural (aucune image externe)

## Timeline (8 sections, 60 s)

| Temps | Texte à l'écran | Visuel |
|---|---|---|
| 0–4,5 s | « Une IA ne comprend rien » / « elle ne fait que des calculs » | Bulle de chat, dots de saisie, slam text |
| 4,5–10,5 s | Étape 1 · Les tokens | « JE PENSE DONC JE SUIS » en chips → grilles de nombres |
| 10,5–17,5 s | Étape 2 · Le réseau de neurones | Nœuds + connexions, impulsions lumineuses |
| 17,5–25,5 s | Le calcul, concrètement | × poids animés, somme, courbe sigmoïde avec point mobile |
| 25,5–31,5 s | Couche après couche | 12 couches, paquet de données qui descend |
| 31,5–39,5 s | Étape 3 · Le mot suivant | Barres de candidats (je 38 %, le 24 %…), gagnant, boucle |
| 39,5–46,5 s | Une super-autocomplétion ? | Clavier vs IA qui écrit la phrase en entier |
| 46,5–53,5 s | D'où viennent les poids ? | Erreur 12,4 % → 3,1 %, heatmap des poids, ∇ descente de gradient |
| 53,5–60 s | 100 milliards / seconde | Compteur géant, « PAS DE MAGIE. JUSTE DES MATHS. » |

## Sound design (100 % synthétique)

Basse pompadour à 100 BPM (ré mineur), nappe, arpèges (entrée à 10,5 s), whoosh sur les
18 coupes, impacts sur chaque section, blips sur les tokens/nœuds/barres, risers avant les
révélations, tics sur le compteur final, fade-out propre.

## Rendu

```bash
cd ai-explained/pipeline
python3 ai_audio.py      # bande-son -> audio/mix.wav
python3 ai_produce.py    # 3600 frames 1080x1920 @ 60 fps -> out/ai_explained_1080x1920.mp4
```

Prérequis : Python 3, numpy, Pillow, ffmpeg (police Montserrat dans `assets/fonts/`).
Rendu déterministe, timeline fixe, aucune interface à l'écran.
