# Relecture PR #7 « Add verified code 50M results (A, B, C, E) » (djam/code50-results → main)

Relue le 13 nov. 2026 sur le commit 8b8709f. Rien n'a été commenté, approuvé ni fusionné sur GitHub.

## Verdict

**Fusionnable telle quelle.** Aucun problème bloquant. Les chiffres, les logs et les configs sont cohérents et reproduits par
vérification indépendante. Il y a 4 petites remarques de documentation, facultatives, et 2 observations utiles pour la présentation.

## Vérifications

**a. Code.** Les 23 fichiers sont tous sous `results/code50_djam_corrected_dropout01/`. Aucun changement à scripts/, src/,
configs/ ou cluster/. Aucun risque pour les autres runs. Les runs ont tourné sur 6b9db6d (fusion de la PR #4, ancêtre de main) ;
`scripts/train.py`, `src/` et `configs/` y sont identiques à main (`git diff 6b9db6d main` vide). Le correctif du mode
entraînement/dropout et le `del logits` sont présents.

**b. Configs.**
- Les 4 configs sont identiques, à part condition, init, rho et run_name : token_budget 50 000 000, block 1024, micro 1 × accum 64,
  lr 3e-4, seed 0, data_seed 1234, expected_dropout 0.1, eval_split validation, eval_docs 200.
- B : init fvt. C : init random. E : init fvt, rho 0,5.
- Pas de `mask_foreign_logits` : la clé n'existe pas à ce commit, ce qui équivaut au défaut (false).
- base_model : snapshot GPT-2 @607a30d7 (chemin anonymisé en `~`).
- Les 4 runs font 762 pas et 762 vérifications de mode.

**c. Logs.**
- 77 événements d'entraînement par run, tous avec `model_training=true` ; `model_training_after_eval=true` partout.
- Pertes, bpb et normes de gradient finies, aucun NaN.
- Rampe p_new de E correcte : pas 100 → 0,262 (frac 0,234), 190 → 0,499 (0,500), 300 → 0,787 (0,75), 380 → 0,997, puis 1,0 à partir de 390.
- E final : old 0,87731, new 0,71664, élagué 0,71643, donc élagué ≤ non élagué.

**d. Cohérence des résultats.**
- Pour chaque condition, la bpb de `*_bpb.json` est égale à la dernière éval du log (élaguée pour E) et à `comparison.csv`, à l'égalité exacte des flottants.
- Même jeu de test pour toutes les conditions : sha a69277a3… (identique au split de Chloé), 10 891 645 octets, 1 000 docs.
- A 0,72643 ; B 0,69981 ; C 0,78479 ; E 0,71643.
- `code_and_chinese_50M.csv` : les lignes chinoises sont identiques à `results/chinese766353_corrected_dropout01/comparison.csv`.
- Les ratios d'octets lus (1,78 et 1,58) sont exacts.
- `manifest.json` : 22 fichiers, sha256 tous conformes.

**e. Vitesse.** Même protocole que Chloé (20 préfixes de 200 caractères, 128 nouveaux tokens). Le GPU diffère : RTX 5050 ici,
GTX 1060 pour le chinois. Le README et le CSV le signalent.

**f. Figures.** `comparison.png` et `training.png` existent, avec le titre « Corrected code 50M; dropout 0.1; 20 MB tokenizer pilot; one seed ».
L'axe bpb commence à 0,6 et c'est indiqué sur l'axe.

**g. Tests.** Branche extraite dans un worktree temporaire (supprimé ensuite) : **85 passed**.

**h. Conflits avec claude/project-thread-a4hxra.** Aucun : `git merge-tree` passe sans conflit, les fichiers touchés sont disjoints.

## Remarques (facultatives, non bloquantes)

1. `runs.csv`, colonne `tokens` = 49 872 896. C'est le compteur du dernier pas journalisé (761 × 65 536), pas le total réel
   49 938 432 (762 × 65 536) donné dans le README. Le collecteur `scripts/collect_results.py` prend la dernière ligne du log.
   Une note dans le README, ou un correctif du collecteur dans une autre PR, suffirait.
2. `A_bpb.json` : `tokenizer_sha256` = 1fe93b61…, différent du 8414cab9… de Chloé. Ce n'est pas un problème : `train.py` réécrit
   le tokenizer GPT-2 avec `old_tok.save()`, et j'obtiens exactement 1fe93b61… en réenregistrant 8414cab9… en local. Une phrase dans
   le README éviterait la question.
3. README, ligne 63 : `comparison.{csv,png,pdf}` est attribué à `scripts/plot_results.py --logs`, alors que la description de la PR
   dit que `comparison.png` vient d'un script ad hoc non commité. Corriger la ligne, ou ajouter le script pour la reproductibilité.
4. Les sha256 des fichiers `.bin`/`.idx` utilisés ne sont pas enregistrés (le dossier chinois a un `verification.json`). Ajouter la
   sortie de `verify_assets.py` sur le cluster prouverait que les encodages sont ceux du paquet de Chloé.

## Observations pour la présentation (pas des défauts de la PR)

- E au pas 0 : old 2,567 contre A 1,233 (200 docs de validation), et normes de gradient 46 (pas 0) et 103 (pas 10) contre ≤ 19
  pour A, B et C (clip à 1,0). Ça confirme le diagnostic des logits étrangers (`results/transfer-check-code.md`).
- La courbe E/old remonte de 0,82 à 0,90 après la bascule complète (p_new = 1 au pas 381). C'est attendu, puisque E ne voit plus
  de séquences GPT-2, et sans effet sur le score élagué.

## Commentaire proposé (à poster si tu le souhaites)

> Relu : chiffres, logs, configs et manifest vérifiés indépendamment (bpb des JSON = logs = CSV, même jeu de test a69277a3 pour les 4 conditions, rampe p_new de E correcte, élagué ≤ non élagué, 85 tests OK sur la branche). OK pour fusionner. Petites remarques facultatives : (1) `runs.csv` `tokens` = 49 872 896 (dernier pas journalisé) au lieu de 49 938 432 réels ; (2) le sha du tokenizer de A (1fe93b61) vient de la réécriture par `old_tok.save()`, une phrase dans le README aiderait ; (3) README ligne 63 vs description de la PR sur l'origine de `comparison.png` ; (4) si possible, ajouter les sha256 des `.bin` utilisés (sortie de `verify_assets.py`). Merci !
