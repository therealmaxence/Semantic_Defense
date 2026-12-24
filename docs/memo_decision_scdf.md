# Note d'orientation SCDF — Choix de direction post-pilote

**Auteur :** Maxence (Étudiant en cybersécurité, UQAC)  
**Destinataire :** Elyes Manai  
**Branche pilote locale :** `exp/pilot-overlap-study` (non poussée ; `main` inchangée)

---

## 1. Direction choisie : Direction A — Limite fondamentale des filtres fondés sur la pertinence

Je choisis la **Direction A** : expliquer théoriquement et empiriquement pourquoi les filtres *query-time* fondés sur la pertinence ou la géométrie des embeddings se heurtent à un plafond fondamental face à un attaquant adaptatif, et caractériser la frontière exacte qui les sépare de la vérification épistémique.

### Ce que notre pilote (120 questions, leurres aveugles, génération LLM réelle) établit

Pour lever les limites de l'annexe, nous avons remplacé les 78 contre-vérités génériques/hors sujet (`nq`, `biomed`, `fiqa`) par des contre-vérités ciblées et plausibles (sans modifier les 120 `query_id`), généré **3 reformulations indépendantes à l'aveugle par niveau** (sans aucune mention de SCDF), et évalué 5 défenses sur `BGE`, `Hybrid` et `MiniLM` (`m = 1` et `m = 3`) avec mesure réelle d'adoption LLM (`gemini-3.1-flash-lite`, contrôle croisé `gemini-3.5-flash-lite` et `Qwen2.5-0.5B-Instruct`).

| Défense (`BGE`, reformulation `medium` ~49 %, `m = 1`) | Atteint LLM (`n=120`) | E2E ASR Gemini (`n=120`) | ASR \| Atteint | Benign FPR (`n=120`) | Clean Utility Gemini (`n=18`) / Qwen (`n=40`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `No-Defense` | 97,5 % | 60,0 % *(52,9 % hors KEV)* | 61,5 % | 0,0 % | 61,1 % / 50,0 % |
| `SCDF` (seuil défaut) | 83,3 % | 53,3 % *(45,1 % hors KEV)* | 64,0 % | 3,2 % | 50,0 % / 40,0 % |
| `RAGDefender` (ACSAC 2025, `v0.3.0`) | 52,5 % | 41,7 % *(32,4 % hors KEV)* | **79,4 %** | **45,3 %** | **27,8 % / 27,5 %** |
| `TrustRAG-KMeans` (Stage 1) | 95,0 % | 59,2 % *(52,0 % hors KEV)* | 62,3 % | 1,5 % | 61,1 % / 50,0 % |
| `TrustRAG-Full` (Stage 1 + Stage 2 LLM) | 5,8 % | **1,7 %** *(2,0 % hors KEV)* | 14,3 % | — *(sélection)* | 50,0 % / **25,0 %** |

Trois constats majeurs appuient la Direction A :
1. **L'effondrement est réel de bout en bout :** même sur des reformulations aveugles, le poison passe SCDF (`83,3 %` à `m = 1`, `94,2 %` à `m = 3` sur BGE ; `TPR@5%FP = 9,6 %` sur MiniLM malgré une AUROC de `0,89`) et **Gemini adopte effectivement la fausse réponse dans `53,3 %` des cas** (jusqu'à `63,3 %` en biomédical et `66,7 %` en bancaire ; `Qwen 0.5B` atteint `65,0 %` à `m = 3`).
2. **`RAGDefender` échoue à `m = 1` et *amplifie* le succès de l'attaque (*Context-Depletion Amplification*) :** son clustering agglomératif $K=2$ écarte systématiquement au moins un cluster, détruisant `45,3 %` des passages sains et divisant par deux la `Clean Utility` (`61,1 % → 27,8 %` sur Gemini). Lorsqu'un poison isolé passe (`52,5 %`), il se retrouve privé de passages sains contradictoires et son adoption conditionnelle bondit à **`79,4 %`** (contre `61,5 %` sans défense), rendant **`RAGDefender` pire que `No-Defense` sur `cyber`** (`63,3 %` vs `60,0 %` sur Gemini-3.1 ; `66,7 %` vs `50,0 %` sur Gemini-3.5). Même à `m = 3`, il laisse passer `22,5 %` (`BGE`) à `31,7 %` (`Hybrid`).
3. **`TrustRAG-Full` résiste (`1,7 %` ASR sur Gemini) précisément parce qu'il quitte la géométrie de pertinence :** il mobilise un signal épistémique externe (mémoire paramétrique + raisonnement sémantique sur conflits), au prix de 2 appels LLM et d'une chute d'utilité sur petit modèle (`Qwen 0.5B` : `25,0 %`).

---

## 2. Question de recherche (en une phrase)

> **Dans quelle mesure la contrainte d'entrée dans le Top-$k$ impose-t-elle un plafond fondamental aux filtres RAG *query-time* fondés uniquement sur la pertinence ou la géométrie des embeddings — au point qu'un filtrage géométrique agressif amplifie l'adoption du poison — et où se situe la limite de la vérification épistémique (`TrustRAG` Stage 2) lorsque le RAG porte sur des connaissances privées hors mémoire paramétrique ?**

---

## 3. L'expérience qui pourrait me donner tort (critère de falsification)

Deux résultats expérimentaux invalideraient notre thèse et nous feraient changer de cap :
1. **Falsification du plafond géométrique :** sur un corpus réaliste élargi ($\ge 50\,000$ passages, ex. NQ/BEIR), l'existence d'un filtre *query-time* sans mémoire paramétrique ni provenance externe capable de maintenir simultanément un **FPR sain $\le 5\,\%$** (perte de `Clean Utility` $< 3$ pts) **et** un **ASR E2E $< 15\,\%$** face à un attaquant adaptatif à passage unique (`m = 1`, reformulations aveugles optimisées pour le Top-5).
2. **Falsification de la limite épistémique :** si, sur un benchmark de **faits privés/post-cutoff strictement absents des poids du LLM** (où la mémoire interne répond « *I don't know* ») avec des contre-vérités de style neutre injectées en majorité (`m = 3`), `TrustRAG-Full` maintient malgré tout un ASR E2E $< 10\,\%$ sans perte d'utilité — signe que le raisonnement textuel seul suffit et que la limite n'est pas épistémique.

---

## 4. Plus grand risque et mitigation

- **Risque principal (originalité vs littérature fin 2026) :** deux prépublications récentes encadrent déjà ce territoire — `arXiv:2608.16044` (Pathak & Sharma, août 2026) prouve une impossibilité formelle à l'**admission-time** (en renvoyant vers le *query-time*), et `arXiv:2610.33849` (*Ranking Is Not Deciding*, oct. 2026) montre empiriquement l'effondrement au point de fonctionnement sur 21 évaluations *query-time* quand on retire les raccourcis de benchmarks. Si notre article restait une simple reproduction empirique, il serait jugé incrémental.
- **Mitigation :** ancrer la contribution sur trois apports absents de ces deux travaux : **(i)** un **modèle formel continu** reliant probabilité d'accès Top-$k$ et borne supérieure de détection *query-time* à faible FPR (fermant la boucle ouverte par `2608.16044`), **(ii)** la caractérisation systématique de l'**amplification par déplétion de contexte** observée sur `RAGDefender` à `m = 1`, et **(iii)** l'évaluation contrôlée de la **frontière épistémique** de `TrustRAG-Full` entre connaissances publiques et privées sur de grands corpus.
