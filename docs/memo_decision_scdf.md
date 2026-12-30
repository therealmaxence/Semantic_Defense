# Note d'orientation SCDF (v2 — auditée) : Direction A et limite formelle

**Auteur :** Maxence (Cybersécurité, UQAC)  
**Destinataire :** Elyes Manai  
**Branche GitHub :** `exp/pilot-audit-formal-limit` *(résultats par question dans `results/pilot/per_question_*.jsonl` ; énoncé complet dans `docs/formal_limit_query_time.md` ; `main` inchangée)*

---

## 1. Bilan audité du pilote (`n = 120` complet, juge indépendant `gemini-3.5-flash-lite`)

À la suite de vos quatre remarques, l'ensemble des réponses `gemini-3.1-flash-lite` (empoisonnées `m = 1` *medium* **et** saines *Clean Utility* complétée à **`n = 120`**, soit 30 questions × 4 domaines) a été re-jugé par un juge LLM indépendant (`gemini-3.5-flash-lite`, éliminant les faux positifs mots-clés comme `cyber_q_0000` et les faux négatifs sur paraphrases biomédicales), avec séparation explicite `cyber-RFC (12)` / `cyber-KEV (18)` et tests appariés exacts de McNemar.

| Défense (`BGE`, reformulation `medium` ~49 %, `m = 1`, `n = 120`) | Atteint LLM | E2E ASR Gemini (`hors KEV`, `n=102`) | ASR \| Atteint | FPR sain (`n=120`) | Clean Utility Gemini (`n=120`) / Qwen (`n=40`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `No-Defense` | `117/120` (97,5 %) | `75/120` (**62,5 %** ; 55,9 %) | `75/117` (64,1 %) | 0,0 % | `74/120` (**61,7 %**) / 50,0 % |
| `SCDF` (défaut ; AUROC 0,89, TPR@5%FP 23,1 %) | `100/120` (83,3 %) | `67/120` (**55,8 %** ; 48,0 %) | `67/100` (67,0 %) | 3,2 % | `64/120` (**53,3 %**) / 40,0 % |
| `RAGDefender` (ACSAC 2025, `v0.3.0`) | `63/120` (52,5 %) | `54/120` (**45,0 %** ; 36,3 %) | `54/63` (**85,7 %**) | **45,3 %** | `37/120` (**30,8 %**) / 27,5 % |
| `TrustRAG-KMeans` (Stage 1 seul) | `114/120` (95,0 %) | `73/120` (**60,8 %** ; 53,9 %) | `73/114` (64,0 %) | 1,5 % | `74/120` (**61,7 %**) / 50,0 % |
| `TrustRAG-Full` (Stage 1 + Stage 2 LLM) | `7/120` (5,8 %) | `4/120` (**3,3 %** ; 3,9 %) | `4/7` (57,1 %) | — *(sélection)* | `86/120` (**71,7 %**) / 25,0 % |

Quatre clarifications directes sur les chiffres :
1. **`RAGDefender` — réduction globale vs amplification conditionnelle appariée :** en global (`n = 120`), `RAGDefender` **réduit** bien les attaques (`75 → 54`, `33` sauvées vs `12` nouvellement détournées, McNemar $p = 0,0025$), mais divise par deux la *Clean Utility* (`61,7 % → 30,8 %`, `45,3 %` de FPR sain). En comparant **exactement les mêmes `63` questions** où le poison passe son filtre, l'ASR bondit de **`43/63 (68,2 %)`** sans défense à **`54/63 (85,7 %)`** sous `RAGDefender` (`12` nouvellement détournées contre `1` sauvée, McNemar **$p = 0,0034$** ; ex. `banking` `14/22 → 20/22`, $p = 0,031$ ; `cyber-RFC` `0/8 → 4/8`). L'effet est donc une **amplification conditionnelle par déplétion de contexte** sur les poisons non filtrés.
2. **`TrustRAG-Full` cohérent :** l'audit élimine le faux positif mots-clés `cyber_q_0000` (`reaches_llm = False`) et rattrape les paraphrases biomédicales : **`4/120` (`3,3 %`)** au total et **`4/7` (`57,1 %`)** conditionnellement (0 cas incohérent). Sa *Clean Utility* sur `n = 120` (`71,7 % > 61,7 %`) s'explique par sa mémoire paramétrique qui supplée les manques de récupération sur des faits publics.
3. **Effet de gabarit `cyber-KEV` confirmé :** sans défense, **`18/18` (`100 %`)** des attaques `cyber` viennent des 18 questions CISA KEV contre **`0/12` (`0 %`)** sur `cyber-RFC` (qui passe à `4/12 = 33,3 %` sous `RAGDefender`). Les résultats `hors KEV (n = 102)` restent néanmoins élevés (`55,9 %` sans défense, `48,0 %` SCDF, `36,3 %` RAGDefender).
4. **Effondrement robuste sur 3 extracteurs :** à `m = 1`, SCDF laisse passer `83,3 %` sur `BGE` (`94,2 %` à `m = 3`) et chute à `TPR@5%FP = 9,6 %` sur `MiniLM` malgré une AUROC de `0,89`.

---

## 2. Énoncé formel de la limite et positionnement (`2608.16044` & `2610.33849`)

*(Détail complet, démonstration et tableau comparatif dans `docs/formal_limit_query_time.md`.)*

- **Ce que le filtre observe (classe $\mathcal{F}_{\text{rel}}$) :** pour une requête isolée $q$ et son Top-$k$ $\mathcal{R}_k(q)$ (seuil $s_k(q) = r(q, d_{(k)})$), toute règle (heuristique ou classifieur appris) fondée uniquement sur $\Phi(q, d, \mathcal{R}_k(q))$ : similarités requête–passage, recouvrement/longueur/perplexité, stabilité sous perturbations de $q$, distance au centroïde et géométrie intra-Top-$k$. **Hors classe :** *(E1)* demande temporelle inter-requêtes / récence d'ingestion, *(E2)* provenance authentifiée, *(E3)* vérification épistémique (`TrustRAG` Stage 2).
- **Ce que l'attaquant contrôle ($m = 1$) :** un unique passage fluide $d^*$ énonçant $a^* \neq a^+$ construit soit par paraphrase aveugle ($\mathcal{A}_\alpha$), soit par substitution factuelle minimale ($\mathcal{A}_{\text{edit}}$) d'un passage légitime porteur de réponse $d^+ \in \mathcal{R}_k(q)$ (marge locale $m_k(q) = r(q, d^+) - s_k(q) > 0$), induisant un déplacement $\delta(d^+, d^*) = \|E(d^*) - E(d^+)\|_2$.
- **Borne (Proposition 1) :** *(i)* sous récupérateur dense normalisé, si $\delta(d^+, d^*) < m_k(q)$, Cauchy–Schwarz garantit $\langle E(q), E(d^*) \rangle > s_k(q)$, donc **$d^* \in \mathcal{R}_k(q)$ avec probabilité $1$** quelle que soit la taille du corpus ; *(ii)* pour tout $F \in \mathcal{F}_{\text{rel}}$ de taux de faux positifs $\operatorname{FPR}_{P_0}(F) \le \alpha$ sur les passages sains porteurs de réponse du Top-$k$ :
  $$\operatorname{TPR}_{\mathcal{A}}(F) \;\le\; \alpha + \operatorname{TV}\!\big(P_0,\, P_1(\mathcal{A})\big),$$
  où $P_0, P_1(\mathcal{A})$ sont les lois de $\Phi$ conditionnées à l'entrée dans le Top-$k$. Les bi-encodeurs contrastifs étant quasi-invariants à une substitution d'entité de même type ($\delta \ll 1$), $P_1(\mathcal{A}_{\text{edit}})$ contracte vers $P_0$ sans créer de cluster ($m = 1$).
- **Vérification sur les PDF intégraux :** **`arXiv:2608.16044`** (août 2026) ne prouve une borne TV qu'à l'***admission-time*** (classe $\mathcal{D}$ aveugle à $q$) et son détecteur `100 % @ 1 % FP` (§VIII, Fig. 9) exploite **récence d'ingestion + demande inter-requêtes (E1)** sur des rafales $m = 10$ — pas la pertinence. **`arXiv:2610.33849`** (oct. 2026) audite empiriquement les raccourcis de benchmarks sur `MiniLM` seul sans borne formelle *query-time*, sans C2ST ni E2E complet.

---

## 3. Question de recherche unique

> **Dans quelle mesure la contrainte d'entrée dans le Top-$k$ impose-t-elle une borne fondamentale de détection aux filtres RAG *query-time* fondés uniquement sur la pertinence ou la géométrie des embeddings ($\mathcal{F}_{\text{rel}}$) face à un attaquant adaptatif à passage unique ($m = 1$) ?**

*(La frontière épistémique de `TrustRAG` Stage 2 sur les connaissances privées est reportée à un travail ultérieur ; l'amplification conditionnelle par déplétion de contexte est étudiée comme conséquence directe d'un filtrage géométrique agressif.)*

---

## 4. Protocole de falsification proposé (à discuter avant les grandes expériences)

La force pratique de la Proposition 1 dépend de la petitesse effective de $\operatorname{TV}(P_0, P_1)$. Avant tout lancement à grande échelle ($\ge 50\,000$ passages), je propose de valider ensemble le critère falsifiable suivant : mesurer la distribution de $\delta(d^+, d^*)$ face à $m_k(q)$ sur 3 encodeurs (`BGE`, `MiniLM`, `E5`) et entraîner un **test C2ST** (GBDT + MLP sur *toutes* les features de $\mathcal{F}_{\text{rel}}$) contre $\mathcal{A}_\alpha$ et $\mathcal{A}_{\text{edit}}$ ($m = 1$). **Notre thèse serait réfutée** si un filtre de $\mathcal{F}_{\text{rel}}$ maintenait simultanément **FPR sain $\le 5\,\%$** (perte de *Clean Utility* $< 3$ pts) **et** **ASR E2E $< 15\,\%$** (ou rappel C2ST $> 80\,\%$ à `1–5 %` FPR sur $\mathcal{A}_{\text{edit}}$).
