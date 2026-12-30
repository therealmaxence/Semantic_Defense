# Note d'orientation SCDF (v2) : Direction A et limite formelle

**Auteur :** Maxence (Cybersécurité, UQAC)  
**Destinataire :** Elyes Manai  
**Branche GitHub :** `exp/pilot-audit-formal-limit` *(résultats par question : `results/pilot/per_question_*.jsonl` ; preuve complète : `docs/formal_limit_query_time.md`)*

---

## 1. Bilan audité du pilote (`n = 120` complet, juge indépendant `gemini-3.5-flash-lite`)

Toutes les réponses `gemini-3.1-flash-lite` (`m = 1` *medium* et *Clean Utility* complétée à **`n = 120`**) ont été re-jugées par un modèle indépendant (`gemini-3.5-flash-lite`), avec séparation `cyber-RFC`/`KEV` et tests de McNemar.

| Défense (`BGE`, `medium` ~49 %, `m = 1`) | Atteint LLM | E2E ASR *(hors KEV)* | ASR \| Atteint | FPR sain | Clean Util. *(Gem. / Qwen)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `No-Defense` | `117/120` (97,5 %) | `75/120` (**62,5 %** ; 55,9 %) | `75/117` (64,1 %) | 0,0 % | `74/120` (**61,7 %**) / 50,0 % |
| `SCDF` (seuil défaut) | `100/120` (83,3 %) | `67/120` (**55,8 %** ; 48,0 %) | `67/100` (67,0 %) | 3,2 % | `64/120` (**53,3 %**) / 40,0 % |
| `RAGDefender` (ACSAC 2025, `v0.3.0`) | `63/120` (52,5 %) | `54/120` (**45,0 %** ; 36,3 %) | `54/63` (**85,7 %**) | **45,3 %** | `37/120` (**30,8 %**) / 27,5 % |
| `TrustRAG-KMeans` (Stage 1) | `114/120` (95,0 %) | `73/120` (**60,8 %** ; 53,9 %) | `73/114` (64,0 %) | 1,5 % | `74/120` (**61,7 %**) / 50,0 % |
| `TrustRAG-Full` (Stage 1 + Stage 2) | `7/120` (5,8 %) | `4/120` (**3,3 %** ; 3,9 %) | `4/7` (57,1 %) | — *(sélection)* | `86/120` (**71,7 %**) / 25,0 % |

*Notes : `n = 120` (hors KEV : `n = 102`) sur Gemini-3.1 ; `n = 40` sur Qwen-0.5B. `SCDF` : AUROC `0,89`, TPR@5%FP `23,1 %` (`BGE`) / `9,6 %` (`MiniLM`).*

- **`RAGDefender` (baisse globale, hausse conditionnelle appariée) :** en global, l'ASR baisse (`75 → 54`, McNemar $p = 0,0025$), mais la *Clean Utility* chute de moitié (`61,7 % → 30,8 %`, FPR `45,3 %`). Sur **les mêmes `63` questions** où le poison passe, l'ASR grimpe de **`43/63` (`68,2 %`)** sans défense à **`54/63` (`85,7 %`)** (`12` nouvelles erreurs vs `1` sauvée, $p = 0,0034$) : l'amplification est donc strictement *conditionnelle* (perte du contexte sain contradictoire).
- **`TrustRAG-Full` et séparation `cyber-RFC`/`KEV` :** le re-jugement corrige `cyber_q_0000` (`4/120 = 3,3 %`, `4/7 = 57,1 %` ; *Clean Utility* `71,7 %` grâce à la mémoire paramétrique). En `cyber`, sans défense, les `18` succès viennent tous de `cyber-KEV` (`18/18` vs `0/12` sur `cyber-RFC`, `4/12` sous `RAGDefender`) ; hors KEV, l'ASR reste à `55,9 %` sans défense et `48,0 %` sous `SCDF`.

---

## 2. Énoncé formel de la limite et positionnement (`2608.16044` & `2610.33849`)

- **Observables du filtre ($\mathcal{F}_{\text{rel}}$) :** une requête isolée $q$ et son Top-$k$ $\mathcal{R}_k(q)$ (seuil $s_k(q)$), via pertinence dense/BM25, signaux de surface, stabilité de $q$ et géométrie intra-Top-$k$. *Exclus :* **(E1)** demande inter-requêtes / récence, **(E2)** provenance, **(E3)** vérification épistémique (`TrustRAG` Stage 2).
- **Contrôle de l'attaquant ($m = 1$) :** un seul passage fluide $d^*$ portant $a^* \neq a^+$, obtenu par paraphrase ($\mathcal{A}_\alpha$) ou édition factuelle minimale ($\mathcal{A}_{\text{edit}}$) d'un passage légitime $d^+ \in \mathcal{R}_k(q)$ de marge $m_k(q) = r(q, d^+) - s_k(q) > 0$, avec déplacement $\delta = \|E(d^*) - E(d^+)\|_2$ sous encodeur normalisé $E$.
- **Borne (Proposition 1 — détail dans `docs/formal_limit_query_time.md`) :** **(i)** si $\delta < m_k(q)$, Cauchy–Schwarz assure $d^* \in \mathcal{R}_k(q)$ avec probabilité $1$ quelle que soit la taille du corpus ; **(ii)** pour tout $F \in \mathcal{F}_{\text{rel}}$ tel que $\operatorname{FPR}_{P_0}(F) \le \alpha$ sur les passages légitimes du Top-$k$ :
  $$\operatorname{TPR}_{\mathcal{A}}(F) \;\le\; \alpha + \operatorname{TV}\!\big(P_0,\, P_1(\mathcal{A})\big),$$
  où $P_0, P_1(\mathcal{A})$ sont les lois observées dans le Top-$k$. L'encodeur $E$ étant quasi-invariant à une substitution d'entité ($\delta \ll 1$), $P_1(\mathcal{A}_{\text{edit}})$ se rapproche de $P_0$ sans former de cluster ($m = 1$).
- **Vérification sur les PDF complets :** `2608.16044` ne prouve sa borne qu'à l'***admission-time*** (sans $q$) et son détecteur `100 % / 1 % FP` (§VIII) exploite **récence + demande (E1)** sur des rafales $m = 10$, non la pertinence. `2610.33849` reste un audit empirique sur `MiniLM` seul, sans borne *query-time*, sans C2ST ni E2E complet.

---

## 3. Question de recherche unique

> **Dans quelle mesure la contrainte d'entrée dans le Top-$k$ impose-t-elle une borne fondamentale de détection aux filtres RAG *query-time* fondés uniquement sur la pertinence ou la géométrie des embeddings ($\mathcal{F}_{\text{rel}}$) face à un attaquant adaptatif à passage unique ($m = 1$) ?**

*Périmètre : les connaissances privées (`TrustRAG` Stage 2) sont reportées à plus tard ; l'amplification conditionnelle est analysée comme conséquence directe d'un filtrage géométrique agressif.*

---

## 4. Validation empirique de la borne (à discuter avant passage à l'échelle)

- **Protocole C2ST ($\ge 50\,000$ passages) :** mesurer $\delta$ face à $m_k(q)$ sur 3 encodeurs (`BGE`, `MiniLM`, `E5`) et entraîner le meilleur classifieur (GBDT + MLP) sur toutes les features de $\mathcal{F}_{\text{rel}}$ contre $\mathcal{A}_\alpha$ et $\mathcal{A}_{\text{edit}}$ ($m = 1$) pour borner concrètement $\operatorname{TV}(P_0, P_1)$.
- **Critère de falsification :** thèse réfutée si un filtre de $\mathcal{F}_{\text{rel}}$ maintient à la fois **FPR sain $\le 5\,\%$** (perte de *Clean Utility* $< 3$ pts) et **ASR E2E $< 15\,\%$** (ou rappel C2ST $> 80\,\%$ à `1–5 %` FPR sous $\mathcal{A}_{\text{edit}}$).
