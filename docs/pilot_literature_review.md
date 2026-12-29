# Revue de Littérature Ciblée — Pilote SCDF (Vérifiée sur PDF Intégraux)

Ce document synthétise les travaux clés analysés avant de figer la contribution formelle de la **Direction A**. Les analyses d'`arXiv:2608.16044` (10 pages) et d'`arXiv:2610.33849` (26 pages) ont été vérifiées directement sur leurs **PDF complets**, et `RAGDefender` directement sur le code source du package PyPI officiel (`v0.3.0`).

---

## 1. *Ranking Is Not Deciding* (`arXiv:2610.33849`, 24 oct. 2026)

- **Référence :** Pushkal Kumar & Arvin Sahaym, *"Ranking Is Not Deciding: Benchmark Shortcuts and Operating-Point Collapse in Query-Time RAG Poisoning Defenses"*, arXiv:2610.33849v1 (26 pages).
- **Méthode et résultats exacts (vérifiés sur le PDF) :**
  - **Audit de 21 évaluations publiées (Table II, p. 4) :** 8 exécutent le code de *PoisonedRAG* en préfixant la question cible mot pour mot (*containment = 1,00*), 5 remplacent cet artefact par un biais de longueur ou de répétition (ex. *D-SCAN* où la longueur seule atteint AUROC `0,999`), et **12 ne rapportent aucun taux de faux positifs (FPR)** à leur point de fonctionnement déployé.
  - **Profil de construction à deux scalaires (§V-A, Tables III–IV) :** *verbatim containment* et *length overlap* (part des poisons dans l'intervalle $[p_5, p_{95}]$ du corpus sain), calculables sans défense ni étiquette.
  - **Échelle de 5 contrôles (§V-B, Fig. 3, Tables V–VIII) :** `template`, `-prefix`, `-len` (avec placebos *word-shuffled* et *pseudo-words* pour séparer longueur et dilution de contenu), `-both`, et `mimicry` (édition d'un passage réel du domaine ne modifiant que le fait cible).
  - **Deux modes d'effondrement (§VI-C, Fig. 4) :** *calibration collapse* (l'AUROC survit, ex. `0,953`, mais le seuil déployé s'effondre à `98,6 %` de FNR) vs *signal collapse* (l'AUROC tombe au hasard `~0,50` quand les deux indices sont retirés).
  - **Vérification sur code officiel (`Table VI`, p. 8) :** confirme que `TrustRAG` Stage 1 et `RAGDefender` reposent sur un second biais de construction — la **redondance multi-passages (`N = 5`)** — et que sur le `top-5` de Contriever sans préfixe, `RAGDefender` ne retire que `59,6 %` du poison tout en supprimant `24,6 %` des passages sains.
- **Ce que l'article NE fait PAS (vérifié sur le PDF, §IV-C & §VIII) :**
  1. **Aucune borne formelle d'impossibilité *query-time* :** sa seule `Proposition 1` (p. 6) rappelle le seuil bayésien sensible au coût d'Elkan (2001) $\tau_d = 1/(1 + \rho_d)$ (et l'Annexe A analyse uniquement la dynamique simulée d'un registre Beta de réputation). Il note en une phrase (p. 22, R2.10) que les signaux de contenu seuls ne séparent pas des textes identiques, sans formaliser de classe de filtres $\mathcal{F}_{\text{rel}}$ ni de borne théorique couplée au Top-$k$.
  2. **Un seul extracteur (`all-MiniLM-L6-v2`)**, aucun test sur `BGE` ni sur récupération hybride BM25+dense.
  3. **Évaluation générateur E2E quasi absente (§VIII, p. 12) :** uniquement `Qwen2.5-0.5B` par correspondance de sous-chaîne sur le *template* seul (`0,150`).

---

## 2. *Coverage Is Not Containment* (`arXiv:2608.16044`, 17 août 2026)

- **Référence :** Prashant Kumar Pathak & Tarun Kumar Sharma, *"Coverage Is Not Containment: A Fundamental Limit of Admission-Time Defenses Against Coordinated Poisoning of Vector Retrieval"*, arXiv:2608.16044v1 (10 pages, IEEE TIFS format).
- **Méthode et résultats exacts (vérifiés sur le PDF) :**
  - **Menace (§III–IV) :** attaque coordonnée en cône de $m = 10$ documents individuellement discrets (taux de *hub* $h(d) < \theta$ sous une porte d'admission à $1\,\%$ FPR sur $n = 5\,570$ requêtes sentinelles) qui capturent `10/10` slots Top-$k$ (`9,9/10` sur index HNSW 100k, `88 %` d'answer-flip sur `Qwen2.5-7B`).
  - **Limite formelle (`Definition 2` + `Proposition 1`, pp. 5–6) :** borne strictement scopée à la **classe $\mathcal{D}$ des défenses d'admission (*ingestion-time*)** ne voyant que les embeddings du lot co-admis $W$ et les sentinelles $S$ (jamais la requête cible $q$ ni la demande) :
    $$\operatorname{recall}_{\mathcal{A}_\delta}(D) - \operatorname{FPR}_{\mathcal{B}}(D) \le \operatorname{TV}(\mathcal{A}_\delta, \mathcal{B}).$$
  - **Mesure empirique de $\operatorname{TV} \approx 0$ par C2ST (§VI-D, Fig. 5, p. 6–7) :** le meilleur classifieur supervisé (GBDT) entraîné sur *toutes* les features de $\mathcal{D}$ obtient **AUC `0,46`** (hasard) et **`4,2 %` de rappel à `1 %` FPR** face à un téléversement thématique légitime apparié en position.
  - **L'échappatoire à `100 %` de rappel / `1 %` FPR (§VIII, Fig. 9, p. 8) :** le détecteur *retrieval-time* combine **récence d'ingestion** (*fraction du top-$k$ ingérée dans une fenêtre récente*) et **concentration de demande inter-requêtes** (*nombre de requêtes organiques distinctes récupérant le même cluster frais*). Il détecte `100 %` des cônes frais ($m = 10$) sans demande organique à `1 %` FPR.
  - **Limites explicites de cet échappatoire (notées par les auteurs eux-mêmes, §VIII, p. 8) :** n'utilise **pas** la pertinence requête-passage ; son signal s'affaiblit dès que la requête cible possède une demande organique réelle, si l'attaquant injecte lentement (hors fenêtre de récence), répartit la charge, ou génère des requêtes synthétiques — et il suppose un cluster récent multi-documents plutôt qu'un passage isolé (`m = 1`).

---

## 3. `RAGDefender` (`arXiv:2511.01268`, ACSAC 2025) & `TrustRAG` (`arXiv:2501.00879`)

- **`RAGDefender` (Kim, Lee & Koo, ACSAC 2025, PyPI `ragdefender v0.3.0`) :**
  - N'utilise **pas** la requête `query` (`defender.py:117`). En mode `single_hop`, applique `AgglomerativeClustering(n_clusters=2)` + vote TF-IDF top-$5$ (`grouping/clustering.py`) pour estimer $N_{\text{adv}}$, puis élimine les $N_{\text{adv}}$ passages de plus forte fréquence pondérée dans les paires les plus similaires (`identification/topk.py`).
  - **Conséquence structurelle confirmée par notre pilote :** sur $|\mathcal{R}| = 5$, $K = 2$ force $N_{\text{adv}} \ge 1$ même sans attaque (`45,3 %` de FPR sain !), et à $m = 1$ le poison isolé ne forme pas de paire dense, laissant `52,5 %` des poisons passer tout en privant le LLM de passages sains contradictoires.
- **`TrustRAG` (`arXiv:2501.00879`, Zhou et al.) :**
  - Stage 1 (K-means $K=2$) appartient à $\mathcal{F}_{\text{rel}}$ et échoue à $m = 1$ (`95,0 %` atteignent le LLM).
  - Stage 2 (élicitation de connaissance interne + suppression de conflits par LLM) **sort de $\mathcal{F}_{\text{rel}}$** en introduisant un signal épistémique (mémoire paramétrique + cohérence factuelle), ce qui explique son saut de performance sur Gemini — au coût de 2 appels LLM et d'une forte sensibilité à la taille du modèle (`Qwen 0.5B`).

---

## 4. Autres Travaux Connexes à Citer

- **`CorruptRAG` (`arXiv:2504.03957`, ACM SACMAT 2026) :** empoisonnement pratique par **un seul passage (`m = 1`)**.
- **`AuthChain` (EMNLP 2025) & `PURPOSE` (`arXiv:2608.04756`, 2026) :** formulation du poison comme mise à jour légitime ou non-contradictoire.
- **`Utility Under Attack` (`arXiv:2608.21230`, août 2026, Karunanidhi) :** limites du filtrage de contenu et de la pondération additive de provenance en mémoire persistante d'agent.
- **`RobustRAG` (SaTML 2026 / `arXiv:2405.15556`) :** agrégation isolée certifiée (exige une majorité de passages sains).
- **`RevPRAG` (EMNLP 2025), `D-SCAN` (SIGIR 2026), `AV-Filter` (ICML 2026) :** signaux internes du générateur (activations / attention), hors $\mathcal{F}_{\text{rel}}$.
- **`RAGForensics` (WWW 2025) & `RAGOrigin` (IEEE S&P 2026) :** attribution *post-hoc* des passages responsables.
