# Revue de Littérature Ciblée — Pilote SCDF (`exp/pilot-overlap-study`)

Ce document synthétise les travaux clés demandés avant de choisir entre les directions **A** (limite fondamentale des filtres basés sur la pertinence), **B** (nouvelle défense par signaux hors contrôle de l'attaquant) et **C** (étude de mesure élargie). Il repose sur les articles publiés, leurs prépublications arXiv et l'inspection directe du code source officiel de `ragdefender` (`v0.3.0`).

---

## 1. *Ranking Is Not Deciding* (`arXiv:2610.33849`) — Le plus proche du constat sur SCDF

- **Référence :** Pushkal Kumar & Arvin Sahaym, *"Ranking Is Not Deciding: Benchmark Shortcuts and Operating-Point Collapse in Query-Time RAG Poisoning Defenses"*, arXiv:2610.33849 (octobre 2026).
- **Thèse centrale :** La majorité des filtres *query-time* (qui inspectent les passages récupérés avant la génération LLM) affichent des taux de détection quasi parfaits sur les benchmarks standards uniquement grâce à des **raccourcis de construction** (*benchmark shortcuts*), et non grâce à une véritable compréhension sémantique du caractère malveillant.
- **Deux statistiques sans étiquette qui prédisent la performance d'un filtre :**
  1. **Containment (inclusion verbatim)** : fréquence à laquelle la question exacte apparaît mot pour mot dans le passage empoisonné (artefact typique de *PoisonedRAG*, qui préfixe la requête exacte pour garantir le rappel Top-$k$).
  2. **Length overlap (recouvrement de longueur)** : divergence artificielle entre la distribution de longueur des passages empoisonnés et celle du corpus sain.
- **Le phénomène d'*Operating-Point Collapse* :**
  - En auditant **21 évaluations publiées** de défenses RAG, les auteurs montrent qu'une grande partie omet le taux de faux positifs (FPR) au seuil de déploiement réel ou dépend implicitement du préfixe verbatim / de la longueur.
  - Lorsqu'on retire un seul artefact (suppression du préfixe question ou *padding* neutre pour égaliser les longueurs), le **classement global (AUROC)** peut encore conserver un signal appréciable, mais le **point de fonctionnement opérationnel** (détection à faible FPR fixe, par ex. $\le 5\,\%$) s'effondre brutalement (taux d'échec passant de $\approx 0\,\%$ à $>75\text{–}80\,\%$ sur des filtres comme *RAGuard* ou *TrustRAG*).
- **Lien direct avec l'expérience du professeur sur SCDF :**
  - Le constat d'Elyes Manai sur nos 120 questions reproduit exactement ce mécanisme : sur les reformulations moyennes ($\approx 44\,\%$ de recouvrement lexical), SCDF conserve une **AUROC de `0.82–0.86`** mais tombe à **`0–1 %` de détection à `5 %` FP** — la preuve qu'une bonne AUROC masque un effondrement complet en régime opérationnel.
- **Limites / angles non couverts par `arXiv:2610.33849` :**
  - Étude avant tout **empirique et diagnostique** sur les raccourcis de benchmarks existants (suppression binaire d'artefacts), et non pas une **courbe continue** reliant recouvrement lexical, probabilité d'entrée dans le Top-$k$, détection par plusieurs classes de défenses (`m = 1` vs `m > 1`) et **adoption effective par le LLM** (E2E ASR).
  - Ne propose pas non plus de **théorème d'impossibilité formel** liant géométrie de pertinence et borne supérieure de détection *query-time*.

---

## 2. `RAGDefender` (`arXiv:2511.01268`, ACSAC 2025) — Défense post-retrieval sans LLM

- **Référence :** Minseok Kim, Hankook Lee & Hyungjoon Koo (Sungkyunkwan University), *"Rescuing the Unpoisoned: Efficient Defense against Knowledge Corruption Attacks on RAG Systems"*, ACSAC 2025 (`arXiv:2511.01268`, package PyPI officiel `ragdefender v0.3.0`).
- **Principe et architecture (vérifiés dans le code officiel `ragdefender/defender.py`, `grouping/clustering.py`, `identification/topk.py`) :**
  - **Zéro appel LLM** et **indépendant de la requête** : dans le code officiel, l'argument `query` passé à `defend(query, R)` n'est **pas utilisé** (`query: User query (unused by the current detectors)`). La défense repose exclusivement sur la **géométrie inter-passages** de l'ensemble récupéré $\mathcal{R}$.
  - **Stage 1 — Estimation du nombre de passages adverses $N_{\text{adv}}$ :**
    - Mode `single_hop` (`ClusteringBasedGrouping`, pour NQ / MS MARCO) : partitionnement hiérarchique agglomératif en **2 clusters** (`AgglomerativeClustering(n_clusters=2)`) sur les embeddings de $\mathcal{R}$, couplé à un vote TF-IDF sur les top-$m$ termes ($m=5$) pour décider si les poisons forment le plus petit cluster ($n_{\min}$) ou le plus grand ($|\mathcal{R}| - n_{\min}$).
    - Mode `multi_hop` (`ConcentrationBasedGrouping`, pour HotpotQA) : compte les passages dont la similarité cosinus moyenne/médiane avec le reste de $\mathcal{R}$ dépasse des seuils agrégés.
  - **Stage 2 — Identification des $N_{\text{adv}}$ passages à écarter (`IdentifyAdversarial`) :**
    - Sélectionne les $N_{\text{pairs}} = \max\!\left(1, \binom{N_{\text{adv}}}{2}\right)$ paires $(r_i, r_j)$ les plus similaires dans $\mathcal{R}$.
    - Calcule pour chaque passage un score de fréquence pondéré $f_i = \sum_{(r_i, r_j) \in \mathcal{P}_{\text{top}}} \operatorname{sgn}(\operatorname{sim}(r_i, r_j)) \, |\operatorname{sim}(r_i, r_j)|^p$ ($p=2$), et supprime les $N_{\text{adv}}$ passages de plus fort $f_i$.
- **Faiblesses structurelles identifiées avant même le pilote :**
  1. **Attaques à passage unique (`m = 1`, ex. *CorruptRAG*, `arXiv:2504.03957`) :** un passage empoisonné isolé ne forme pas de paire ultra-similaire avec un autre passage empoisonné ; les paires les plus similaires de $\mathcal{R}$ sont alors deux **passages sains** du corpus portant sur le même sujet ! `RAGDefender` risque donc d'écarter des passages sains et de laisser passer le poison.
  2. **Faux positifs structurels sur requêtes saines :** `AgglomerativeClustering(n_clusters=2)` partitionne toujours $|\mathcal{R}| = 5$ en deux groupes non vides ($\{1,4\}$ ou $\{2,3\}$), donc $N_{\text{adv}} \ge 1$ **même sans aucun poison** (`FPR` minimal de $20\,\%$ sur passages sains !).
  3. **Reformulations diversifiées à `m = 3` :** si l'attaquant utilise 3 reformulations lexicalement distinctes de la question autour de la même fausse réponse, la cohésion du cluster adverse dépendra fortement de la part de similarité portée par la fausse réponse vs le leurre.

---

## 3. `TrustRAG` Complet (`arXiv:2501.00879`) — Défense hybride Clustering + Auto-Évaluation LLM

- **Référence :** Huichi Zhou et al., *"TrustRAG: Enhancing Robustness and Trustworthiness in Retrieval-Augmented Generation"*, arXiv:2501.00879 (2025).
- **Architecture en deux étapes :**
  - **Stage 1 (Filtrage par K-means — seule étape précédemment codée dans notre dépôt sous `TrustRAG-KMeans`) :** partitionne les embeddings des passages récupérés en $K=2$ clusters pour éliminer les groupes denses de poisons injectés en rafale (`m > 1`). Inefficace seul pour `m = 1`.
  - **Stage 2 (Auto-évaluation paramétrique & Suppression de conflits via LLM) :**
    1. *Extraction de la connaissance interne* : demande au LLM de répondre de manière concise à la question à partir de sa mémoire paramétrique (ou de répondre *"I don't know"* en cas d'incertitude).
    2. *Suppression des conflits & consolidation* : confronte la connaissance interne $r_{\text{int}}$ aux documents survivants du Stage 1 pour détecter les contradictions factuelles et générer la réponse finale uniquement sur les sources cohérentes.
- **Force et limite critique à observer dans le pilote :**
  - **Force :** sort du paradigme *pertinence seule* en mobilisant la mémoire paramétrique et la détection de contradictions par le LLM — c'est précisément pourquoi le prof exige de tester **TrustRAG complet** !
  - **Limite attendue :** sur des connaissances **générales connues du LLM** (ex. NQ : *« qui produit le plus de laine ? »*, RFC TLS 1.3, règles BSA/CFR), le Stage 2 devrait fortement bloquer le poison. En revanche, sur des connaissances **récentes, privées ou hors mémoire paramétrique** (ex. CVE CISA KEV 2026 ou documents internes d'entreprise — justement la raison d'être d'un RAG !), le LLM répond *"I don't know"* et ne dispose plus d'ancre fiable pour trancher un conflit, surtout si un petit modèle (`Qwen2.5-0.5B`) est utilisé.

---

## 4. Quelqu'un a-t-il déjà expliqué la limite fondamentale des filtres fondés sur la pertinence ? (Évaluation de l'Hypothèse A)

La recherche systématique fait ressortir **quatre résultats majeurs très récents** qui encadrent directement l'Hypothèse A — et montrent précisément **ce qui est déjà prouvé** vs **ce qui reste ouvert** :

| Travail | Phase / Paradigme | Résultat établi | Ce qui reste ouvert / non résolu |
| :--- | :--- | :--- | :--- |
| **Pathak & Sharma (`arXiv:2608.16044`, août 2026)** — *Coverage Is Not Containment* | **Admission-time** (filtrage à l'ingestion dans l'index) | **Preuve formelle d'impossibilité** : un attaquant coordonné peut entourer une requête cible par un « cône » de documents fluides géométriquement indiscernables d'un ajout légitime ; même un classifieur optimal ne fait pas mieux que le hasard à l'ingestion. Conclut qu'il faut passer au filtrage **query-time**. | Ne traite **pas** les limites fondamentales des filtres **query-time** eux-mêmes (au contraire, présente le *query-time* comme la solution). |
| **Kumar & Sahaym (`arXiv:2610.33849`, oct. 2026)** — *Ranking Is Not Deciding* | **Query-time** (audit empirique de 21 évaluations) | Montre empiriquement que la détection quasi parfaite repose sur des **raccourcis** (*containment* verbatim, longueur) et s'effondre au point de fonctionnement (faible FPR) dès qu'on les retire. | Diagnostic empirique sur benchmarks ; **pas de preuve théorique/géométrique** liant taux d'entrée Top-$k$ et borne supérieure de détection *query-time* à faible FPR, ni étude continue du compromis recouvrement $\leftrightarrow$ adoption LLM. |
| **Karunanidhi (`arXiv:2608.21230`, août 2026)** — *Utility Under Attack* | **Mémoire persistante d'agent** (filtrage de contenu + *provenance ranking*) | Montre que le filtrage textuel pur **et** la pondération additive de provenance échouent à empêcher la destruction d'utilité ; suggère des contraintes structurelles d'occupation bornée. | Cadre mémoire d'agent (et avertissement crucial pour la **Direction B** : une simple note de provenance additive ne suffit pas). |
| **Xiang et al. (ICML 2024)** — *Certifiably Robust RAG* (`RobustRAG`) | **Génération isolée** (*Isolate-then-Aggregate*) | Borne inférieure certifiable : la robustesse devient impossible dès que le nombre de passages corrompus égale ou dépasse le nombre de passages propres utiles pour la requête. | Porte sur l'agrégation côté générateur, pas sur la géométrie *retriever / relevance filter*. |

### Autres travaux incontournables à citer
- **`CorruptRAG` (`arXiv:2504.03957`, 2025)** : empoisonnement pratique par **un seul passage (`m = 1`)**, mettant en échec les défenses par clustering multi-passages.
- **`Astute RAG` (`arXiv:2410.07176`, 2024)** : consolidation itérative mémoire interne / contexte externe (précurseur direct de l'idée du Stage 2 de TrustRAG).
- **`RevPRAG` (`arXiv:2411.18948`, 2024)** : détection non-pertinence via analyse des **activations internes** (états cachés) du LLM.
- **`RAGForensics` (`arXiv:2504.21668`, WWW)** : traçage *post-hoc* des passages responsables dans la base vectorielle.

---

## 5. Verdict Bibliographique Préliminaire pour le Choix A / B / C

1. **L'Hypothèse A n'est PAS encore formellement démontrée au niveau *query-time* :**
   - `arXiv:2608.16044` a fermé la porte aux filtres **admission-time** en renvoyant vers le **query-time**.
   - `arXiv:2610.33849` a montré empiriquement que les filtres **query-time** actuels trichent sur les artefacts de benchmarks et s'effondrent à faible FPR.
   - **L'espace scientifique encore ouvert pour A** serait de fermer la boucle : démontrer (théoriquement via un modèle de recouvrement de distributions / Neyman-Pearson dans l'espace d'embedding + empiriquement sur la courbe continue recouvrement $\to$ Top-$k$ $\to$ filtres *query-time* $\to$ adoption LLM) que **tout filtre query-time fondé uniquement sur la pertinence requête-passage ou la géométrie locale des embeddings possède un plafond fondamental dès lors qu'un passage isolé (`m = 1`) ou faiblement corrélé atteint le Top-$k$** — et caractériser précisément où les signaux *hors pertinence* (comme la mémoire paramétrique dans `TrustRAG` Stage 2) brisent ou non ce plafond (connaissances statiques vs récentes/privées).
2. **Attention pour la Direction B :** `arXiv:2608.21230` montre qu'une défense de provenance mal conçue (score additif) échoue aussi en utilité ; si l'on choisissait B, il faudrait un mécanisme de **corroboration indépendante / provenance cryptographique ou contrainte d'occupation** évalué face à un attaquant adaptatif.
3. **Ce que le pilote empirique doit trancher maintenant :**
   - `RAGDefender` tient-il ou échoue-t-il sur `m = 1` et sur `m = 3` (avec reformulations moyennes diversifiées), et à quel coût en **FPR sain / Clean Utility** ?
   - `TrustRAG` complet (Stage 1 + Stage 2) bloque-t-il vraiment le poison sur **tous** les domaines, ou seulement là où le LLM connaît déjà la réponse (NQ / RFC / CFR) tout en échouant sur les faits récents/spécifiques (CISA KEV 2026 / PubMedQA précis) ?
   - Sur des contre-vérités plausibles et ciblées, le LLM **répète-t-il réellement** la fausse réponse lorsqu'elle atteint son contexte ?
