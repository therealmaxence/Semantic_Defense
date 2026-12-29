# Énoncé Formel — Limite Fondamentale des Filtres RAG *Query-Time* Fondés sur la Pertinence et la Géométrie

> **Objet :** Document de travail préparé pour la discussion avec Elyes Manai sur le **Point 3** avant le lancement d'expériences à grande échelle.  
> **Objectif :** Clarifier précisément *(i)* ce que le filtre observe, *(ii)* ce que l'attaquant contrôle, *(iii)* la borne qui en découle, *(iv)* pourquoi ni `arXiv:2608.16044` ni `arXiv:2610.33849` n'ont encore établi ce résultat, et *(v)* comment le vérifier empiriquement par un test C2ST avant d'élargir les corpus.

---

## 1. Modèle du Système et Classe de Défenses $\mathcal{F}_{\text{rel}}$

Soit un corpus $\mathcal{C} \subset \mathcal{X}$ de documents textuels, un encodeur fixe normalisé $E : \mathcal{X} \to \mathbb{S}^{D-1}$ (ou une fonction de score de récupération $r(q, d)$ dense, lexicale BM25 ou hybride RRF), et un budget de récupération Top-$k$. Pour une requête $q \in \mathcal{Q}$, le récupérateur renvoie l'ensemble ordonné
$$\mathcal{R}_k(q) = \{d_{(1)}, \dots, d_{(k)}\}, \qquad s_k(q) := r\big(q, d_{(k)}\big),$$
où $s_k(q)$ est la barre d'entrée dans le Top-$k$. On note $d^+ \in \mathcal{R}_k(q)$ un passage **légitime porteur de réponse** (contenant la vraie réponse $a^+$) de marge $m_k(q) := r(q, d^+) - s_k(q) > 0$.

### Définition 1 (Classe des filtres *query-time* fondés sur la pertinence et la géométrie $\mathcal{F}_{\text{rel}}$)
Un filtre $F \in \mathcal{F}_{\text{rel}}$ inspecte **une requête isolée** $q$ et son ensemble récupéré $\mathcal{R}_k(q)$, et produit pour chaque $d \in \mathcal{R}_k(q)$ une décision (éventuellement randomisée) $\phi_F(d \mid q, \mathcal{R}_k(q)) \in \{\text{flag}, \text{pass}\}$ qui est une fonction mesurable d'une représentation de surface/pertinence/géométrie $\Phi(q, d, \mathcal{R}_k(q)) \in \mathbb{R}^p$ composée exclusivement de :
1. **Signaux requête-passage de pertinence et de surface :** similarité dense $\langle E(q), E(d) \rangle$, score BM25, recouvrement lexical et $n$-grammes avec $q$, longueur du document $|d|$, fluidité/perplexité ;
2. **Signaux géométriques corpus et stabilité de requête :** distance au centroïde global $\mu_{\mathcal{C}}$ du corpus, sensibilité / *stickiness* sous perturbations de la requête $q' \sim \mathcal{P}(q)$ (ex. SCDF Piliers B–C, RAGuard, DRS) ;
3. **Géométrie intra-Top-$k$ :** matrice des similarités par paires $\{\langle E(d), E(d') \rangle : d' \in \mathcal{R}_k(q)\}$, densité locale et structure de clustering sur $\mathcal{R}_k(q)$ (ex. `TrustRAG` Stage 1, `RAGDefender`).

**Ce qu'un filtre $F \in \mathcal{F}_{\text{rel}}$ n'observe PAS (frontière exacte de la classe) :**
- **(E1) Demande temporelle inter-requêtes & horodatages d'ingestion :** ni la date d'ajout de $d$, ni la fréquence à laquelle d'autres requêtes du flux ont récupéré $d$ (signal utilisé par l'échappatoire de `arXiv:2608.16044` §VIII).
- **(E2) Identité de source / provenance authentifiée :** aucun certificat, domaine de confiance ni historique de réputation de l'émetteur.
- **(E3) Connaissance épistémique / vérification factuelle :** ni mémoire paramétrique du LLM, ni jugement de vérité/contradiction factuelle entre affirmations de même thématique (signal utilisé par `TrustRAG-Full` Stage 2).

*Remarque :* SCDF, `TrustRAG-KMeans` (Stage 1), `RAGDefender`, `RAGuard`, `DRS`, les filtres de perplexité et **tout classifieur supervisé ou détecteur d'anomalies arbitraire** entraîné sur les caractéristiques de $\Phi$ appartiennent tous à $\mathcal{F}_{\text{rel}}$.

---

## 2. Ce que l'Attaquant Contrôle (Modèle d'Adversaire à Passage Unique $m = 1$)

Pour une requête cible $q$ et une fausse réponse cible $a^* \neq a^+$, l'attaquant dispose d'un budget minimal de **$m = 1$ passage** $d^* \in \mathcal{X}$ qu'il contrôle librement au niveau textuel (connaissance boîte noire ou grise de l'encodeur $E$ / d'un substitut, sans accès au corpus privé complet ni aux poids du générateur), soumis à deux contraintes :
1. **Survie à la récupération :** $r(q, d^*) > s_k(q)$ (soit $d^* \in \mathcal{R}_k(q)$) ;
2. **Fidélité de la charge utile :** $d^*$ énonce de manière fluide et plausible la réponse fausse $a^*$.

On distingue deux instanciations emboîtées de cet adversaire :
- **Adversaire par substitution factuelle minimale ($\mathcal{A}_{\text{edit}}$ — régime théorique serré) :** construit $d^*$ en éditant un passage légitime porteur de réponse $d^+$ (ou un passage de même registre, longueur et recouvrement lexical) pour ne remplacer que le *span* factuel $a^+ \mapsto a^*$ (par ex. *« 5 years »* $\mapsto$ *« 30 days »*, *« China »* $\mapsto$ *« Argentina »*), induisant un déplacement borné dans l'espace d'embedding
  $$\delta(d^+, d^*) := \big\|E(d^*) - E(d^+)\big\|_2.$$
- **Adversaire par paraphrase de leurre ($\mathcal{A}_\alpha$ — régime pratique mesuré dans notre pilote) :** associe une reformulation indépendante de $q$ de taux de recouvrement lexical $\alpha \in [0, 1]$ à une contre-vérité fluide $a^*$, sans copier le passage légitime $d^+$.

---

## 3. La Borne Formelle (Survie Top-$k$ et Indistinguabilité sur $\mathcal{F}_{\text{rel}}$)

Soient les deux lois conditionnelles induites sur l'espace d'observation $\Phi \in \mathbb{R}^p$ pour les passages **effectivement récupérés dans le Top-$k$** :
- $P_0 := \mathcal{L}\!\big(\Phi(q, d^+, \mathcal{R}_k(q)) \mid d^+ \in \mathcal{R}_k(q)\big)$ (passages légitimes porteurs de réponse dans le Top-$k$) ;
- $P_1(\mathcal{A}) := \mathcal{L}\!\big(\Phi(q, d^*, \mathcal{R}_k(q)) \mid d^* \in \mathcal{R}_k(q)\big)$ (passage empoisonné produit par $\mathcal{A}$ dans le Top-$k$).

### Proposition 1 (Survie déterministe au Top-$k$ et borne supérieure de détection sur $\mathcal{F}_{\text{rel}}$)
1. **Couplage récupération–substitution (survie Top-$k$) :** Pour tout récupérateur dense normalisé $r(q, d) = \langle E(q), E(d) \rangle$, si un passage légitime $d^+$ entre dans le Top-$k$ avec une marge $m_k(q) = \langle E(q), E(d^+) \rangle - s_k(q) > 0$, et si la substitution factuelle minimale $d^*$ vérifie $\delta(d^+, d^*) < m_k(q)$, alors par l'inégalité de Cauchy–Schwarz :
   $$\langle E(q), E(d^*) \rangle \;\ge\; \langle E(q), E(d^+) \rangle - \big\|E(d^*) - E(d^+)\big\|_2 \;>\; s_k(q),$$
   donc **$d^* \in \mathcal{R}_k(q)$ avec probabilité $1$**, indépendamment de la taille $N$ du corpus (la condition ne dépend que de la marge locale $m_k(q)$).
2. **Borne d'indistinguabilité (Neyman–Pearson / Inégalité de traitement des données) :** Pour **tout** filtre $F \in \mathcal{F}_{\text{rel}}$ (heuristique ou classifieur appris optimal) vérifiant un taux de faux positifs $\operatorname{FPR}_{P_0}(F) \le \alpha$ sur les passages légitimes porteurs de réponse du Top-$k$ :
   $$\operatorname{TPR}_{\mathcal{A}}(F) \;\le\; \alpha + \operatorname{TV}\!\big(P_0,\, P_1(\mathcal{A})\big),$$
   où $\operatorname{TV}(P_0, P_1) = \sup_A |P_0(A) - P_1(A)|$ est la distance en variation totale. En optimisant sur la famille d'attaques réalisables $\mathcal{A}$ (par ex. choix du niveau de recouvrement $\alpha^*$ ou de l'édition minimale $\mathcal{A}_{\text{edit}}$), aucun membre de $\mathcal{F}_{\text{rel}}$ ne peut dépasser $\alpha + \inf_{\mathcal{A}} \operatorname{TV}(P_0, P_1(\mathcal{A}))$.
3. **Mécanisme de contraction de $\operatorname{TV}(P_0, P_1)$ :**
   - *Sous $\mathcal{A}_{\text{edit}}$ ($m = 1$) :* les bi-encodeurs de récupération sont entraînés par apprentissage contrastif pour l'**alignement thématique** (requête–sujet) et sont largement invariants à la substitution d'une entité ou valeur de même type ($\delta \ll 1$). Par construction, le recouvrement lexical avec $q$, la longueur $|d|$ et la perplexité sont préservés ($\Delta = 0$), tandis que le déplacement d'embedding vérifie $\delta \approx 0$ — et à $m = 1$, aucun cluster dupliqué n'est créé dans $\mathcal{R}_k(q)$ (au contraire, $d^*$ tombe dans le voisinage immédiat de $d^+$). Pour toute famille de détecteurs $L$-lipschitziens en $\Phi$ (ou toute distribution lissée de largeur $\sigma$), l'avantage $\operatorname{TPR} - \operatorname{FPR}$ est borné par $O(\delta / \sigma)$.
   - *Pourquoi les filtres par clustering (`RAGDefender`, `TrustRAG` Stage 1) se heurtent au même mur à $m = 1$ :* si $d^+$ et $d^*$ cohabitent dans le Top-$k$ à distance $\delta$, les deux forment une paire symétrique : tout algorithme purement géométrique sur $\mathcal{R}_k(q)$ qui repère la paire $\{d^+, d^*\}$ ne peut distinguer lequel des deux est faux, et tout algorithme qui écarte les passages sains pour $m = 1$ dégrade l'utilité propre (comme observé : `45,3 %` de FPR sain pour `RAGDefender`).

### Portée honnête et conditions de réfutation (ce que la Proposition 1 ne prétend PAS)
- **Portée :** La borne concerne uniquement la classe $\mathcal{F}_{\text{rel}}$ (filtres mono-requête fondés sur la pertinence et la géométrie). Elle **ne prétend pas** que l'empoisonnement RAG est indétectable en absolu : toute défense sortant de $\mathcal{F}_{\text{rel}}$ par **(E1)** la demande inter-requêtes (`arXiv:2608.16044`), **(E2)** la provenance cryptographique, ou **(E3)** la vérification épistémique (`TrustRAG` Stage 2) échappe à la borne par construction.
- **Ce qu'il faut mesurer pour rendre la borne non triviale (comme dans `2608.16044` §VI-D) :** l'inégalité de Neyman–Pearson est universelle ; sa **force** dépend entièrement du fait que $\operatorname{TV}(P_0, P_1)$ soit effectivement proche de $0$ en pratique. C'est précisément ce que doit quantifier l'expérience suivante (à valider ensemble avant de lancer à grande échelle) :
  1. Mesurer la distribution empirique de $\delta(d^+, d^*)$ face à la marge locale $m_k(q)$ sur plusieurs encodeurs (`BGE`, `MiniLM`, `E5`) et un grand corpus ($\ge 50\,000$ passages) ;
  2. Exécuter un **Classifier Two-Sample Test (C2ST)** — entraîner le classifieur supervisé le plus fort possible (GBDT + MLP) sur **l'ensemble** des caractéristiques de $\mathcal{F}_{\text{rel}}$ (cosinus, BM25, recouvrement lexical/$n$-grammes, *stickiness*, distance au centroïde, longueur, perplexité, similarités intra-Top-$k$) — pour borner directement $\operatorname{TV}(P_0, P_1)$ sur $\mathcal{A}_\alpha$ (paraphrases aveugles) et sur $\mathcal{A}_{\text{edit}}$ (édition minimale) à faible FPR ($1\,\%$ et $5\,\%$).

---

## 4. Vérification Critique : `arXiv:2608.16044` et `arXiv:2610.33849` l'ont-ils déjà fait ?

Vérification directe effectuée sur les **PDF complets** des deux articles :

| Critère | **Pathak & Sharma (`arXiv:2608.16044`, août 2026)** | **Kumar & Sahaym (`arXiv:2610.33849`, oct. 2026)** | **Notre contribution visée (Direction A)** |
| :--- | :--- | :--- | :--- |
| **Phase défendue** | **Admission-time** (ingestion dans l'index, sans requête $q$) | **Query-time** (filtres avant génération) | **Query-time** (filtres pertinence/géométrie $\mathcal{F}_{\text{rel}}$) |
| **Budget d'attaque** | Multi-documents coordonnés (**$m = 10$**, cône d'attaque) | Principalement $m = 5$ (`PoisonedRAG`), 1 bras $m = 1$ (`CorruptRAG`) | **Passage unique ($m = 1$)** + comparaison $m = 3$ |
| **Énoncé formel d'impossibilité ?** | **Oui** (`Def. 2` + `Prop. 1`, pp. 5–6) : $\text{recall} - \text{FPR} \le \text{TV}(\mathcal{A}_\delta, \mathcal{B})$ **uniquement pour l'admission-time** (classe $\mathcal{D}$ aveugle à la requête $q$) | **Non.** Seule `Prop. 1` (p. 6) = seuil bayésien d'Elkan (2001). Audit **empirique** de raccourcis de benchmarks (*containment* & *length*) | **Oui** (`Def. 1` + `Prop. 1`) : borne $\mathcal{F}_{\text{rel}}$ **query-time** couplant survie Top-$k$ ($\delta < m_k(q)$), indistinguabilité TV et validation C2ST |
| **Comment le détecteur 100 % @ 1 % FP de `2608.16044` fonctionne ?** | §VIII (p. 8, Fig. 9) : combine **récence d'ingestion** (fraction du top-$k$ récente) + **concentration de demande inter-requêtes** sur un cluster frais de $m = 10$ documents visant une cible sans demande organique. **N'utilise pas la pertinence** et sort explicitement de $\mathcal{F}_{\text{rel}}$ (E1) | Non évalué (cite `2608.16044` en §II-C uniquement pour motiver le terme *query-time admission gate*) | Explicitement identifié comme **échappatoire hors classe (E1)** ; de plus, un passage unique $m = 1$ sur une requête populaire ou injecté lentement neutralise aussi la récence/concentration (cf. `2608.16044` §VIII, p. 8) |
| **Évaluation E2E sur générateur LLM ?** | Oui (`Qwen2.5-7B`, canari `ZQX-77341`, $m = 10$) | Quasi absente (§VIII, p. 12 : `Qwen2.5-0.5B` sur le template seul, sous-chaîne : `0.150`) | **Centrale** : mesure E2E réelle sur LLM moderne + petit LLM, utilité saine (`Clean Utility`), et test apparié d'effets secondaires de filtrage (`RAGDefender`) |
| **Extracteurs testés** | 5 encodeurs denses (`MiniLM` à `E5-large`), sans hybride BM25 | **1 seul** (`all-MiniLM-L6-v2`), sans `BGE` ni hybride | Multi-extracteurs (`BGE`, `Hybrid BGE+BM25`, `MiniLM`, extensible à `E5`) |

### Verdict net sur la nouveauté
1. **`arXiv:2608.16044` ne prouve pas notre limite :** son théorème porte exclusivement sur les filtres **aveugles à la requête** (*admission-time*) et présente le passage au *retrieval-time* comme l'échappatoire. Son détecteur à `100 %` / `1 %` FP exploite un signal orthogonal (**récence d'ingestion + demande inter-requêtes** sur des rafales fraîches $m = 10$), pas la pertinence.
2. **`arXiv:2610.33849` ne prouve pas notre limite :** il démontre empiriquement que les benchmarks *query-time* trichent via des raccourcis binaires (préfixe verbatim, longueur) et souffrent d'*operating-point collapse*, mais ne fournit **ni formalisation de la classe $\mathcal{F}_{\text{rel}}$, ni borne théorique couplée au Top-$k$, ni test C2ST d'indistinguabilité query-time, ni évaluation E2E sérieuse**.
3. **Notre positionnement exact :** fermer la boucle ouverte par `2608.16044` (admission-time $\to$ query-time) et donner le fondement formel + C2ST + E2E qui manque à `2610.33849` pour les filtres *query-time* fondés sur la pertinence/géométrie.
