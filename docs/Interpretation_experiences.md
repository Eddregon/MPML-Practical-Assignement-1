# Interprétation des expériences de régression logistique parallèle

Lecture des résultats arrêtée au **01/12/2026 à 20:24:02 (heure de Paris, UTC+1)**. Campagne analysée : **`20261201T175212_424261Z`**.

Ce document explique les mesures réellement sauvegardées dans cette campagne.
Les campagnes antérieures restent séparées : leurs temps ne sont pas ajoutés
comme des répétitions de celle-ci. Les explications possibles des variations de
temps sont distinguées des observations établies par les fichiers.

| Expérience | Résultats sauvegardés | État à la lecture |
| --- | --- | --- |
| 1a et 1b - hyperparamètres | 80/80 points de coût | Terminées |
| 2 - workers = partitions, sans cache | 17/17 | Terminée |
| 3a - DAG | Figure disponible | Disponible |
| 3b - placements du cache | 5/5 | Terminée |
| 3c - balayage avec cache | 17/17 | Terminée |
| 4 - partitions, quatre workers | 8/8 | Terminée |
| 5 - workers, deux partitions | 17/17 | Terminée |

Les cinq expériences sont maintenant terminées : **64/64 essais
chronométrés**, auxquels s'ajoutent les huit entraînements d'hyperparamètres.
Le notebook sauvegardé contient **13/13 cellules de
code exécutées et 0 erreur**, et sa cellule finale confirme que
toutes les expériences demandées ont été réalisées. Cette interprétation porte
sur la campagne complète ainsi sauvegardée.

## 0. Ce qui a été fait et comment lire les mesures

Le classifieur apprend à distinguer le trafic normal, étiqueté 0, du trafic botnet,
étiqueté 1. Chaque exemple possède onze caractéristiques numériques. Ces
caractéristiques sont centrées et réduites avant l'apprentissage. Le modèle
calcule une probabilité, puis utilise le seuil de 0,5 pour produire sa classe.

À chaque itération, tous les exemples contribuent au calcul du gradient. Spark
répartit ce calcul entre les partitions, puis agrège les contributions pour
mettre à jour les poids et le biais. Dix itérations correspondent à dix mises à
jour utilisant le dataset complet. L'implémentation actuelle réalise aussi une
évaluation finale du coût et du gradient, soit onze agrégations dans `train`.
Cette même implémentation est utilisée dans tous les essais comparés.

### Environnement et paramètres conservés

| Élément | Valeur |
| --- | --- |
| Dataset | 1 000 000 de lignes ; 11 caractéristiques et 1 étiquette |
| Taille du CSV | 278 934 333 octets |
| Environnement | Docker, Linux sous WSL2, architecture x86_64 |
| Cœurs physiques déclarés et vérifiés sur cette machine | 14 |
| Processeurs logiques visibles | 18 |
| Ressources globales Docker relevées | 18 CPU logiques ; 12 238 626 816 octets, soit environ 11,40 Gio |
| Mémoire JVM du driver Spark | 4g |
| Python / PySpark | 3.10.12 / 3.5.5 |
| NumPy / Matplotlib | 2.2.1 / 3.10.0 |
| Mises à jour de descente de gradient | 10 |
| Initialisation | Même graine NumPy : 42 avant chaque entraînement |
| Expériences 2 à 5 | Learning rate = 1,5 ; régularisation = 0 |
| Répétitions par configuration | 1 |
| Plage de workers des expériences 2, 3c et 5 | 1 à 17 ; MaxCores est fixé aux 14 cœurs physiques |

Un worker désigne ici une capacité d'exécution simultanée dans `local[W]`, sur
la même machine. Une partition est un morceau du dataset qu'une tâche peut
traiter. Augmenter W ouvre davantage de possibilités d'exécution ; il faut aussi
des partitions disponibles pour les utiliser.

Le temps mesuré comprend la lecture, l'ajustement des partitions, le parsing,
la normalisation, l'entraînement et l'accuracy sur les données d'entraînement.
La création du SparkContext, le nettoyage des caches, les écritures des résultats
et les graphiques sont hors chronomètre. Le premier remplissage du cache est
inclus, de même que le démarrage des processus Python pendant la première
action. Aucun RDD des essais sans cache n'est persisté. Les configurations sont
chronométrées successivement dans un ordre mélangé reproductible ; les courbes
les présentent ensuite par nombre croissant de workers ou de partitions.

Le dataset a été lu lors de la validation préalable et des essais précédents.
Le système d'exploitation peut donc conserver des données en mémoire : « sans
cache » signifie sans cache de RDD Spark, et ne garantit pas une lecture depuis
un disque froid à chaque essai.

### Coût, accuracy, temps et speed-up

- **Coût** : objectif moyen d'apprentissage, incluant la pénalité L2 quand lambda
  est non nul. Il tient compte des probabilités et pénalise les erreurs confiantes.
  Un coût de 0,22 ne signifie pas 22 % d'erreurs.
- **Accuracy** : proportion de classes correctement prédites au seuil de 0,5.
- **Temps** : durée en secondes de toute la chaîne mesurée.
- **Speed-up parallèle** : `S(n) = T(1) / T(n)`, calculé à politique de cache fixe.
- **Gain du cache au même n** : `G(n) = T_sans_cache(n) / T_avec_cache(n)`.
  Un gain supérieur à 1 indique une accélération ; un gain inférieur à 1 indique
  une exécution plus lente avec cache dans cette comparaison.

Une seule répétition est disponible pour chaque configuration. La « médiane »
présente dans les CSV est donc simplement ce temps unique. Les écarts-types
automatiquement égaux à zéro ne prouvent aucune stabilité. Les pourcentages
présentés ci-dessous décrivent cette campagne ; leur significativité n'est pas
établie par des répétitions.

## 1. Hyperparamètres : comment le modèle apprend

### 1a. Effet du learning rate

Quatre entraînements utilisent les mêmes données, les mêmes poids initiaux et
dix mises à jour. La régularisation reste nulle ; seul le learning rate varie.

![Évolution du coût selon le learning rate](../results/experiments/20261201T175212_424261Z/exp1_learning_rate.png)

| Learning rate | Coût après 10 mises à jour |
| --- | --- |
| 0,01 | 1,567114 |
| 0,10 | 1,104472 |
| 0,50 | 0,389484 |
| 1,50 | 0,220522 |

**Observation.** Les quatre courbes diminuent sur les dix itérations. La baisse
est lente avec 0,01, plus marquée avec 0,1, et beaucoup plus rapide avec 0,5 et
1,5. Avec 1,5, le coût à la troisième itération est environ 0,389662 : il est
presque identique à celui obtenu après dix itérations avec 0,5, soit 0,389484.

**Interprétation.** Le learning rate règle l'amplitude des corrections. Ici,
les petits pas exploitent peu le budget limité à dix mises à jour. Le pas 1,5
produit la plus forte amélioration par itération parmi les valeurs testées, sans
oscillation ni divergence observée. Le premier point de chaque courbe correspond
au coût après une mise à jour ; les hauteurs initiales différentes ne signifient
pas que les poids de départ étaient différents.

**Portée.** Le meilleur coût observé dans cette comparaison est obtenu avec
1,5. Cela ne démontre ni un optimum universel du learning rate ni la convergence
complète en dix mises à jour : le coût diminue encore à la dernière itération.
Ces courbes étudient une progression par itération, sans mesurer la durée totale
nécessaire pour atteindre un même niveau de coût.

### 1b. Effet de la régularisation

Le learning rate reste fixé à 1,5. Quatre valeurs de lambda sont comparées avec
la même initialisation et dix mises à jour.

![Évolution du coût selon la régularisation](../results/experiments/20261201T175212_424261Z/exp1_lambda_reg.png)

| Lambda | Coût régularisé après 10 mises à jour |
| --- | --- |
| 0,00 | 0,220522 |
| 0,01 | 0,223377 |
| 0,10 | 0,246934 |
| 1,00 | 0,376127 |

**Observation.** Les courbes lambda = 0 et 0,01 sont très proches. Lambda = 0,1
donne une courbe légèrement plus élevée. Lambda = 1 atteint un plateau beaucoup
plus prononcé, autour de 0,376. Toutes les valeurs testées produisent une baisse
du coût sur la période observée.

**Interprétation.** La pénalité est `lambda × somme(w²) / (2 × 11)` dans ce code.
Elle encourage des poids plus petits et modifie le compromis que le modèle
optimise. Une forte régularisation peut limiter l'ajustement aux données
d'entraînement et changer le niveau auquel l'objectif se stabilise.

**Portée.** Les objectifs comparés contiennent des pénalités différentes. Le
coût plus élevé avec lambda = 1 ne démontre donc pas une moins bonne précision
sur de nouvelles données. Aucune conclusion de surapprentissage, de
sous-apprentissage ou de meilleure généralisation ne peut être tirée de ces
seules courbes. Il faudrait une évaluation sur validation pour départager les
valeurs de lambda selon cet objectif.

**Formulation utilisable dans le rapport.** Avec dix mises à jour, le learning
rate 1,5 fournit la diminution la plus rapide du coût parmi les valeurs étudiées.
Une faible régularisation modifie peu les courbes, tandis qu'une régularisation
forte conduit à un plateau plus élevé de l'objectif pénalisé. La généralisation
n'est pas évaluée dans cette expérience.

## 2. Workers et partitions sans cache

On impose `W = P = n` pour n de 1 à 17. Le nombre de partitions obtenu est
vérifié. Les paramètres du modèle restent fixes : seul le parallélisme varie.

![Temps et speed-up sans cache](../results/experiments/20261201T175212_424261Z/exp2_performance_speedup.png)

| Workers = partitions | Temps sans cache (s) | Speed-up T(1)/T(n) |
| --- | --- | --- |
| 1 | 129,39 | 1,00 |
| 2 | 81,89 | 1,58 |
| 3 | 76,44 | 1,69 |
| 4 | 70,57 | 1,83 |
| 5 | 53,95 | 2,40 |
| 6 | 71,81 | 1,80 |
| 7 | 119,21 | 1,09 |
| 8 | 86,94 | 1,49 |
| 9 | 51,08 | 2,53 |
| 10 | 53,91 | 2,40 |
| 11 | 52,82 | 2,45 |
| 12 | 68,08 | 1,90 |
| 13 | 53,78 | 2,41 |
| 14 | 42,05 | 3,08 |
| 15 | 51,95 | 2,49 |
| 16 | 40,51 | 3,19 |
| 17 | 48,78 | 2,65 |

**Observation.** Le temps passe de 129,39 s à un worker à
40,51 s au minimum mesuré, obtenu avec 16 workers et
16 partitions. Cela représente un speed-up de
3,19 et une réduction de durée de
68,69 % relativement à un worker.
Quatorze workers donnent aussi un temps faible, 42,05 s ;
la différence entre 14 et 16 n'est que de 1,54 s.

La courbe n'est pas monotone : 7 workers nécessitent 119,21 s,
contre 53,95 s à 5 workers ; 17 workers sont plus lents que 16.
Les points à 6–8 et 12 présentent notamment des ralentissements visibles.

**Interprétation.** La répartition du travail réduit globalement la durée,
mais les tâches doivent être lancées, les données parcourues et les résultats
agrégés. Ces coûts ne disparaissent pas en ajoutant des workers. L'amélioration
reste très inférieure au speed-up idéal égal à n. Au minimum observé, l'efficacité
parallèle `S(n)/n` vaut environ
19,96 %. Cet indicateur de scaling ne
mesure pas directement le pourcentage d'utilisation des CPU.

**Explications possibles des irrégularités.** Charge d'autres programmes,
ordonnancement de Windows/WSL2, fréquence des CPU, accès à la mémoire, coûts des
processus Python et répartition inégale du travail peuvent intervenir. Les CSV
indiquent également `coalesce` aux points 1–8, contre aucun ajustement aux points
9–17. Une fusion sans redistribution peut produire des partitions de tailles
inégales et un temps dominé par la tâche la plus lente. Les durées et tailles
individuelles des tâches n'ont pas été enregistrées : aucune de ces causes n'est
démontrée séparément par la courbe.

**Conclusion à retenir.** Le choix 16/16 est le minimum observé de cette
campagne et constitue la configuration utilisée pour comparer les placements du
cache. Une mesure par point et une courbe aussi irrégulière ne suffisent pas à
établir qu'il sera systématiquement meilleur que 14/14 ou d'autres réglages proches.

## 3. Cache : quelles opérations évite-t-on de recalculer ?

### 3a. Lecture du DAG complet

![DAG de la chaîne de calcul complète](../results/experiments/20261201T175212_424261Z/exp3a_complete_dag.png)

Le fichier est lu, réparti en partitions, découpé en colonnes, puis converti en
couples `(X, y)`. Un premier calcul parallèle produit les statistiques de
normalisation. Le RDD normalisé est ensuite réutilisé à chaque calcul de gradient
et pour l'accuracy finale.

Sans persistance, une nouvelle action peut réexécuter la lignée en amont : lecture,
parsing et transformation des exemples. Les moyennes et écarts-types, déjà
calculés et conservés sur le driver, ne sont pas réestimés à chaque gradient ;
c'est leur application à chaque exemple qui est répétée dans la lignée.

| Placement | Travail réutilisé après matérialisation | Travail encore répété pour les actions suivantes |
| --- | --- | --- |
| `none` | Aucun RDD persisté | Lecture, parsing, application de la normalisation, gradient ou prédiction |
| `lines` | Lignes de texte déjà lues | Découpage, conversion numérique, normalisation, gradient ou prédiction |
| `parsed` | Couples numériques `(X, y)` | Application de la normalisation, gradient ou prédiction |
| `normalized` | Données déjà prêtes pour le modèle | Gradient ou prédiction avec les paramètres courants |
| `parsed+normalized` | Données parsées pendant la préparation, puis données normalisées | Gradient ou prédiction après matérialisation du RDD normalisé |

Le cache du gradient n'est pas proposé : ce calcul dépend de poids qui changent
à chaque mise à jour. Les exemples normalisés, eux, restent identiques. Un cache
est déclaré avant sa première utilisation mais se remplit lors d'une action ;
ce premier remplissage est bien inclus dans les durées comparées.

### 3b. Comparaison des placements à W = P = 16

![Comparaison des stratégies de cache à seize workers et partitions](../results/experiments/20261201T175212_424261Z/exp3b_cache_strategies.png)

| Stratégie | Appels cache() | Temps (s) | Réduction vs sans cache de cette expérience |
| --- | --- | --- | --- |
| none | 0 | 52,06 | 0,00 % |
| lines | 1 | 47,64 | 8,50 % |
| parsed | 1 | 55,99 | -7,54 % |
| normalized | 1 | 38,96 | 25,17 % |
| parsed+normalized | 2 | 38,68 | 25,71 % |

**Observation.** Le minimum numérique est `parsed+normalized`, avec
38,678 s. Le seul cache des données
normalisées donne 38,958 s : l'écart
est de seulement 0,279 s,
soit 0,72 %,
pour un appel à `cache()` supplémentaire.

**Interprétation.** Cacher les données normalisées évite le plus de travail
réutilisable pendant l'apprentissage : le modèle peut reprendre directement les
vecteurs préparés. Le cache des données parsées peut, en complément, éviter une
nouvelle lecture et conversion entre le calcul initial des statistiques et la
première matérialisation des données normalisées. Une fois ce dernier cache
rempli, l'apport du cache amont à l'entraînement est plus limité.

Le cache des lignes apporte un gain modeste dans cette comparaison. Le cache
des données parsées seul est même plus lent que la référence sans cache.
Matérialisation, sérialisation/désérialisation et mémoire occupée peuvent peser,
mais la variabilité des mesures empêche d'attribuer ce résultat à un mécanisme
unique sans mesures supplémentaires.

**Point important pour l'exigence « meilleur temps avec le moins d'appels ».**
L'algorithme de sélection du notebook retient le plus petit temps puis départage
les égalités par le nombre d'appels : il a donc choisi deux caches. Sur le plan
de l'interprétation, un avantage ponctuel de 0,28 s sur un seul essai ne démontre
pas l'utilité du deuxième cache. `normalized` constitue un candidat plus simple,
à confirmer par répétitions. La partie 3c a réellement été exécutée avec deux
caches : ses résultats doivent conserver cette étiquette, sans être attribués
à la stratégie à un seul cache.

**Variabilité directement visible.** La référence sans cache à 16/16 prend
40,51 s dans l'expérience 2 et
52,06 s dans cette comparaison, soit
28,52 % de plus. Le gain de
chaque ligne du tableau ci-dessus utilise la référence de cette même comparaison,
52,06 s. Les deux valeurs de référence ne sont
pas interchangeables pour annoncer un pourcentage précis.

### 3c. Même balayage avec deux caches, comparé à la référence sans cache

![Temps et speed-up avec et sans cache](../results/experiments/20261201T175212_424261Z/exp3c_cache_vs_no_cache.png)

| W = P | Sans cache (s) | Deux caches (s) | Gain du cache | Réduction du temps | Observation |
| --- | --- | --- | --- | --- | --- |
| 1 | 129,39 | 72,16 | 1,79 | 44,23 % | Temps réduit avec cache |
| 2 | 81,89 | 43,27 | 1,89 | 47,16 % | Temps réduit avec cache |
| 3 | 76,44 | 38,61 | 1,98 | 49,49 % | Temps réduit avec cache |
| 4 | 70,57 | 41,99 | 1,68 | 40,49 % | Temps réduit avec cache |
| 5 | 53,95 | 30,67 | 1,76 | 43,16 % | Temps réduit avec cache |
| 6 | 71,81 | 41,30 | 1,74 | 42,49 % | Temps réduit avec cache |
| 7 | 119,21 | 53,32 | 2,24 | 55,27 % | Temps réduit avec cache |
| 8 | 86,94 | 31,74 | 2,74 | 63,50 % | Temps réduit avec cache |
| 9 | 51,08 | 27,89 | 1,83 | 45,41 % | Temps réduit avec cache |
| 10 | 53,91 | 29,46 | 1,83 | 45,35 % | Temps réduit avec cache |
| 11 | 52,82 | 37,82 | 1,40 | 28,39 % | Temps réduit avec cache |
| 12 | 68,08 | 38,12 | 1,79 | 44,00 % | Temps réduit avec cache |
| 13 | 53,78 | 37,53 | 1,43 | 30,21 % | Temps réduit avec cache |
| 14 | 42,05 | 38,43 | 1,09 | 8,60 % | Gain faible |
| 15 | 51,95 | 38,19 | 1,36 | 26,50 % | Temps réduit avec cache |
| 16 | 40,51 | 64,19 | 0,63 | -58,46 % | Plus lent avec cache |
| 17 | 48,78 | 38,61 | 1,26 | 20,85 % | Temps réduit avec cache |

**Observation.** Le cache réduit le temps à 16 des 17 points. Le minimum de la
courbe avec cache est atteint à 9/9, avec
27,89 s. Le réglage le plus rapide observé change donc avec
la stratégie de calcul : il passe de 16/16 sans cache à 9/9 avec les deux caches.

À 8/8, le gain du cache atteint 2,74 fois et la durée
diminue de 63,50 %. À 14/14, le gain est faible,
1,09 fois. À 16/16, le cache donne au contraire
64,19 s contre 40,51 s sans cache : il augmente
la durée de 58,46 % dans cette comparaison.

**Le point 16/16 exige de la prudence.** La même stratégie à deux caches,
avec les mêmes nombres de workers et partitions, avait pris
38,68 s en 3b, contre
64,19 s en 3c, soit un écart de
65,97 %. Ces essais
proviennent de parties différentes de la campagne et ne constituent pas une
série de répétitions contrôlée ; ils montrent néanmoins qu'une seule valeur
ne décrit pas de façon robuste le comportement de cette configuration.
La courbe ne permet pas de trancher entre bruit de mesure, charge extérieure,
pression mémoire ou autre coût du cache. Ce point reste dans l'analyse et doit
être vérifié, plutôt qu'écarté pour rendre la courbe plus régulière.

**Pourquoi les courbes de speed-up restent proches alors que le temps baisse ?**
Le cache réduit aussi la référence à un worker, de 129,39 s à
72,16 s. Chaque courbe utilise sa propre référence. Le maximum
sans cache vaut 3,19, tandis que le maximum
avec cache vaut 2,59. Cela ne contredit pas le temps
absolu plus faible avec cache : les dénominateurs de référence diffèrent.

Le rapport `T_sans_cache(1)/T_cache(9)` vaut environ
4,64. C'est un gain combinant parallélisme et cache.
Le speed-up parallèle de la courbe cachée à 9 workers reste
`T_cache(1)/T_cache(9)`, soit 2,59.

**Conclusion à retenir.** La réutilisation des données normalisées est cohérente
avec les gains observés sur la majorité des points. Les mesures ne démontrent
pas que le cache améliore chaque configuration, ni que deux caches sont
systématiquement préférables à un seul. Réduire le travail répété peut aussi
modifier le nombre de workers auquel le meilleur temps est atteint.

## 4. Effet des partitions avec quatre workers

Protocole : **W = 4, P de 1 à 8, sans cache**. Les autres paramètres et les bornes du chronomètre restent identiques.

**État : Terminée.**

![Effet des partitions avec quatre workers](../results/experiments/20261201T175212_424261Z/exp4_partitions.png)

| Partitions | Temps sans cache (s) |
| --- | --- |
| 1 | 128,01 |
| 2 | 86,81 |
| 3 | 75,54 |
| 4 | 72,16 |
| 5 | 65,54 |
| 6 | 86,27 |
| 7 | 82,74 |
| 8 | 81,22 |

**Observation.** Le plus petit temps parmi les points disponibles est 65,54 s avec 5 partitions. Il s’agit du minimum mesuré, avec une seule répétition par point.

**Interprétation du mécanisme.** Avec une partition, une seule tâche peut
traiter les données dans les principaux stages, même si quatre capacités
d'exécution sont disponibles. Augmenter le nombre de partitions ouvre davantage
de parallélisme. Au-delà de quatre partitions, les tâches passent par plusieurs
vagues : cela peut améliorer la répartition des tailles et du travail, mais
ajoute des coûts d'ordonnancement. Le meilleur nombre de partitions ne se déduit
donc pas uniquement du nombre de workers.

Dans les mesures disponibles, le passage de 1 à 5 partitions réduit la durée de 128,01 s à 65,54 s, soit un facteur 1,95. Cinq partitions peuvent ainsi être plus rapides que quatre dans cette observation, sans ajouter de workers.

Le point à 6 partitions remonte à 86,27 s, contre 65,54 s à 5. Cette remontée montre que l'augmentation des partitions n'améliore pas chaque mesure. Déséquilibre des partitions, vagues de tâches et variabilité de la machine sont des explications possibles ; elles ne sont pas départagées par ce seul essai.

**Portée.** Comparer tous les points disponibles et leur régularité avant de
conclure. Les CSV de cette expérience indiquent l'ajustement des partitions ;
sans tailles ni durées par tâche, une meilleure répartition de charge reste une
interprétation possible, pas une mesure directement démontrée.

## 5. Effet des workers avec deux partitions

Protocole : **P = 2, W de 1 à 17, sans cache**. Les autres paramètres et les bornes du chronomètre restent identiques.

**État : Terminée.**

![Effet des workers avec deux partitions](../results/experiments/20261201T175212_424261Z/exp5_workers.png)

| Workers | Temps sans cache (s) |
| --- | --- |
| 1 | 135,07 |
| 2 | 89,56 |
| 3 | 88,72 |
| 4 | 93,00 |
| 5 | 94,94 |
| 6 | 94,06 |
| 7 | 92,46 |
| 8 | 101,89 |
| 9 | 97,04 |
| 10 | 87,83 |
| 11 | 89,94 |
| 12 | 89,86 |
| 13 | 96,51 |
| 14 | 89,80 |
| 15 | 89,85 |
| 16 | 91,11 |
| 17 | 90,02 |

**Observation.** Le plus petit temps parmi les points disponibles est 87,83 s avec 10 workers. Il s’agit du minimum mesuré, avec une seule répétition par point.

**Interprétation du mécanisme.** Avec deux partitions, les principaux stages
de traitement de ce RDD disposent de deux tâches. Le passage de un à deux
workers peut donc exécuter ces tâches simultanément. Ajouter d'autres workers
ne crée pas davantage de partitions : les capacités supplémentaires ne
permettent pas de traiter plus de deux de ces tâches à la fois. On s'attend à
un plafonnement du bénéfice dans ces stages, pas à une accélération linéaire
jusqu'à dix-sept workers.

Cette attente concerne les stages à deux partitions. Elle ne constitue pas,
à elle seule, une mesure du temps de toute la chaîne ou du coût des autres
opérations. La courbe peut fluctuer à cause de l'ordonnancement et de la charge
de la machine ; il faut comparer l'ampleur de ces fluctuations au gain observé.

**Comparaison mesurée de 1 à 2 workers.** Les durées sont 135,07 s et 89,56 s, soit un rapport de 1,51. Ce rapport mesure le gain observé sur toute la chaîne ; il peut différer du facteur théorique maximal des seuls stages à deux tâches.

Le gain principal apparaît dès ce passage de un à deux workers : le temps diminue de 33,70 %. Les principales tâches peuvent alors être exécutées par deux, ce qui est cohérent avec le découpage fixé à deux partitions.

**Au-delà de deux workers.** Les temps déjà observés vont de 87,83 à 101,89 s. Cette plage doit être lue comme une variation entre essais individuels. Un point isolé plus rapide avec davantage de workers ne prouve pas une augmentation du parallélisme du RDD à deux partitions.

**Minimum ponctuel et choix pratique.** Le minimum numérique est 87,83 s avec 10 workers, contre 89,56 s avec deux workers. L'écart n'est que de 1,73 s, soit 1,93 %. Ce faible écart sur un seul essai ne démontre pas qu'il faut utiliser 10 workers pour un RDD à deux partitions. Deux workers constituent un choix cohérent avec le parallélisme disponible et une durée proche du meilleur point mesuré.

À dix-sept workers, le temps est de 90,02 s : il est supérieur de 0,52 % à celui de deux workers. Le pic à huit workers atteint 101,89 s. Les fluctuations au-delà de deux workers sont donc visibles, mais aucune diminution régulière de la durée n'accompagne l'augmentation du nombre de workers.

**Conclusion pour le rapport.** Avec deux partitions, le passage de un à deux
workers apporte un gain net. Au-delà, les temps fluctuent autour d'un plateau,
sans amélioration systématique. Le minimum à dix workers est une observation
ponctuelle dont le faible avantage sur deux workers demande des répétitions
pour établir une différence fiable. Cette expérience montre concrètement que
les capacités de calcul supplémentaires doivent être accompagnées de tâches
disponibles pour produire un bénéfice parallèle.

## 6. Qualité de classification et cohérence des calculs

Les 64 essais chronométrés disponibles ont une accuracy comprise entre
92,4635 % et 92,4635 %. Ils utilisent tous les
mêmes paramètres d'apprentissage. À 92,4635 %, cela correspond à
924 635 prédictions correctes et 75 365 incorrectes sur un million d'exemples.

Le coût final est d'environ 0,220522. Son étendue
entre essais vaut seulement 1.27e-13. L'ordre d'addition des
valeurs flottantes peut changer avec le découpage parallèle ; des différences
numériques de cette amplitude sont compatibles avec cet effet d'arrondi.

Le maintien du coût et de l'accuracy est un contrôle de cohérence : changer le
parallélisme ou le placement du cache modifie surtout le temps observé dans ces
essais. Ces deux indicateurs ne prouvent pas à eux seuls que toutes les
prédictions individuelles et tous les poids sont strictement identiques.

Cette accuracy est mesurée sur les données utilisées pour l'entraînement.
Elle ne constitue pas une performance de validation. Sans précision, rappel,
matrice de confusion et distribution des classes, elle ne suffit pas non plus
à caractériser les types d'erreurs ou la qualité de détection des botnets.
L'évaluation de généralisation relève du notebook de validation croisée.

## 7. Ce que les résultats permettent d'affirmer dans le rapport

1. Sur dix mises à jour, le learning rate 1,5 réduit le coût plus efficacement
   que les autres valeurs testées ; la convergence complète n'est pas démontrée.
2. Une régularisation forte modifie l'objectif et son plateau. Les courbes seules
   ne départagent pas les modèles en généralisation.
3. Le calcul parallèle réduit globalement la durée sans cache. Le minimum
   mesuré est 16/16 à 40,51 s, pour un speed-up de
   3,19, avec de fortes irrégularités entre points.
4. Réutiliser les données normalisées évite du travail répété et donne des
   temps faibles dans la comparaison des placements. L'avantage des deux caches
   sur le seul cache normalisé n'est pas établi de façon robuste.
5. Avec les deux caches retenus automatiquement, le minimum du balayage est
   9/9 à 27,89 s. Le cache aide sur 16 points, mais le point à 16/16
   est plus lent que sa référence sans cache et demande une vérification.
6. Le nombre de partitions limite les tâches simultanées disponibles. Ajouter
   des workers et ajouter des partitions répondent à deux questions différentes.
   À quatre workers, le minimum mesuré est de 65,54 s avec cinq partitions.
7. Avec deux partitions, passer de un à deux workers réduit le temps de 135,07 s
   à 89,56 s, soit environ 33,70 %. Ajouter encore des workers ne produit pas
   d'amélioration régulière. Le minimum ponctuel à dix workers est de 87,83 s,
   seulement 1,93 % sous le temps obtenu avec deux workers.

Pour consolider un optimum ou justifier un deuxième cache pour le rendu final,
des répétitions seraient utiles sur les cas proches ou incohérents : 14/14 et 16/16 sans
cache ; `normalized` et `parsed+normalized` à 16/16 ; le point 16/16 avec les
deux caches ; deux et dix workers avec deux partitions. Des répétitions de toute la campagne seraient préférables si le
temps le permet. Présenter médianes et dispersion avec la même politique de
mesure, et garder les points atypiques visibles.

Les cinq expériences sont complètes et le notebook sauvegardé contient leurs
sorties ainsi que la validation finale des 64 essais. La préparation du rendu
consiste maintenant à intégrer les figures et l'analyse au PDF demandé, en
conservant les limites liées à l'unique répétition par configuration. Ce
Markdown interprète la campagne complète sans modifier ses mesures.

## 8. Sources et traçabilité

- [Notebook des expériences](../notebooks/archive/experiments.ipynb) : fonctions, paramètres,
  chronomètre, placement des caches et sorties d'exécution.
- [Métadonnées de la campagne](../results/experiments/20261201T175212_424261Z/environment.json).
- [Coûts de l'expérience 1](../results/experiments/20261201T175212_424261Z/exp1_costs.csv).
- [Mesures brutes de toutes les expériences](../results/experiments/20261201T175212_424261Z/timings.csv).
- [Synthèse sans cache](../results/experiments/20261201T175212_424261Z/exp2_no_cache_summary.csv).
- [Synthèse des stratégies de cache](../results/experiments/20261201T175212_424261Z/exp3_cache_strategies_summary.csv).
- [Synthèse du balayage avec cache](../results/experiments/20261201T175212_424261Z/exp3_cached_sweep_summary.csv).
- [Comparaison cache / sans cache](../results/experiments/20261201T175212_424261Z/exp3c_comparison.csv).
- [Synthèse des partitions à quatre workers](../results/experiments/20261201T175212_424261Z/exp4_partitions_summary.csv).
- [Synthèse des workers à deux partitions](../results/experiments/20261201T175212_424261Z/exp5_workers_summary.csv).
- [Configuration sélectionnée par le notebook](../results/experiments/20261201T175212_424261Z/selected_configuration.json).
- [Guide officiel Spark 3.5.5 : RDD, parallélisme et persistance](https://downloads.apache.org/spark/docs/3.5.5/rdd-programming-guide.html).

Identifiant SHA-256 du dataset : `ce2b55421159d40902e15cee46929004df45062ee8f4ad972d20d7a2e61589d1`.

Les tableaux sont calculés à partir des CSV de cette seule campagne. Les essais
techniques sur 128 lignes synthétiques, rangés dans `.ipynb_checkpoints`, ne sont
pas utilisés dans cette interprétation.
