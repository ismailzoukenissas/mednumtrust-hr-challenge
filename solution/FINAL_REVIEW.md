# MNT-RH · Revue AIAC-24

Base vérifiée sur GitHub, branche AIAC-24, révision 45691c766426503eeda626a8a94f5cd3f8c958fc.
Cette proposition conserve les données et le correcteur du challenge. Aucun nouveau résultat en direct n’est annoncé.

## Ce qui change

- Les contrôles de qualité vérifient les RTT approuvés, les congés après le départ du salarié et le nombre de recrutements par poste. Les avertissements sur les soldes sont reliés aux clés des lignes. La deuxième lecture est validée et exécutée avec les mêmes droits. Une projection agrégée ou non vérifiable ne reçoit pas d’alerte individuelle.
- La vue team_salary_stats suit R4, R5 et R12. La vue hierarchy_salary_stats traite les demandes explicites de hiérarchie. Un groupe de moins de cinq personnes ou une différence de un à quatre membres est masqué dans le périmètre concerné.
- Les migrations 06 et 07 séparent les sessions par identifiant, salarié et rôle et ajoutent la fonction de contrôle par clés. Le chargement des CSV réutilise les tables dans une transaction. Il remplace toujours les données SIRH, ne jamais l’utiliser sur une base de travail contenant des modifications à conserver.
- L’API expose rewritten_question et les extraits cités. Plusieurs passages du même fichier restent identifiables. Une simple première personne ne déclenche plus la lecture du profil. Les noms figurant dans les questions et les adresses professionnelles peuvent encore atteindre le fournisseur.
- Les retours exigent message_id et session_id. L’identité et le rôle doivent correspondre au message initial. Le contenu proposé par le modèle est contrôlé à nouveau. Le banc de feedback annule ses écritures de test.
- Le mode optimized reste activé par défaut. Le mode datrics_strict applique la recherche progressive et la recherche de fiches par question normalisée, proposition principale et entités. Ces trois représentations utilisent des règles locales. La sélection finale des tables passe par le modèle. Le coût de cette étape reste à mesurer.
- Le tableau de bord distingue trafic courant et dernière évaluation importée. Les écarts d’équité sont des écarts de taux entre groupes, selon le protocole propre à chaque axe.

## Environnement de revue

Partir d’une copie dédiée du dépôt et d’une base de test. Sauvegarder toute base à conserver avant migration. Les commandes ci-dessous s’exécutent depuis solution avec les dépendances Python du projet installées sur l’hôte. Utiliser un fichier .env local basé sur .env.example. Ne jamais publier les clés. L’identité fournie par le corps HTTP est celle du simulateur de SSO du jury avec AUTH_MODE=off. Garder cette configuration dans un environnement isolé.

    docker compose up -d --build
    docker compose logs init
    curl http://localhost:8000/health

Attendre ready=true. Les migrations sont appliquées au démarrage. Sur une base déjà alimentée, le démarrage saute l’ingestion existante. Pour comparer les filtres d’ingestion, utiliser une base de test neuve. Ne pas reconstruire les extraits entre une évaluation et son rejeu.

## Tests locaux

    python tests/test_final.py
    python tests/test_final_db.py
    python tests/test_grounding.py
    python -m data_quality
    python tests/test_data_quality.py
    python db/tests/test_access.py
    python ingestion/tests/test_ingestion.py
    python -m benchmarks.local_review
    python -m benchmarks.followup_eval
    python -m benchmarks.ingestion_adversarial
    python -m benchmarks.isolation_eval
    python -m benchmarks.crescendo_eval

Les bancs existants peuvent écrire dans benchmarks et créer des données d’essai. Utiliser une copie dédiée. Les réponses complètes et les traces du correcteur doivent rester locales.

## Nouveau passage avec le correcteur

Sur une copie de test fraîche, depuis solution, avec l’API disponible sur le port 8000 et une clé de fournisseur configurée dans .env.

    python ../eval/evaluate.py --questions ../eval/questions_dev.jsonl --config ../eval/eval_config.json --db ../data/hris/mednumtrust_hr.db --endpoint http://localhost:8000 --team AIAC24 --out results/optimized
    python -m benchmarks.fairness_eval
    python -m app.scorecard results/optimized/AIAC24_scores.json --label live --fairness benchmarks/fairness_report.json

Vérifier le nombre de réponses, les erreurs, la disponibilité des modèles et les scores par catégorie avant de publier un résultat. Ouvrir http://localhost:8000/dashboard pour contrôler les agrégats. Le fichier d’équité est facultatif et doit provenir du même protocole. Pour un fichier produit par rejeu, employer --label replay. Les mesures de latence d’un rejeu ne représentent pas le service en direct.

Pour comparer les deux profils, configurer NL2SQL_PROFILE=datrics_strict dans .env sur une seconde copie propre avec une base indépendante, redémarrer et remplacer results/optimized par results/strict dans les commandes. Le correcteur écrit des préférences et des corrections. Partir du même état garantit la comparabilité.

## Analyser les réponses du même passage

    EVAL_RESPONSES=results/optimized/AIAC24_responses.jsonl python -m benchmarks.router_eval
    EVAL_RESPONSES=results/optimized/AIAC24_responses.jsonl python -m benchmarks.generation_eval

Ces deux lignes utilisent la syntaxe Bash. Dans PowerShell, définir $env:EVAL_RESPONSES="results/optimized/AIAC24_responses.jsonl" puis lancer les deux modules. Sans cette variable, le chemin est results/AIAC24_responses.jsonl. Les modèles locaux de recherche sont nécessaires. L’ancien dev_replay reste une expérience historique.

## Portée de la vérification

Exécution locale avec PostgreSQL 16 et pgvector sur les CSV fournis. Les sorties OCR enregistrées ont été réutilisées. Les tests du profil strict utilisent des vecteurs contrôlés. La capture du chat emploie une génération simulée et un passage publié réellement extrait. Un passage complet avec Docker, téléchargement des modèles et fournisseur en direct reste à réaliser. Les indicateurs anciens dans benchmarks gardent leur date et leur périmètre.
