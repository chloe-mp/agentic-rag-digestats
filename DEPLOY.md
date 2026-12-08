**Déploiement Cloud Run — RAG Digestats**

*Architecture : Hybrid RAG — BGE-M3 dense + sparse, BM25, RRF fusion, CrossEncoder reranking, LangGraph*

---

> Le déploiement est automatique : un push sur `main` lance les tests, construit l'image, déploie l'API sur Cloud Run puis la page sur Firebase Hosting (`.github/workflows/deploy.yml`, 14 à 20 min). Les étapes 1 à 4 ne servent qu'à la première installation.

## Prérequis

- Compte GCP avec facturation activée
- CLI `gcloud` et `firebase` installées et authentifiées
- Un dépôt GitHub avec le secret `GCP_CREDENTIALS` (étape 4)

L'image contient le code et les modèles (BGE-M3 et les rerankers). L'index est dans Qdrant Cloud ; les PDF (`docs/`) restent en local.

---

## Variables d'environnement requises

Les clés sont dans Secret Manager ; `service.yaml` les relie aux variables.

| Variable | Secret | Description |
|---|---|---|
| `GOOGLE_API_KEY` | `google-api-key` | Clé API Gemini de production (pas celle des évals) |
| `TAVILY_API_KEY` | `tavily-api-key` | Recherche web |
| `QDRANT_URL` | `qdrant-url` | URL du cluster Qdrant Cloud |
| `QDRANT_API_KEY` | `qdrant-api-key` | Clé Qdrant Cloud |
| `APP_PASSWORD` | `app-password` | Mot de passe du chatbot |
| `LANGFUSE_PUBLIC_KEY` | `langfuse-public-key` | Tracing Langfuse |
| `LANGFUSE_SECRET_KEY` | `langfuse-secret-key` | Tracing Langfuse |

Réglages en clair dans `service.yaml` : `QDRANT_COLLECTION`, `RERANKER_MODEL`, `RERANK_CANDIDATES`, `LANGFUSE_HOST`. `GENERATION_MODEL` est facultatif (défaut : `gemini-3.5-flash`).

---

## Étapes de déploiement

### 0. Construire l'index Qdrant

L'index vit dans Qdrant Cloud, dans une collection nommée ; l'app lit celle de
`QDRANT_COLLECTION` (service.yaml). Une nouvelle version du corpus s'indexe
toujours dans une **nouvelle** collection, à côté de la production :

```bash
python build_chunks.py                      # PDF → chunks.jsonl (vision Gemini pour les tableaux)
./hf_job.sh index <nouvelle_collection>     # embeddings BGE-M3 sur GPU loué (HF Jobs)
./hf_job.sh retrieval <nouvelle_collection> # hit rate@5 et MRR, sans LLM
./hf_job.sh eval  <nouvelle_collection>     # éval RAGAS (clé dédiée dans .env.eval.local)
```

Puis basculer en changeant `QDRANT_COLLECTION` dans `service.yaml`. Retour
arrière : remettre l'ancien nom (l'ancienne collection n'est jamais supprimée).

---

### 1. Créer le projet GCP

```bash
gcloud projects create rag-digestats --name="RAG Digestats"
gcloud config set project rag-digestats
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com firebasehosting.googleapis.com
```

### 2. Créer le dépôt Artifact Registry

```bash
gcloud artifacts repositories create rag-repo \
    --repository-format=docker \
    --location=europe-west1 \
    --description="Images Docker RAG Digestats"
```

### 3. Créer les secrets et le compte de service de l'app

Pour chaque secret du tableau ci-dessus (la valeur est saisie sans s'afficher) :

```bash
read -rs VALEUR && printf %s "$VALEUR" | gcloud secrets create google-api-key --data-file=- ; unset VALEUR
```

Le service tourne avec le compte `agentic-rag-runtime`, qui doit pouvoir lire ces secrets :

```bash
gcloud iam service-accounts create agentic-rag-runtime
```

```bash
gcloud secrets add-iam-policy-binding google-api-key \
    --member="serviceAccount:agentic-rag-runtime@rag-digestats.iam.gserviceaccount.com" \
    --role="roles/secretmanager.secretAccessor"
```

### 4. Déployer

La CI utilise le compte `agentic-rag-deployer`, dont la clé JSON est dans le secret GitHub `GCP_CREDENTIALS`. Il doit pouvoir pousser l'image, déployer sur Cloud Run en utilisant le compte `agentic-rag-runtime`, et publier sur Firebase (rôle Firebase Hosting Admin).

```bash
git push origin main
```

La configuration Cloud Run (2 CPU, 8 Gi, `minScale: 0`, `maxScale: 1`, délai de 600 s) est dans `service.yaml` : c'est ce fichier qu'il faut modifier, car la CI l'applique en entier à chaque déploiement.

### 5. Accéder au chatbot

- Page : https://rag-digestats.web.app (Firebase Hosting, protégée par `APP_PASSWORD`)
- API : `/api/chat` et `/api/health` sur l'URL Cloud Run du service

La page appelle l'API Cloud Run directement (`API_URL` dans `static/index.html`), car les rewrites Firebase coupent à 60 s. Les origines autorisées (CORS) sont dans `app.py`.

---

## Mise à jour des documents

Quand ton client a de nouveaux PDFs réglementaires :

1. Ajoute-les dans le dossier `docs/` et référence-les dans `DOCS` (build_chunks.py)
2. Réindexe dans une nouvelle collection et évalue (voir étape 0)
3. Change `QDRANT_COLLECTION` dans `service.yaml`, puis pousse sur `main`

---

## Sécurité

Le chatbot est protégé par un mot de passe (`APP_PASSWORD`). Le service Cloud Run doit rester accessible publiquement : la page l'appelle depuis le navigateur, sans compte Google.

---

## Coûts

À lire dans la facturation GCP, par SKU. Les postes à surveiller :

- **Cloud Run** : rien au repos (`minScale: 0`), facturé pendant les requêtes ;
- **Artifact Registry** : environ 5 Go par image, d'où la règle de nettoyage qui garde les 5 versions les plus récentes ;
- **Gemini** : les évals coûtent bien plus que l'usage normal, d'où leur clé séparée.
