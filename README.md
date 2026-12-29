# TerraVue

**TerraVue** is an AI-powered territorial analysis assistant designed to classify satellite imagery into **10 land-use categories** (EuroSAT), detect land-use transitions between two dates, and produce **explainable, uncertainty-aware outputs** backed by Grad-CAM visual attributions.

> **Current Phase:** Validation externe Maroc, relecture RAG, pilote T1/T2 et intégration de l'application.

---

## Project Structure

```text
TerraVue/
├── data/
│   ├── raw/                 # Untouched raw datasets (e.g., EuroSAT RGB)
│   ├── processed/           # Preprocessed splits, tiles, and artifacts
│   └── external/            # External reference layers or geospatial metadata
├── notebooks/               # Exploratory data analysis & prototyping notebooks
│   └── 01_dataset_exploration.ipynb
├── src/
│   ├── config.py            # Centralized typed configuration (.env-aware)
│   ├── logging_config.py    # Console + rotating file logging
│   ├── vision/              # Satellite vision architecture
│   │   ├── config.py        # EuroSAT dataset, split & normalization settings
│   │   ├── dataset.py       # EuroSAT loading, stratified splits & DataLoaders
│   │   ├── check_eurosat.py # Full dataset exploration & integrity validator
│   │   ├── scratch_cnn.py   # 4-stage CNN built from scratch
│   │   ├── resnet18.py      # ResNet18 transfer learning wrapper & model factory
│   │   ├── explainability.py# Grad-CAM saliency maps & RGB overlay utility
│   │   ├── inference.py     # Top-3 predictions, confidence & uncertainty flags
│   │   ├── metrics.py       # F1 Macro, per-class F1 & confusion matrix
│   │   └── change_detection.py # Bitemporal land-use transition comparison
│   ├── nlp/                 # Extraction F5 locale et adaptateur LoRA
│   ├── rag/                 # Index, recherche et interface documentaire
│   ├── agent/               # Routage, mémoire, garde-fous et journal des outils
│   ├── geospatial/          # Placeholder: GeoTIFF / CRS & spatial alignment
│   └── reports/             # Placeholder: Explainable report generation
├── scripts/
│   └── verify_env.py        # Python, PyTorch, CUDA & RTX GPU verification
├── models/                  # Saved checkpoints (ignored by Git)
├── tests/                   # Pytest unit & structure test suite
├── docs/                    # Architecture and technical documentation
├── requirements.txt         # Pinned compatible dependencies (CUDA 12.8 wheels)
├── pyproject.toml           # Project metadata & Pytest configuration
├── .env.example             # Environment variable template
├── .gitignore               # Git ignore rules for data, weights, venv & logs
└── README.md
```

---

## Hardware & Environment Compatibility

- **OS:** Windows 10 / 11 (PowerShell)
- **Python:** 3.12 (64-bit)
- **GPU Target:** NVIDIA GeForce RTX 4060 (8GB VRAM) with CUDA 12.8 drivers
- **PyTorch:** CUDA 12.8 GPU-enabled wheels (`https://download.pytorch.org/whl/cu128`)

---

## Quickstart (Windows PowerShell)

### 1. Clone the repository & navigate into the workspace
```powershell
git clone https://github.com/adnane-workspace/TerraVue.git
cd TerraVue
```

### 2. Create and activate the virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> If PowerShell blocks script execution, run once for the current user:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 3. Upgrade `pip` and install dependencies (including GPU PyTorch)
```powershell
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 4. Create your local environment configuration
```powershell
Copy-Item .env.example .env
```

### 5. Verify Python, PyTorch, and NVIDIA GPU (CUDA)
```powershell
python scripts\verify_env.py
```

### 6. Run the Pytest validation suite
```powershell
pytest
```

---

## EuroSAT RGB Dataset & PyTorch Data Pipeline

### Dataset Description
**EuroSAT RGB** is a benchmark land-use and land-cover classification dataset derived from **Sentinel-2** satellite imagery. It contains **27,000** labeled `64×64` RGB patches spanning **10 land-use categories**:
`AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, and `SeaLake`.

### Dataset Structure
The dataset is stored under `data/raw/eurosat/` in the native `torchvision.datasets.EuroSAT` layout (ignored by Git; original images are never modified):

```text
data/raw/eurosat/
└── eurosat/
    └── 2750/
        ├── AnnualCrop/
        ├── Forest/
        ├── HerbaceousVegetation/
        ├── Highway/
        ├── Industrial/
        ├── Pasture/
        ├── PermanentCrop/
        ├── Residential/
        ├── River/
        └── SeaLake/
```

### Download / Local Setup
If the dataset is not yet present locally, run:
```powershell
python -c "from src.vision.dataset import download_eurosat; download_eurosat()"
```
The helper checks whether all 10 class directories already exist locally before downloading, preventing duplicate downloads. Alternatively, extract `EuroSAT.zip` into `data/raw/eurosat/eurosat/`.

### Run Dataset Exploration & Integrity Validation
```powershell
python -m src.vision.check_eurosat
```
To explore visually (sample images, class distribution bar chart, 10-class grid, and balance analysis), open [notebooks/01_dataset_exploration.ipynb](notebooks/01_dataset_exploration.ipynb) using the `.venv` Python kernel.

### Use the Stratified PyTorch DataLoaders
Splits are stratified (**70% train / 15% validation / 15% test**, `seed=42`) with training augmentations isolated strictly to the training split (zero data leakage):

```python
from src.vision.config import get_eurosat_config
from src.vision.dataset import create_eurosat_dataloaders

if __name__ == "__main__":
    cfg = get_eurosat_config()  # dataset_dir, batch_size=32, num_workers=4, seed=42
    loaders = create_eurosat_dataloaders(config=cfg, download=False)

    images, labels = next(iter(loaders["train"]))
    print(images.shape, labels.shape)  # torch.Size([32, 3, 64, 64]) torch.Size([32])
```

### Run All Tests
```powershell
pytest
```

---

## Vision Module Capabilities (Foundation)

- **10 EuroSAT Land-Use Categories:** `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`.
- **Dual Model Architecture:**
  - `ScratchCNN`: Lightweight 4-stage CNN baseline tailored for 64x64 RGB satellite tiles.
  - `EuroSATResNet18`: ResNet18 transfer learning wrapper with stage-wise freeze/unfreeze controls.
- **Explainability (`GradCAM`):** Hook-managed class activation maps with automatic cleanup to protect 8GB VRAM.
- **Decision Support (`VisionPredictor`):** Returns **Top-3 predictions**, calibrated **confidence scores**, and multi-signal **uncertainty detection** (confidence threshold, Shannon entropy, and top-2 margin).
- **Evaluation (`metrics.py`):** **F1 Macro** as primary metric alongside per-class F1, accuracy, and confusion matrix.

---

## Development Roadmap

1. **Foundation (Completed):** Modular project layout, GPU environment, centralized config/logging, vision architecture interfaces, and unit tests.
2. **Data Pipeline (Completed):** EuroSAT RGB acquisition in `data/raw/eurosat/`, full integrity validation (`check_eurosat.py`), exploration notebook (`01_dataset_exploration.ipynb`), stratified 70/15/15 PyTorch DataLoaders, and Pytest verification.
3. **Model Training & Benchmarking (Completed on EuroSAT):** CNN and ResNet18 selected on validation and evaluated on the same test with F1 Macro, confusion matrices and Grad-CAM.
4. **Geospatial & Bitemporal Change Detection (Pilot):** Six real two-date Sentinel-2 tiles compared; four contiguous zones and surface estimates remain.
5. **NLP, RAG, Agent & Reports (In progress):** Document search, NVIDIA RAG, local 1.5B LoRA extraction integrated into the assistant, local development scenarios and interim PDF; independent human evaluation remains.

## Reproduire le premier entraînement

Depuis la racine du dépôt, avec l'environnement Python activé et EuroSAT RGB installé localement, lancer les commandes suivantes.

```powershell
python -m scripts.audit_eurosat
python -m src.vision.train_scratch --epochs 2 --output models/scratch_run_01
```

Le contrôle compare les pixels RGB décodés et exporte dans `data/processed/eurosat_split.csv` le chemin relatif, la classe, le sous-ensemble et l'empreinte de chaque tuile. Le découpage stratifié utilise la graine 42. Les JPEG locaux sont distribués par classe, sans fichier de coordonnées associé.

Le premier entraînement utilise AdamW, un taux de 0,001 et des lots de 64. Chaque exécution écrit son historique et les poids de la meilleure époque selon le F1 macro de validation dans un nouveau dossier. Les métriques finales sur le test sont réservées au modèle sélectionné.

## Interface de recherche documentaire

Lancer le serveur local depuis la racine du dépôt, avec les dépendances installées.

```powershell
python -m src.rag.search build --ocr
python -m src.rag.web
```

Ouvrir ensuite `http://127.0.0.1:8765` et choisir « Documents RAG ». La recherche affiche jusqu'à cinq passages avec le document, l'organisme, la date, la page et le lien source. L'extrait mis en avant doit être vérifié dans la source avant de servir de réponse. L'interface affiche « Information non trouvée dans le corpus » si aucun passage ne dépasse le seuil actuel. Deux PDF sont indexés par OCR, dont un texte juridique en arabe. Les passages OCR demandent une vérification visuelle. Le rappel@5 du jeu de développement est de 18/40 après réglage lexical ; les 40 références nécessitent une relecture indépendante et le test final doit utiliser de nouvelles questions.

Le bouton « Réponse NVIDIA » utilise [`nvidia/nemotron-3.5-lightning-30b-a3b`](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/apireference) via l'API NVIDIA. Copier `.env.example` vers `.env`, puis renseigner `NVIDIA_API_KEY` dans ce fichier local ignoré par Git. Relancer le serveur TerraVue. Le nom du modèle peut être changé via `TERRAVUE_NVIDIA_MODEL`. La question, les extraits et les métadonnées des trois premiers passages sont envoyés à NVIDIA. La clé reste côté serveur. La réponse est provisoire : le serveur ajoute les références des passages consultés, mais cela ne prouve pas que chaque phrase est fidèle aux sources. Un appel réel a été effectué ; voir `docs/rag_evaluation_initiale.md` pour son résultat et sa limite.

Pour relire les références manquées, ouvrir `data/rag_reference_review.csv`. Le script `python -m scripts.prepare_rag_reference_review` reconstruit cette grille à partir des PDF et refuse d'écraser une relecture humaine déjà commencée.

La préanalyse des 24 références est dans `data/rag_reference_assistant_triage.csv`. Après vérification humaine des pages proposées, `python -m scripts.finalize_rag_reference_triage` prépare une copie du jeu de développement avec ces corrections, en conservant l'original.

Les 20 réponses générées pour la double relecture sont dans `data/rag_nvidia_review.csv`. Après deux avis `oui` ou `non` indépendants pour chaque ligne, lancer `python -m scripts.evaluate_rag review --review-file data/rag_nvidia_review.csv`. Aucun taux de fidélité n'est annoncé avant cette étape.

## Analyse entre deux dates

Le flux Sentinel-2 T1/T2 prépare deux composites RGB et masques SCL sur une même emprise, vérifie leur qualité et compare les prédictions ResNet18 avec Top-3 et Grad-CAM. Un pilote fixé à l'avance couvre maintenant six secteurs marocains : une transition de classes candidate à MA003 et cinq paires sans transition de classes prédite. F4 signale les 12 images ; la vérification visuelle indépendante reste à faire. Un agrégateur local vérifie l'adjacence de plusieurs tuiles et donne des surfaces de classes prédites avec des bornes liées au signalement F4, sans prétendre mesurer le changement réel. La note F15 provisoire peut être générée à partir d'une zone vérifiée ; F16 enregistre séparément les corrections déclarées dans l'interface. Les quatre zones contiguës restent à constituer. Voir [`docs/analyse_bitemporelle.md`](docs/analyse_bitemporelle.md) pour la commande, les résultats et les limites d'interprétation.

## Assistant et rapport intermédiaire

L'onglet « Assistant » utilise l'extracteur LoRA local F5 quand les poids et CUDA sont disponibles, puis valide ses quatre champs. Un repli déterministe prend le relais si l'extraction échoue. Les demandes explicites de documentation et de reconnaissance de l'occupation sont protégées contre une mauvaise orientation du modèle. L'assistant garde la mémoire de session, journalise au plus six outils, demande les précisions manquantes et refuse les demandes de surveillance ou de conclusion juridique. Il consulte les documents et les six analyses T1/T2 existantes, sans inventer de surfaces. Les scénarios locaux de développement ne remplacent pas l'évaluation indépendante demandée par le cahier. Voir [`docs/agent_premier_jalon.md`](docs/agent_premier_jalon.md) et [`docs/suivi_cahier_des_charges.md`](docs/suivi_cahier_des_charges.md).

Pour F5, `python -m scripts.prepare_extraction_dataset` prépare 300 demandes synthétiques d'entraînement et 50 de validation, ainsi qu'une grille vierge pour les 50 demandes de test à rédiger et annoter par les membres. L'extracteur déterministe obtient 21/50 extractions exactes sur cette validation. Un modèle ouvert Qwen2.5‑1.5B‑Instruct a été adapté localement par LoRA ; la meilleure époque est sélectionnée par perte de validation. Sur les mêmes 50 demandes synthétiques, la comparaison passe de 32/50 extractions exactes en few-shot à 46/50 avec LoRA, mais le F1 macro de l'objectif baisse de 0,949 à 0,919. Les fichiers, commandes et limites sont décrits dans [`docs/extraction_f5.md`](docs/extraction_f5.md) et les mesures sont affichées dans l'onglet « Assistant ». Le test manuel demandé par le cahier reste à réaliser.

`python -m scripts.generate_progress_report` régénère [`results/rapport_intermediaire_terravue.pdf`](results/rapport_intermediaire_terravue.pdf) à partir des résultats présents. Ce PDF est un brouillon de progression ; le rapport final de 15 à 20 pages attend les annotations, les quatre zones, les mesures de l'agent et les contributions des membres.
