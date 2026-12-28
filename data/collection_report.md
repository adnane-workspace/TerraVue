# Rapport de Collecte Documentaire RAG — TerraVue

- **Date de collecte et de validation :** 2026-12-27
- **Inventaire machine :** `data/inventory.csv`
- **Scripts d'automatisation :** `scripts/download_documents.py` et `scripts/validate_documents.py`
- **Statut global de validation (`validate_documents.py`) :** **PASSED** (`0` erreur, `0` doublon, `0` fichier orphelin)

---

## 1. Synthèse chiffrée

| Indicateur | Valeur réelle vérifiée |
| :--- | :---: |
| **Documents officiels téléchargés et validés** | **30** *(objectif minimum : 20)* |
| **Documents directement exploitables (texte natif PyMuPDF)** | **28** *(≥ 6 par organisme)* |
| **Documents PDF scannés nécessitant un OCR (`needs_ocr`)** | **2** (`URB-005`, `URB-006`) |
| **Nombre total de pages** | **2 327 pages** |
| **Volume total sur disque** | **191,78 Mo** |
| **Doublons détectés (SHA-256)** | **0** |
| **Erreurs de téléchargement / PDF corrompus** | **0** |
| **Métadonnées manquantes ou `unknown`** | **0** |

---

## 2. Répartition par organisme / source

| Catégorie | Organisme principal | Nb documents | Texte natif | OCR requis | Pages | Volume |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `copernicus/` | ESA / Copernicus / EEA | **8** | 8 | 0 | 940 | 38,62 Mo |
| `hcp/` | Haut-Commissariat au Plan (HCP Maroc) | **6** | 6 | 0 | 673 | 28,44 Mo |
| `fao/` | FAO (Nations Unies) | **8** | 8 | 0 | 505 | 32,76 Mo |
| `urbanisme/` | MATNUHPV / Royaume du Maroc / AUC | **8** | 6 | 2 | 209 | 91,96 Mo |
| **Total** | **4 familles officielles** | **30** | **28** | **2** | **2 327** | **191,78 Mo** |

---

## 3. Répartition par langue

- **Français (`fr`) :** **17 documents** (56,7 % — ensemble des documents HCP Maroc, Urbanisme marocain, et 3 documents FAO en français).
- **Anglais (`en`) :** **13 documents** (43,3 % — documentation technique Copernicus/ESA et guides méthodologiques FAO/FAOSTAT).

---

## 4. Couverture des 10 thématiques obligatoires

| Thématique obligatoire | Documents couvrant le sujet |
| :--- | :--- |
| Télédétection et images Sentinel-2 | `COP-001`, `COP-002`, `COP-003`, `COP-006`, `FAO-008` |
| Classification de l'occupation du sol | `COP-002`, `COP-006`, `COP-007`, `COP-008`, `FAO-001`, `FAO-003`, `FAO-004`, `FAO-006` |
| Résolution spatiale | `COP-001`, `COP-003`, `COP-006` |
| Couverture nuageuse | `COP-004`, `COP-005` |
| Détection des changements entre deux dates | `COP-008`, `FAO-002`, `FAO-003`, `FAO-005`, `FAO-008` |
| Calcul des surfaces et incertitudes | `FAO-002`, `FAO-003`, `FAO-004`, `FAO-008`, `COP-007`, `COP-008` |
| Urbanisation au Maroc | `HCP-001`, `HCP-002`, `HCP-003`, `HCP-004`, `HCP-005`, `HCP-006`, `URB-001`, `URB-002`, `URB-004` |
| Agriculture et forêts | `FAO-005`, `FAO-006`, `FAO-007`, `FAO-008`, `HCP-001`, `HCP-003` |
| Aménagement du territoire | `URB-001`, `URB-002`, `URB-003`, `URB-004`, `URB-005`, `URB-006`, `URB-007`, `URB-008`, `HCP-001` à `HCP-005` |
| Limites de l'interprétation des images satellites | `COP-004`, `COP-005`, `COP-007`, `FAO-002` |

---

## 5. Liste complète des 30 documents collectés

### Copernicus & ESA (`data/documents/copernicus/`)

| ID | Titre | Date | Langue | Pages | Statut | Source officielle |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `COP-001` | Sentinel-2 User Handbook (Issue 1, Rev 2) | 2015-07-24 | `en` | 64 | `validated` | `sentiwiki.copernicus.eu` / `sentinels.copernicus.eu` |
| `COP-002` | Sentinel-2: ESA's Optical High-Resolution Mission (SP-1322/2) | 2012-03 | `en` | 80 | `validated` | `sentiwiki.copernicus.eu/web/s2-documents` |
| `COP-003` | Sentinel-2 Products Specification Document (PSD v15.2) | 2024 | `en` | 488 | `validated` | `sentiwiki.copernicus.eu/web/s2-documents` |
| `COP-004` | Sentinel-2 Level-2A Algorithm Theoretical Basis Document (ATBD v2.10) | 2021 | `en` | 78 | `validated` | `sentiwiki.copernicus.eu/web/s2-documents` |
| `COP-005` | Sentinel-2 MSI Level-2A Data Quality Report (Issue 102, Oct. 2026) | 2026-10 | `en` | 43 | `validated` | `sentiwiki.copernicus.eu/web/s2-documents` |
| `COP-006` | ESA WorldCover 2021 Product User Manual (v2.0) | 2022-10 | `en` | 27 | `validated` | `esa-worldcover.org` |
| `COP-007` | ESA WorldCover 2021 Product Validation Report (v2.0) | 2022-10 | `en` | 31 | `validated` | `esa-worldcover.org` |
| `COP-008` | CORINE Land Cover Product User Manual (CLMS) | 2021 | `en` | 129 | `validated` | `land.copernicus.eu` |

### HCP Maroc (`data/documents/hcp/`)

| ID | Titre | Date | Langue | Pages | Statut | Source officielle |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `HCP-001` | Monographie de la région Fès-Meknès 2020 | 2020 | `fr` | 121 | `validated` | `hcp.ma/region-fes` |
| `HCP-002` | Monographie de la préfecture de Fès 2021 | 2021 | `fr` | 88 | `validated` | `hcp.ma/region-fes` |
| `HCP-003` | Monographie de la préfecture de Meknès 2021 | 2021 | `fr` | 117 | `validated` | `hcp.ma/region-fes` |
| `HCP-004` | Rapport Régional Fès-Meknès sur les Résultats du RGPH 2024 | 2025 | `fr` | 81 | `validated` | `hcp.ma/region-fes` |
| `HCP-005` | Rapport Projections de la population du Maroc 2024-2060 (urbain/rural) | 2025 | `fr` | 58 | `validated` | `hcp.ma/downloads` |
| `HCP-006` | Caractéristiques démographiques et socio-économiques du Maroc (RGPH 2024) | 2025 | `fr` | 208 | `validated` | `hcp.ma/downloads` |

### FAO (`data/documents/fao/`)

| ID | Titre | Date | Langue | Pages | Statut | Source officielle |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `FAO-001` | Land Cover Classification System (LCCS): Classification concepts (v3) | 2016 | `en` | 40 | `validated` | `openknowledge.fao.org` / `fao.org/3` |
| `FAO-002` | Map Accuracy Assessment and Area Estimation: A Practical Guide | 2016 | `en` | 69 | `validated` | `openknowledge.fao.org` / `fao.org/3` |
| `FAO-003` | FAOSTAT Land Cover Statistics: Methods and Global Trends (2000-2019) | 2021 | `en` | 12 | `validated` | `openknowledge.fao.org` / `fao.org/3` |
| `FAO-004` | FAOSTAT Land Cover Methodological Note | 2026-07-12 | `en` | 19 | `validated` | `fao.org/faostat` / `files-faostat.fao.org` |
| `FAO-005` | Évaluation des ressources forestières mondiales 2020 : Principaux résultats | 2020 | `fr` | 16 | `validated` | `openknowledge.fao.org` / `fao.org/3` |
| `FAO-006` | Évaluation des ressources forestières mondiales 2020 : Termes et définitions | 2018 | `fr` | 33 | `validated` | `openknowledge.fao.org` / `fao.org/3` |
| `FAO-007` | Programme mondial du recensement de l'agriculture 2020 (Vol. 1) | 2017 | `fr` | 228 | `validated` | `openknowledge.fao.org` / `fao.org/3` |
| `FAO-008` | FRA 2020 Remote Sensing Survey (FAO Forestry Paper 186) | 2022 | `en` | 88 | `validated` | `openknowledge.fao.org` / `fao.org/3` |

### Urbanisme marocain (`data/documents/urbanisme/`)

| ID | Titre | Date | Langue | Pages | Statut | Source officielle |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `URB-001` | Guide de la Planification Urbaine (Édition 2025) | 2025-12 | `fr` | 50 | `validated` | `guides-urbanisme.matnuhpv.gov.ma` |
| `URB-002` | Guide de Procédures Relatives aux Autorisations d'Urbanisme (Édition 2025) | 2025-12 | `fr` | 82 | `validated` | `guides-urbanisme.matnuhpv.gov.ma` |
| `URB-003` | Guide des Services Rendus par les Agences Urbaines (Édition 2025) | 2025-12 | `fr` | 24 | `validated` | `guides-urbanisme.matnuhpv.gov.ma` |
| `URB-004` | Loi n° 25-90 relative aux lotissements, groupes d'habitations et morcellements | 1992-06-17 | `fr` | 23 | `validated` | `auc.ma/decrets-et-lois-2` |
| `URB-005` | Dahir n° 1-16-124 — Loi n° 66-12 (contrôle et répression en matière d'urbanisme) | 2016-08-25 | `fr` | 12 | `needs_ocr` | `auc.ma/decrets-et-lois-2` |
| `URB-006` | Décret portant création du Guichet Unique des Autorisations d'Urbanisme | 2013 | `fr` | 7 | `needs_ocr` | `auc.ma/decrets-et-lois-2` |
| `URB-007` | Loi n° 55-19 relative à la simplification des procédures administratives | 2020-03-06 | `fr` | 7 | `validated` | `guides-urbanisme.matnuhpv.gov.ma` |
| `URB-008` | Loi n° 4-89 relative aux autoroutes | 1992-08-06 | `fr` | 4 | `validated` | `guides-urbanisme.matnuhpv.gov.ma` |

---

## 6. État des licences et droits de réutilisation

- **Copernicus / ESA (`COP-001` à `COP-008`) :** Accès libre et ouvert (**Copernicus Open Access** / **CC BY 4.0** pour ESA WorldCover), réutilisation autorisée avec citation explicite de la source (ESA / Copernicus / EEA).
- **FAO (`FAO-001` à `FAO-008`) :** Licence **CC BY-NC-SA 3.0 IGO** (utilisation académique et non commerciale autorisée avec attribution de la FAO et partage dans les mêmes conditions).
- **Textes législatifs marocains (`URB-004` à `URB-008`) :** Textes officiels de droit public (lois, dahirs et décrets du Royaume du Maroc), librement citables avec mention de la référence officielle.
- **Guides gouvernementaux et rapports HCP (`HCP-001` à `HCP-006`, `URB-001` à `URB-003`) :** Publications institutionnelles publiques accessibles librement ; **attribution obligatoire** (organisme, titre, date, page/section). En cas de diffusion publique hors cadre pédagogique, confirmer formellement les conditions de réutilisation auprès du HCP et du MATNUHPV.

---

## 7. Documents indisponibles ou remplacés (pistes initiales)

Lors de la découverte automatique, plusieurs URLs historiques n'ont pas pu être téléchargées directement et ont été remplacées par des documents officiels équivalents et vérifiés :

1. **Loi n° 12-90 (PDF autonome), Décret n° 2-92-832 et Décret n° 2-92-833 :** Les liens historiques pointaient vers l'ancien domaine `www.muat.gov.ma` qui ne résout plus en DNS (`NameResolutionError`), et les Bulletins Officiels 4159/4225 sur `sgg.gov.ma` ne sont pas exposés à une URL directe prévisible sans recherche interactive. **Remplacement :** les trois guides officiels du ministère (`MATNUHPV`, édition décembre 2025 — `URB-001`, `URB-002`, `URB-003`, qui exposent en détail la planification urbaine SDAU/PA/PZ et les procédures des lois 12-90 et 25-90), complétés par la **Loi 25-90** (`URB-004`), la **Loi 66-12** modifiant 12-90 et 25-90 (`URB-005`), la **Loi 55-19** (`URB-007`) et la **Loi 4-89** (`URB-008`).
2. **`sentinel.esa.int` (ancien sous-domaine ESA) :** Ne résout plus en DNS ; remplacé par les portails actifs officiels `sentiwiki.copernicus.eu` et `sentinels.copernicus.eu`.
3. **`openknowledge.fao.org/server/api/discover/...` et `files-faostat.fao.org/production/RL/RL_f.pdf` :** Ont renvoyé HTTP `403` ; remplacés par les URLs officielles ouvertes `www.fao.org/3/...` (qui redirigent proprement vers les bitstreams PDF) et `files-faostat.fao.org/production/LC/LC_e.pdf`.
4. **`www.hcp.ma/file/245482/` (Monographie Tanger-Tétouan 2020) :** Réponse non-PDF écartée ; remplacée par les documents Fès-Meknès et RGPH 2024 nativement vérifiés en PDF.

---

## 8. Documents nécessitant un OCR (`needs_ocr`)

Deux textes réglementaires issus du portail de l'Agence Urbaine de Casablanca sont des scans sans couche texte extractible :

- **`URB-005`** — `data/documents/urbanisme/maroc_dahir_loi_66_12_urbanisme_fr.pdf` (12 pages, `0.0` car./page, `0 %` de pages texte).
- **`URB-006`** — `data/documents/urbanisme/maroc_decret_guichet_unique_urbanisme_fr.pdf` (7 pages, `0.0` car./page, `0 %` de pages texte).

> Ces 2 fichiers sont conservés intacts dans `data/documents/urbanisme/` et explicitement marqués `status=needs_ocr` dans `data/inventory.csv`. Les **28 autres documents** (dont 6 dans `urbanisme/`) disposent déjà d'un texte natif de haute qualité (409 à 5 015 caractères/page).

---

## 9. Doublons et erreurs

- **Doublons détectés :** `0` (chaque fichier possède une empreinte `SHA-256` unique dans `data/inventory.csv`).
- **Erreurs sur le corpus final :** `0` (les 30 fichiers passent intégralement `scripts/validate_documents.py`).

---

## 10. Recommandations avant l'indexation RAG (Python natif · BGE-M3 · pgvector · Ollama/Qwen)

**Mise à jour après l'indexation :** les 30 PDF sont indexés, dont `URB-005` (arabe) et `URB-006` (français) par RapidOCR. Les recommandations ci-dessous décrivent le plan initial de collecte et ne constituent pas l'état actuel de l'index.

1. **Filtrer sur `status == "validated"` pour le premier prototype Semaine 4 :** Les **28 PDF natifs** (`2 308` pages) sont immédiatement extractibles page par page avec `pymupdf` sans aucun prétraitement OCR.
2. **Traiter `URB-005` et `URB-006` séparément (optionnel) :** Appliquer un OCR français (`Tesseract` / `ocrmypdf` vers un répertoire dérivé, sans modifier les PDF originaux) si l'on souhaite aussi indexer ces 19 pages scannées.
3. **Conserver les métadonnées de citation à chaque chunk :** Propager systématiquement `(id, title, organization, publication_date, language, page_number, section_title, source_url)` dans PostgreSQL (`pgvector`) afin de satisfaire l'exigence **F7** (citation obligatoire du document, de sa date et de la page/section).
4. **Gérer le volume de `COP-003` (488 pages) et `FAO-007` (228 pages) :** Extraire la table des matières (`doc.get_toc()`) et nettoyer en-têtes/pieds de page répétitifs avant découpage (chunking par section/paragraphe de ~500–800 tokens avec recouvrement ~100 tokens) pour éviter de diluer le rappel@5.
5. **Exploiter le multilinguisme de `BGE-M3` :** Le corpus combinant **17 documents FR** et **13 documents EN**, `BGE-M3` permettra des requêtes en français capables de retrouver aussi bien les guides marocains/HCP que la documentation technique Sentinel-2 en anglais (recherche hybride dense + sparse/lexical recommandée dans PostgreSQL).
6. **Contrôle Git des gros fichiers :** Le dossier `data/documents/` pèse `191,78 Mo` (dont `URB-001` à 36 Mo et `URB-002` à 44 Mo). Ne pas commiter les PDF binaires lourds directement sur GitHub sans Git LFS ; commiter en revanche `data/inventory.csv`, `data/collection_report.md`, `scripts/download_documents.py` et `scripts/validate_documents.py` (qui permettent de reconstruire intégralement le corpus en une commande).
