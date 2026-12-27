"""Automated official document collector for the TerraVue RAG corpus.

Downloads curated, verified official PDF documents from Copernicus/ESA,
HCP Maroc, FAO, and Moroccan Urban Planning portals into `data/documents/`,
validates PDF structure & text extractability with PyMuPDF, deduplicates via
SHA-256, and writes `data/inventory.csv`.

Usage:
    python scripts/download_documents.py
    python scripts/download_documents.py --force
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymupdf
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_ROOT = PROJECT_ROOT / "data" / "documents"
INVENTORY_PATH = PROJECT_ROOT / "data" / "inventory.csv"
DOWNLOAD_LOG_PATH = PROJECT_ROOT / "logs" / "download_documents_report.json"

INVENTORY_COLUMNS = [
    "id",
    "title",
    "organization",
    "publication_date",
    "source_url",
    "download_url",
    "license",
    "language",
    "theme",
    "filename",
    "file_path",
    "page_count",
    "sha256",
    "download_date",
    "status",
]

FORBIDDEN_EXTENSIONS = {".exe", ".msi", ".bat", ".cmd", ".ps1", ".sh", ".dll", ".scr", ".com"}

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}


@dataclass(frozen=True)
class DocumentSpec:
    """Verified official document entry for TerraVue RAG collection."""

    id: str
    category: str  # copernicus | hcp | fao | urbanisme
    title: str
    organization: str
    publication_date: str
    source_url: str
    download_url: str
    license: str
    language: str
    theme: str
    filename: str


DOCUMENT_CATALOG: Tuple[DocumentSpec, ...] = (
    # =========================================================================
    # 1. COPERNICUS & ESA (7 official PDFs)
    # =========================================================================
    DocumentSpec(
        id="COP-001",
        category="copernicus",
        title="Sentinel-2 User Handbook (Issue 1, Rev 2)",
        organization="European Space Agency (ESA) / Copernicus",
        publication_date="2015-07-24",
        source_url="https://sentiwiki.copernicus.eu/web/sentinel-2",
        download_url="https://sentinels.copernicus.eu/documents/247904/685211/Sentinel-2_User_Handbook",
        license="Copernicus Open Access (free, full and open with attribution)",
        language="en",
        theme="teledetection_sentinel2;resolution_spatiale;bandes_spectrales",
        filename="sentinel2_user_handbook.pdf",
    ),
    DocumentSpec(
        id="COP-002",
        category="copernicus",
        title="Sentinel-2: ESA's Optical High-Resolution Mission for GMES Operational Services (SP-1322/2)",
        organization="European Space Agency (ESA) / Copernicus",
        publication_date="2012-03",
        source_url="https://sentiwiki.copernicus.eu/web/s2-documents",
        download_url="https://sentiwiki.copernicus.eu/__attachments/a_0a9fb7c4de08a522b0f8a34b7bd1205b3a8f4188bac27db53fef268438e042c9/Sentinel-2%20ESA%E2%80%99s%20Optical%20High-Resolution%20Mission%20for%20GMES%20Operational%20Services.pdf",
        license="ESA / Copernicus Open Documentation (attribution required)",
        language="en",
        theme="teledetection_sentinel2;mission_guide;occupation_du_sol",
        filename="sentinel2_esa_mission_guide_sp1322.pdf",
    ),
    DocumentSpec(
        id="COP-003",
        category="copernicus",
        title="Sentinel-2 Products Specification Document (PSD v15.2)",
        organization="European Space Agency (ESA) / Copernicus",
        publication_date="2024",
        source_url="https://sentiwiki.copernicus.eu/web/s2-documents",
        download_url="https://sentiwiki.copernicus.eu/__attachments/a_79d81f1db038da666d7831a1b76a44df399e5a67ba5e5f39f1f7038d75cb1fb9/S2-Sentinel-2%20Products%20Specification%20Document-15.2.pdf",
        license="Copernicus Open Access (free, full and open with attribution)",
        language="en",
        theme="teledetection_sentinel2;resolution_spatiale;specifications_techniques",
        filename="sentinel2_product_specification_v15_2.pdf",
    ),
    DocumentSpec(
        id="COP-004",
        category="copernicus",
        title="Sentinel-2 Level-2A Algorithm Theoretical Basis Document (ATBD v2.10)",
        organization="European Space Agency (ESA) / Copernicus",
        publication_date="2021",
        source_url="https://sentiwiki.copernicus.eu/web/s2-documents",
        download_url="https://sentiwiki.copernicus.eu/__attachments/a_2e88ffb8dabc4e1ec9efb71ba27cc9bcf70feeb378c084a2e80ba990273ebe5c/S2-PDGS-MPC-ATBD-L2A%20-%20Level%202A%20Algorithm%20Theoretical%20Basis%20Document%202021%20-%202.10.pdf",
        license="Copernicus Open Access (free, full and open with attribution)",
        language="en",
        theme="couverture_nuageuse;correction_atmospherique;limites_interpretation",
        filename="sentinel2_l2a_atbd_v2_10.pdf",
    ),
    DocumentSpec(
        id="COP-005",
        category="copernicus",
        title="Sentinel-2 MSI Level-2A Data Quality Report (Issue 102, October 2026)",
        organization="European Space Agency (ESA) / Copernicus Optical MPC",
        publication_date="2026-10",
        source_url="https://sentiwiki.copernicus.eu/web/s2-documents",
        download_url="https://sentiwiki.copernicus.eu/__attachments/a_05551f216ff3e0ff859cd12fcc162978f08d70b32eaace391ba2ee5423bdc86b/S2-OMPC.CS.DQR.002.09-2026-i102r0-MSI-L2A-DQR-October-2026.pdf",
        license="Copernicus Open Access (free, full and open with attribution)",
        language="en",
        theme="couverture_nuageuse;limites_interpretation;qualite_donnees",
        filename="sentinel2_msi_l2a_dqr_2026.pdf",
    ),
    DocumentSpec(
        id="COP-006",
        category="copernicus",
        title="ESA WorldCover 2021 Product User Manual (v2.0)",
        organization="European Space Agency (ESA) WorldCover Consortium",
        publication_date="2022-10",
        source_url="https://esa-worldcover.org/en/data-access",
        download_url="https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/docs/WorldCover_PUM_V2.0.pdf",
        license="CC BY 4.0",
        language="en",
        theme="occupation_du_sol;resolution_spatiale;teledetection_sentinel2",
        filename="esa_worldcover_pum_v2_0.pdf",
    ),
    DocumentSpec(
        id="COP-007",
        category="copernicus",
        title="ESA WorldCover 2021 Product Validation Report (v2.0)",
        organization="European Space Agency (ESA) WorldCover Consortium",
        publication_date="2022-10",
        source_url="https://esa-worldcover.org/en/data-access",
        download_url="https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/docs/WorldCover_PVR_V2.0.pdf",
        license="CC BY 4.0",
        language="en",
        theme="occupation_du_sol;calcul_surfaces_incertitudes;limites_interpretation",
        filename="esa_worldcover_pvr_v2_0.pdf",
    ),
    DocumentSpec(
        id="COP-008",
        category="copernicus",
        title="Copernicus Land Monitoring Service: CORINE Land Cover Product User Manual",
        organization="Copernicus Land Monitoring Service (EEA / EU)",
        publication_date="2021",
        source_url="https://land.copernicus.eu/en/technical-library/clc-product-user-manual",
        download_url="https://land.copernicus.eu/en/technical-library/clc-product-user-manual/@@download/file",
        license="Copernicus Open Access (free, full and open with attribution)",
        language="en",
        theme="occupation_du_sol;detection_changements;calcul_surfaces_incertitudes",
        filename="copernicus_corine_land_cover_pum.pdf",
    ),
    # =========================================================================
    # 2. HCP MAROC (6 official French PDFs)
    # =========================================================================
    DocumentSpec(
        id="HCP-001",
        category="hcp",
        title="Monographie de la région Fès-Meknès 2020",
        organization="Haut-Commissariat au Plan (HCP Maroc) - Direction Régionale Fès-Meknès",
        publication_date="2020",
        source_url="https://www.hcp.ma/region-fes/Monographies-Regionale-et-Provinciales_a2.html",
        download_url="https://www.hcp.ma/region-fes/attachment/2122824/",
        license="Public institutional publication (HCP Maroc - attribution required, verify reuse terms)",
        language="fr",
        theme="urbanisation_maroc;amenagement_territoire;agriculture_forets",
        filename="hcp_monographie_region_fes_meknes_2020.pdf",
    ),
    DocumentSpec(
        id="HCP-002",
        category="hcp",
        title="Monographie de la préfecture de Fès 2021",
        organization="Haut-Commissariat au Plan (HCP Maroc) - Direction Régionale Fès-Meknès",
        publication_date="2021",
        source_url="https://www.hcp.ma/region-fes/Monographies-Regionale-et-Provinciales_a2.html",
        download_url="https://www.hcp.ma/region-fes/attachment/2207323/",
        license="Public institutional publication (HCP Maroc - attribution required, verify reuse terms)",
        language="fr",
        theme="urbanisation_maroc;amenagement_territoire",
        filename="hcp_monographie_prefecture_fes_2021.pdf",
    ),
    DocumentSpec(
        id="HCP-003",
        category="hcp",
        title="Monographie de la préfecture de Meknès 2021",
        organization="Haut-Commissariat au Plan (HCP Maroc) - Direction Régionale Fès-Meknès",
        publication_date="2021",
        source_url="https://www.hcp.ma/region-fes/Monographies-Regionale-et-Provinciales_a2.html",
        download_url="https://www.hcp.ma/region-fes/attachment/2332045/",
        license="Public institutional publication (HCP Maroc - attribution required, verify reuse terms)",
        language="fr",
        theme="urbanisation_maroc;amenagement_territoire;agriculture_forets",
        filename="hcp_monographie_prefecture_meknes_2021.pdf",
    ),
    DocumentSpec(
        id="HCP-004",
        category="hcp",
        title="Rapport Régional Fès-Meknès sur les Résultats du RGPH 2024",
        organization="Haut-Commissariat au Plan (HCP Maroc) - Direction Régionale Fès-Meknès",
        publication_date="2025",
        source_url="https://www.hcp.ma/region-fes/Publication-des-Resultats-du-Recensement-General-de-la-Population-et-de-l-Habitat-2024_r4.html",
        download_url="https://www.hcp.ma/region-fes/attachment/2927724/",
        license="Public institutional publication (HCP Maroc - attribution required, verify reuse terms)",
        language="fr",
        theme="urbanisation_maroc;rgph_2024;amenagement_territoire",
        filename="hcp_rapport_regional_fes_meknes_rgph_2024.pdf",
    ),
    DocumentSpec(
        id="HCP-005",
        category="hcp",
        title="Rapport Projections de la population du Maroc 2024-2060 (milieux urbain et rural)",
        organization="Haut-Commissariat au Plan (HCP Maroc)",
        publication_date="2025",
        source_url="https://www.hcp.ma/downloads/?tag=Recensement+g%C3%A9n%C3%A9ral",
        download_url="https://www.hcp.ma/file/248421/",
        license="Public institutional publication (HCP Maroc - attribution required, verify reuse terms)",
        language="fr",
        theme="urbanisation_maroc;amenagement_territoire",
        filename="hcp_projections_population_maroc_2024_2060_fr.pdf",
    ),
    DocumentSpec(
        id="HCP-006",
        category="hcp",
        title="Caractéristiques démographiques et socio-économiques de la population du Maroc (RGPH 2024)",
        organization="Haut-Commissariat au Plan (HCP Maroc)",
        publication_date="2025",
        source_url="https://www.hcp.ma/downloads/?tag=Recensement+g%C3%A9n%C3%A9ral",
        download_url="https://www.hcp.ma/file/249781/",
        license="Public institutional publication (HCP Maroc - attribution required, verify reuse terms)",
        language="fr",
        theme="urbanisation_maroc;rgph_2024;habitat",
        filename="hcp_caracteristiques_population_maroc_rgph_2024.pdf",
    ),
    # =========================================================================
    # 3. FAO (7 official PDFs: 3 FR + 4 EN)
    # =========================================================================
    DocumentSpec(
        id="FAO-001",
        category="fao",
        title="Land Cover Classification System (LCCS): Classification concepts (Software version 3)",
        organization="Food and Agriculture Organization of the United Nations (FAO)",
        publication_date="2016",
        source_url="https://openknowledge.fao.org/handle/20.500.14283/i5232e",
        download_url="https://www.fao.org/3/i5232e/i5232e.pdf",
        license="FAO Open Access (CC BY-NC-SA 3.0 IGO / FAO copyright)",
        language="en",
        theme="occupation_du_sol;lccs;classification",
        filename="fao_lccs_v3_classification_concepts.pdf",
    ),
    DocumentSpec(
        id="FAO-002",
        category="fao",
        title="Map Accuracy Assessment and Area Estimation: A Practical Guide",
        organization="Food and Agriculture Organization of the United Nations (FAO)",
        publication_date="2016",
        source_url="https://openknowledge.fao.org/handle/20.500.14283/i5601e",
        download_url="https://www.fao.org/3/i5601e/i5601e.pdf",
        license="FAO Open Access (CC BY-NC-SA 3.0 IGO)",
        language="en",
        theme="calcul_surfaces_incertitudes;detection_changements;limites_interpretation",
        filename="fao_map_accuracy_assessment_area_estimation.pdf",
    ),
    DocumentSpec(
        id="FAO-003",
        category="fao",
        title="FAOSTAT Land Cover Statistics: Methods and Global Trends (2000-2019)",
        organization="Food and Agriculture Organization of the United Nations (FAO)",
        publication_date="2021",
        source_url="https://openknowledge.fao.org/handle/20.500.14283/cb5974en",
        download_url="https://www.fao.org/3/cb5974en/cb5974en.pdf",
        license="CC BY-NC-SA 3.0 IGO",
        language="en",
        theme="occupation_du_sol;calcul_surfaces_incertitudes;detection_changements",
        filename="fao_faostat_land_cover_statistics_2021.pdf",
    ),
    DocumentSpec(
        id="FAO-004",
        category="fao",
        title="FAOSTAT Land Cover Methodological Note",
        organization="Food and Agriculture Organization of the United Nations (FAO)",
        publication_date="unknown",
        source_url="https://www.fao.org/faostat/en/#data/LC",
        download_url="https://files-faostat.fao.org/production/LC/LC_e.pdf",
        license="CC BY-NC-SA 3.0 IGO",
        language="en",
        theme="occupation_du_sol;calcul_surfaces_incertitudes",
        filename="fao_faostat_land_cover_methodological_note.pdf",
    ),
    DocumentSpec(
        id="FAO-005",
        category="fao",
        title="Évaluation des ressources forestières mondiales 2020 : Principaux résultats",
        organization="Organisation des Nations Unies pour l'alimentation et l'agriculture (FAO)",
        publication_date="2020",
        source_url="https://openknowledge.fao.org/handle/20.500.14283/ca8753fr",
        download_url="https://www.fao.org/3/ca8753fr/ca8753fr.pdf",
        license="CC BY-NC-SA 3.0 IGO",
        language="fr",
        theme="agriculture_forets;detection_changements",
        filename="fao_fra_2020_principaux_resultats_fr.pdf",
    ),
    DocumentSpec(
        id="FAO-006",
        category="fao",
        title="Évaluation des ressources forestières mondiales 2020 : Termes et définitions",
        organization="Organisation des Nations Unies pour l'alimentation et l'agriculture (FAO)",
        publication_date="2018",
        source_url="https://openknowledge.fao.org/handle/20.500.14283/I8661FR",
        download_url="https://www.fao.org/3/I8661FR/i8661fr.pdf",
        license="CC BY-NC-SA 3.0 IGO",
        language="fr",
        theme="agriculture_forets;occupation_du_sol",
        filename="fao_fra_2020_termes_et_definitions_fr.pdf",
    ),
    DocumentSpec(
        id="FAO-007",
        category="fao",
        title="Programme mondial du recensement de l'agriculture 2020 (Volume 1 : Programme, concepts et définitions)",
        organization="Organisation des Nations Unies pour l'alimentation et l'agriculture (FAO)",
        publication_date="2017",
        source_url="https://openknowledge.fao.org/handle/20.500.14283/i4913f",
        download_url="https://www.fao.org/3/i4913f/i4913f.pdf",
        license="CC BY-NC-SA 3.0 IGO",
        language="fr",
        theme="agriculture_forets;cultures_annuelles_permanentes;paturages",
        filename="fao_programme_recensement_agriculture_2020_fr.pdf",
    ),
    DocumentSpec(
        id="FAO-008",
        category="fao",
        title="FRA 2020 Remote Sensing Survey (FAO Forestry Paper 186)",
        organization="Food and Agriculture Organization of the United Nations (FAO)",
        publication_date="2022",
        source_url="https://openknowledge.fao.org/handle/20.500.14283/cb9970en",
        download_url="https://www.fao.org/3/cb9970en/cb9970en.pdf",
        license="CC BY-NC-SA 3.0 IGO",
        language="en",
        theme="agriculture_forets;teledetection_sentinel2;detection_changements;calcul_surfaces_incertitudes",
        filename="fao_fra_2020_remote_sensing_survey.pdf",
    ),
    # =========================================================================
    # 4. URBANISME MAROCAIN (6 official French PDFs)
    # =========================================================================
    DocumentSpec(
        id="URB-001",
        category="urbanisme",
        title="Guide de la Planification Urbaine (Édition 2025)",
        organization="Ministère de l'Aménagement du Territoire National, de l'Urbanisme, de l'Habitat et de la Politique de la Ville (MATNUHPV)",
        publication_date="2025-12",
        source_url="https://guides-urbanisme.matnuhpv.gov.ma/",
        download_url="https://guides-urbanisme.matnuhpv.gov.ma/wp-content/uploads/2025/12/Guide-de-la-Planification-Urbaine-2025-Fr.pdf",
        license="Public governmental guide (MATNUHPV Maroc - attribution required)",
        language="fr",
        theme="amenagement_territoire;urbanisation_maroc;documents_urbanisme",
        filename="matnuhpv_guide_planification_urbaine_2025_fr.pdf",
    ),
    DocumentSpec(
        id="URB-002",
        category="urbanisme",
        title="Guide de Procédures Relatives aux Autorisations d'Urbanisme (Édition 2025)",
        organization="Ministère de l'Aménagement du Territoire National, de l'Urbanisme, de l'Habitat et de la Politique de la Ville (MATNUHPV)",
        publication_date="2025-12",
        source_url="https://guides-urbanisme.matnuhpv.gov.ma/",
        download_url="https://guides-urbanisme.matnuhpv.gov.ma/wp-content/uploads/2025/12/Guide-Procedures-Relatives-Autorisations-Urbanisme-2025-Fr.pdf",
        license="Public governmental guide (MATNUHPV Maroc - attribution required)",
        language="fr",
        theme="amenagement_territoire;urbanisation_maroc;autorisations_urbanisme",
        filename="matnuhpv_guide_procedures_autorisations_urbanisme_2025_fr.pdf",
    ),
    DocumentSpec(
        id="URB-003",
        category="urbanisme",
        title="Guide des Services Rendus par les Agences Urbaines (Édition 2025)",
        organization="Ministère de l'Aménagement du Territoire National, de l'Urbanisme, de l'Habitat et de la Politique de la Ville (MATNUHPV)",
        publication_date="2025-12",
        source_url="https://guides-urbanisme.matnuhpv.gov.ma/",
        download_url="https://guides-urbanisme.matnuhpv.gov.ma/wp-content/uploads/2025/12/Guide-Services-Rendus-Agences-Urbaines-2025-Fr.pdf",
        license="Public governmental guide (MATNUHPV Maroc - attribution required)",
        language="fr",
        theme="amenagement_territoire;agences_urbaines",
        filename="matnuhpv_guide_services_agences_urbaines_2025_fr.pdf",
    ),
    DocumentSpec(
        id="URB-004",
        category="urbanisme",
        title="Loi n° 25-90 relative aux lotissements, groupes d'habitations et morcellements (Dahir n° 1-92-7)",
        organization="Royaume du Maroc / Agence Urbaine de Casablanca (AUC)",
        publication_date="1992-06-17",
        source_url="https://www.auc.ma/decrets-et-lois-2/",
        download_url="https://www.auc.ma/wp-content/uploads/2021/01/Loi-No-25-90-fr-relative-aux-lotissements-groupes-dhabitations-morcellements.pdf",
        license="Public official legal text (Royaume du Maroc)",
        language="fr",
        theme="amenagement_territoire;urbanisation_maroc;legislation",
        filename="maroc_loi_25_90_lotissements_fr.pdf",
    ),
    DocumentSpec(
        id="URB-005",
        category="urbanisme",
        title="Dahir n° 1-16-124 portant promulgation de la Loi n° 66-12 relative au contrôle et à la répression des infractions en matière d'urbanisme et de construction",
        organization="Royaume du Maroc / Agence Urbaine de Casablanca (AUC)",
        publication_date="2016-08-25",
        source_url="https://www.auc.ma/decrets-et-lois-2/",
        download_url="https://www.auc.ma/wp-content/uploads/2021/01/Dahir-Loi-66.12.pdf",
        license="Public official legal text (Royaume du Maroc)",
        language="fr",
        theme="amenagement_territoire;legislation;limites_controle",
        filename="maroc_dahir_loi_66_12_urbanisme_fr.pdf",
    ),
    DocumentSpec(
        id="URB-006",
        category="urbanisme",
        title="Décret relatif à la création du Guichet Unique des Autorisations d'Urbanisme",
        organization="Royaume du Maroc / Agence Urbaine de Casablanca (AUC)",
        publication_date="2013",
        source_url="https://www.auc.ma/decrets-et-lois-2/",
        download_url="https://www.auc.ma/wp-content/uploads/2021/01/Decret-creation-de-guichet-unique-des-autorisations-d-urbanisme.pdf",
        license="Public official legal text (Royaume du Maroc)",
        language="fr",
        theme="amenagement_territoire;autorisations_urbanisme;legislation",
        filename="maroc_decret_guichet_unique_urbanisme_fr.pdf",
    ),
    DocumentSpec(
        id="URB-007",
        category="urbanisme",
        title="Loi n° 55-19 relative à la simplification des procédures et des formalités administratives (Dahir n° 1-20-06)",
        organization="Royaume du Maroc / MATNUHPV (Portail Guides Urbanisme)",
        publication_date="2020-03-06",
        source_url="https://guides-urbanisme.matnuhpv.gov.ma/",
        download_url="https://guides-urbanisme.matnuhpv.gov.ma/wp-content/uploads/2026/06/loi-n%C2%B0-55-19-relative-a-la-simplification-des-procedures-et-des-formalites-administratives.pdf",
        license="Public official legal text (Royaume du Maroc)",
        language="fr",
        theme="amenagement_territoire;autorisations_urbanisme;legislation",
        filename="maroc_loi_55_19_simplification_procedures_fr.pdf",
    ),
    DocumentSpec(
        id="URB-008",
        category="urbanisme",
        title="Loi n° 4-89 relative aux autoroutes (Dahir n° 1-91-109)",
        organization="Royaume du Maroc / MATNUHPV (Portail Guides Urbanisme)",
        publication_date="1992-08-06",
        source_url="https://guides-urbanisme.matnuhpv.gov.ma/",
        download_url="https://guides-urbanisme.matnuhpv.gov.ma/wp-content/uploads/2026/06/Loi-n%C2%B0-4-89-promulguee-par-le-dahir-n%C2%B0-1-91-109-du-6-safar-1413-6-Aout-1992-relative-aux-autoroutes-.pdf",
        license="Public official legal text (Royaume du Maroc)",
        language="fr",
        theme="amenagement_territoire;infrastructures_autoroutes;legislation",
        filename="maroc_loi_4_89_autoroutes_fr.pdf",
    ),
)


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_pdf_creation_year(raw_date: str) -> Optional[str]:
    if not raw_date:
        return None
    match = re.search(r"(19\d{2}|20\d{2})(\d{2})?(\d{2})?", raw_date)
    if not match:
        return None
    year, month, day = match.group(1), match.group(2), match.group(3)
    if month and day and 1 <= int(month) <= 12 and 1 <= int(day) <= 31:
        return f"{year}-{month}-{day}"
    if month and 1 <= int(month) <= 12:
        return f"{year}-{month}"
    return year


def inspect_pdf_with_pymupdf(path: Path) -> Tuple[bool, int, float, Optional[str], Optional[str]]:
    """Return `(is_valid, page_count, avg_chars_per_page, pdf_date, error)`."""
    try:
        with pymupdf.open(path) as doc:
            page_count = doc.page_count
            if page_count <= 0:
                return False, 0, 0.0, None, "PDF contains 0 pages"

            sample_indices = list(range(page_count))
            if page_count > 30:
                step = max(1, page_count // 30)
                sample_indices = list(range(0, page_count, step))[:30]

            total_chars = 0
            for idx in sample_indices:
                text = doc[idx].get_text("text") or ""
                total_chars += len(text.strip())

            avg_chars = total_chars / max(1, len(sample_indices))
            md = doc.metadata or {}
            inferred_date = parse_pdf_creation_year(md.get("modDate") or md.get("creationDate") or "")
            return True, page_count, avg_chars, inferred_date, None
    except Exception as exc:
        return False, 0, 0.0, None, str(exc)


def download_single(
    session: requests.Session,
    spec: DocumentSpec,
    force: bool = False,
    timeout: int = 120,
) -> Dict[str, object]:
    """Download one official PDF and inspect its validity with PyMuPDF."""
    target_dir = DOCUMENTS_ROOT / spec.category
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / spec.filename
    rel_path = target_path.relative_to(PROJECT_ROOT).as_posix()

    if Path(spec.filename).suffix.lower() in FORBIDDEN_EXTENSIONS:
        raise ValueError(f"Refusing forbidden executable filename: {spec.filename}")

    download_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if target_path.is_file() and not force:
        valid, pages, avg_chars, pdf_date, err = inspect_pdf_with_pymupdf(target_path)
        if valid:
            return {
                "spec": spec,
                "path": target_path,
                "rel_path": rel_path,
                "page_count": pages,
                "avg_chars": avg_chars,
                "sha256": compute_sha256(target_path),
                "download_date": download_date,
                "pub_date": spec.publication_date if spec.publication_date != "unknown" else (pdf_date or "unknown"),
                "status": "needs_ocr" if avg_chars < 50.0 else "validated",
                "error": None,
                "skipped_existing": True,
                "bytes": target_path.stat().st_size,
            }

    tmp_path = target_path.with_suffix(".pdf.part")
    try:
        with session.get(spec.download_url, stream=True, timeout=timeout, allow_redirects=True) as resp:
            if resp.status_code != 200:
                return {
                    "spec": spec,
                    "path": target_path,
                    "rel_path": rel_path,
                    "page_count": 0,
                    "avg_chars": 0.0,
                    "sha256": "",
                    "download_date": download_date,
                    "pub_date": spec.publication_date,
                    "status": "failed",
                    "error": f"HTTP {resp.status_code}",
                    "skipped_existing": False,
                    "bytes": 0,
                }

            first_chunk = b""
            total_bytes = 0
            with tmp_path.open("wb") as out:
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    if not first_chunk:
                        first_chunk = chunk[:32]
                    out.write(chunk)
                    total_bytes += len(chunk)

        if b"%PDF" not in first_chunk:
            tmp_path.unlink(missing_ok=True)
            return {
                "spec": spec,
                "path": target_path,
                "rel_path": rel_path,
                "page_count": 0,
                "avg_chars": 0.0,
                "sha256": "",
                "download_date": download_date,
                "pub_date": spec.publication_date,
                "status": "failed",
                "error": f"Response is not a valid PDF (header={first_chunk[:16]!r})",
                "skipped_existing": False,
                "bytes": total_bytes,
            }

        valid, pages, avg_chars, pdf_date, err = inspect_pdf_with_pymupdf(tmp_path)
        if not valid:
            tmp_path.unlink(missing_ok=True)
            return {
                "spec": spec,
                "path": target_path,
                "rel_path": rel_path,
                "page_count": 0,
                "avg_chars": 0.0,
                "sha256": "",
                "download_date": download_date,
                "pub_date": spec.publication_date,
                "status": "failed",
                "error": f"PyMuPDF validation error: {err}",
                "skipped_existing": False,
                "bytes": total_bytes,
            }

        tmp_path.replace(target_path)
        sha = compute_sha256(target_path)
        pub_date = spec.publication_date if spec.publication_date != "unknown" else (pdf_date or "unknown")
        status = "needs_ocr" if avg_chars < 50.0 else "validated"
        return {
            "spec": spec,
            "path": target_path,
            "rel_path": rel_path,
            "page_count": pages,
            "avg_chars": avg_chars,
            "sha256": sha,
            "download_date": download_date,
            "pub_date": pub_date,
            "status": status,
            "error": None,
            "skipped_existing": False,
            "bytes": total_bytes,
        }
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        return {
            "spec": spec,
            "path": target_path,
            "rel_path": rel_path,
            "page_count": 0,
            "avg_chars": 0.0,
            "sha256": "",
            "download_date": download_date,
            "pub_date": spec.publication_date,
            "status": "failed",
            "error": str(exc),
            "skipped_existing": False,
            "bytes": 0,
        }


def write_inventory(rows: List[Dict[str, object]]) -> None:
    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INVENTORY_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INVENTORY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in INVENTORY_COLUMNS})


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official RAG documents for TerraVue.")
    parser.add_argument("--force", action="store_true", help="Re-download existing PDFs.")
    parser.add_argument("--category", choices=["copernicus", "hcp", "fao", "urbanisme"], default=None)
    args = parser.parse_args()

    session = requests.Session()
    session.headers.update(REQUEST_HEADERS)

    specs = [s for s in DOCUMENT_CATALOG if args.category is None or s.category == args.category]
    seen_hashes: Dict[str, str] = {}
    inventory_rows: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []
    duplicates: List[Dict[str, str]] = []

    print(f"Starting TerraVue RAG corpus download ({len(specs)} official documents)...")
    for idx, spec in enumerate(specs, start=1):
        res = download_single(session, spec, force=args.force)
        status = str(res["status"])
        sha = str(res["sha256"])

        if status == "failed":
            print(f"[{idx:02d}/{len(specs)}] FAILED    {spec.id} ({spec.filename}): {res['error']}")
            errors.append({"id": spec.id, "filename": spec.filename, "url": spec.download_url, "error": str(res["error"])})
            continue

        if sha in seen_hashes:
            print(f"[{idx:02d}/{len(specs)}] DUPLICATE {spec.id} matches {seen_hashes[sha]} — removing duplicate file")
            Path(res["path"]).unlink(missing_ok=True)
            duplicates.append({"id": spec.id, "duplicate_of": seen_hashes[sha], "sha256": sha})
            continue

        seen_hashes[sha] = spec.id
        size_mb = int(res["bytes"]) / (1024 * 1024)
        print(
            f"[{idx:02d}/{len(specs)}] {status.upper():9s} {spec.id} | "
            f"{res['page_count']:>4} pages | {size_mb:5.2f} MB | "
            f"avg_chars={res['avg_chars']:.0f} | {spec.filename}"
        )

        inventory_rows.append(
            {
                "id": spec.id,
                "title": spec.title,
                "organization": spec.organization,
                "publication_date": res["pub_date"],
                "source_url": spec.source_url,
                "download_url": spec.download_url,
                "license": spec.license,
                "language": spec.language,
                "theme": spec.theme,
                "filename": spec.filename,
                "file_path": res["rel_path"],
                "page_count": res["page_count"],
                "sha256": sha,
                "download_date": res["download_date"],
                "status": status,
            }
        )

    write_inventory(inventory_rows)
    DOWNLOAD_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_LOG_PATH.write_text(
        json.dumps(
            {
                "downloaded": len(inventory_rows),
                "errors": errors,
                "duplicates": duplicates,
                "inventory": str(INVENTORY_PATH),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n[DONE] Collected {len(inventory_rows)} distinct valid documents. Errors: {len(errors)}, Duplicates: {len(duplicates)}")
    print(f"       Inventory written to: {INVENTORY_PATH}")
    return 0 if len(inventory_rows) >= 20 else 1


if __name__ == "__main__":
    raise SystemExit(main())
