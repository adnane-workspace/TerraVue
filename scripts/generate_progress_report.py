"""Create a source-backed interim TerraVue PDF without inventing human reviews."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "rapport_intermediaire_terravue.pdf"
RESNET = ROOT / "results" / "resnet18_20261227_173516"
SCRATCH = ROOT / "results" / "scratch_final_20261227_172543"
PILOT = ROOT / "results" / "bitemporal"
GREEN = colors.HexColor("#173e32")
LIGHT = colors.HexColor("#edf3e9")
AMBER = colors.HexColor("#ad6b21")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _image(path: Path, max_width: float = 17 * cm, max_height: float = 13 * cm) -> Image:
    with PILImage.open(path) as source:
        width, height = source.size
    scale = min(max_width / width, max_height / height)
    return Image(str(path), width=width * scale, height=height * scale)


def build(output: Path = OUTPUT) -> Path:
    scratch = _json(SCRATCH / "test_metrics.json")
    resnet = _json(RESNET / "test_metrics.json")
    f4 = {row["category"]: row for row in _csv(RESNET / "f4_calibre" / "bilan.csv")}
    cohort = _csv(PILOT / "cohort_summary.csv")
    rag = _json(ROOT / "data" / "rag_development_results_v2.json")
    lora = _json(ROOT / "results" / "nlp" / "lora_training.json")
    extraction = _json(ROOT / "results" / "nlp" / "extraction_comparison_validation.json")
    nvidia = _csv(ROOT / "data" / "rag_nvidia_review.csv")
    final_questions = _csv(ROOT / "data" / "rag_final_questions.csv")
    maroc_eval = RESNET / "maroc50" / "evaluation.json"
    visual_review = PILOT / "visual_review.csv"
    if len(cohort) != 6 or any(row["status"] != "analyzed" for row in cohort):
        raise ValueError("Le pilote bitemporel doit contenir six analyses terminées.")
    if len(nvidia) != 20 or len(final_questions) != 40:
        raise ValueError("Jeux RAG incomplets ou absents.")

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleTV", parent=styles["Title"], textColor=GREEN,
                              fontName="Helvetica-Bold", fontSize=23, leading=28,
                              spaceAfter=20))
    styles.add(ParagraphStyle(name="H1TV", parent=styles["Heading1"], textColor=GREEN,
                              fontSize=16, leading=20, spaceAfter=12))
    styles.add(ParagraphStyle(name="BodyTV", parent=styles["BodyText"], fontSize=10,
                              leading=14, spaceAfter=8))
    styles.add(ParagraphStyle(name="SmallTV", parent=styles["BodyText"], fontSize=8,
                              leading=11, textColor=colors.HexColor("#4b5f55")))
    styles.add(ParagraphStyle(name="HeaderTV", parent=styles["SmallTV"],
                              textColor=colors.white, fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="CenterTV", parent=styles["BodyTV"], alignment=TA_CENTER))

    flow = []

    def title(text: str) -> None:
        flow.append(Paragraph(escape(text), styles["H1TV"]))

    def text(value: str, small: bool = False) -> None:
        flow.append(Paragraph(escape(value), styles["SmallTV" if small else "BodyTV"]))

    def grid(headers: list[str], rows: list[list[str]], widths: list[float] | None = None) -> None:
        values = [[Paragraph(escape(str(cell)), styles["HeaderTV" if i == 0 else "SmallTV"])
                   for cell in line] for i, line in enumerate([headers, *rows])]
        table = Table(values, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), GREEN),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#b9c9bc")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        flow.append(table)
        flow.append(Spacer(1, 10))

    def next_page() -> None:
        flow.append(PageBreak())

    flow.append(Spacer(1, 4 * cm))
    flow.append(Paragraph("TerraVue", styles["TitleTV"]))
    flow.append(Paragraph("Rapport intermédiaire - résultats et limites", styles["H1TV"]))
    text("Projet 12 - Aménagement du territoire - EuroSAT RGB et Sentinel-2 Maroc")
    text(f"Généré le {date.today().isoformat()} à partir des résultats locaux. Version de travail : les annotations humaines, le test indépendant de l'extraction F5, l'agent complet et les quatre zones de surfaces et changements restent à terminer.")
    flow.append(Spacer(1, 2 * cm))
    text("Ce document n'est pas le rapport final de 15 à 20 pages demandé par le cahier des charges. Il n'attribue aucun résultat à un évaluateur qui n'a pas rendu sa grille.", small=True)
    next_page()

    title("1. Objet et état de la démonstration")
    text("TerraVue vise à classer l'occupation du sol, expliquer les prédictions, signaler les images douteuses et aider à comparer deux dates. L'urbaniste conserve la décision finale. Une différence entre classes prédites n'est pas une preuve de changement réel.")
    grid(["Bloc", "État vérifié"], [
        ["EuroSAT", "CNN et ResNet18 entraînés, sélectionnés sur validation et évalués sur 4 050 tuiles test."],
        ["Grad-CAM / F4", "Cartes et Top-3 disponibles ; filtre de doute calibré et évalué."],
        ["Maroc50", "50 tuiles acquises ; deux annotations indépendantes encore absentes."],
        ["T1/T2", "Six sites pilotes analysés ; aucun avis visuel importé."],
        ["RAG", "30 PDF indexés ; 20 réponses NVIDIA produites ; fidélité non jugée."],
        ["Agent / fine-tuning", "Premier routage avec mémoire et journal disponible ; LoRA F5 entraîné sur données synthétiques ; agent LLM et surfaces encore à réaliser."],
    ], [4 * cm, 13 * cm])
    text("Sources : cahier Projet_12_TerraVue.pdf, README.md, résultats sous results/, inventaire data/inventory.csv.", small=True)
    next_page()

    title("2. Données et protocole EuroSAT")
    text("EuroSAT RGB contient 27 000 images de 64 x 64 pixels réparties en dix classes. Le projet utilise un découpage stratifié de 70 % pour l'entraînement, 15 % pour la validation et 15 % pour le test, avec graine 42 et contrôle des doublons.")
    grid(["Sous-ensemble", "Tuiles"], [["Entraînement", "18 900"], ["Validation", "4 050"],
                                       ["Test", "4 050"]], [8.5 * cm, 8.5 * cm])
    text("Les tuiles marocaines proviennent d'autres scènes Sentinel-2. Les différences de saison, de sol, de rendu RGB et de répartition des classes peuvent modifier les performances. Le F1 EuroSAT ne mesure pas la généralisation au Maroc.")
    text("Sources : data/processed/eurosat_split.csv ; docs/test_externe_maroc.md.", small=True)
    next_page()

    title("3. Modèles et choix sur validation")
    text("Un CNN entraîné à partir de zéro sert de base. Un ResNet18 pré-entraîné est ensuite adapté aux dix classes. Chaque modèle a été choisi selon le F1 macro de validation avant l'évaluation finale sur le même test EuroSAT.")
    grid(["Modèle", "F1 macro validation", "F1 macro test", "Images test"], [
        ["CNN from scratch", f"{scratch['validation_macro_f1']:.3f}",
         f"{scratch['f1_macro']:.3f}", str(scratch["test_size"])],
        ["ResNet18", f"{resnet['validation_macro_f1']:.3f}",
         f"{resnet['f1_macro']:.3f}", str(resnet["test_size"])],
    ], [5 * cm, 4 * cm, 4 * cm, 4 * cm])
    text(f"L'écart de F1 macro sur le test est de {(resnet['f1_macro'] - scratch['f1_macro']) * 100:.2f} points en faveur du ResNet18. Les objectifs EuroSAT du cahier sont atteints, sans présumer du test externe.")
    text("Sources : results/scratch_final_20261227_172543/test_metrics.json ; results/resnet18_20261227_173516/test_metrics.json.", small=True)
    next_page()

    title("4. Erreurs et matrice de confusion EuroSAT")
    flow.append(_image(RESNET / "comparison_confusion.png", 17 * cm, 13 * cm))
    text("La matrice expose les confusions entre classes sur le test EuroSAT. Les erreurs doivent être analysées à partir des tuiles, et le rapport final doit étudier au moins dix erreurs réparties entre vision, RAG et agent. Ce travail n'est pas encore complet.")
    text("Source : results/resnet18_20261227_173516/comparison_confusion.png et test_predictions.csv.", small=True)
    next_page()

    title("5. Explicabilité et Top-3")
    text("Grad-CAM met en évidence les régions de l'image utilisées par le ResNet18 pour une classe. La carte n'est pas une preuve causale ni une annotation du terrain. Les scores Top-3 aident à inspecter les alternatives en cas de confusion.")
    flow.append(_image(RESNET / "gradcam" / "PermanentCrop.png", 17 * cm, 12 * cm))
    text("Source : results/resnet18_20261227_173516/gradcam/. L'analyse de ces cas est présentée dans l'interface.", small=True)
    next_page()

    title("6. Signalement du doute F4")
    difficult = sum(int(f4[k]["apres"]) for k in ("echelle", "hors_sujet", "nuage"))
    normal = f4["normale"]
    text(f"Le filtre F4 calibré signale {difficult}/20 images difficiles préparées (nuages, échelle incorrecte ou hors sujet). Il signale aussi {normal['apres']}/{normal['total']} tuiles normales EuroSAT, soit {int(normal['apres']) / int(normal['total']) * 100:.2f} % de fausses alertes.")
    grid(["Type", "Signalées avant", "Signalées après", "Total"], [
        [key, f4[key]["avant"], f4[key]["apres"], f4[key]["total"]]
        for key in ("nuage", "echelle", "hors_sujet", "normale")
    ], [5 * cm, 4 * cm, 4 * cm, 4 * cm])
    text("La forte confiance softmax ne suffit pas sur des images hors domaine. Le filtre F4 peut aussi sur-signaler des tuiles valides ; l'urbaniste doit inspecter les cas marqués.")
    text("Source : results/resnet18_20261227_173516/f4_calibre/bilan.csv.", small=True)
    next_page()

    title("7. Test externe Maroc50")
    text("Cinquante tuiles Sentinel-2 L2A à 10 m/pixel couvrent dix secteurs marocains. Les scènes, dates, emprises et masques SCL sont consignés dans le manifeste. Deux kits séparés permettent une annotation en aveugle par les membres.")
    flow.append(_image(RESNET / "maroc50" / "planche.png", 17 * cm, 10 * cm))
    text("Les deux grilles annotées n'ont pas été reçues. Le F1 Maroc, le kappa entre annotateurs et l'écart avec EuroSAT sont indisponibles ; aucune valeur ne doit être déduite des prédictions réservées.")
    text("Source : results/resnet18_20261227_173516/maroc50/manifest.csv et membre_1.zip / membre_2.zip.", small=True)
    next_page()

    title("8. Pilote bitemporel Sentinel-2")
    text("Six sites de six secteurs ont été comparés sur la même emprise de 640 x 640 m à 10 m/pixel entre 2024 et 2025. Les images T1 correspondent exactement aux tuiles Maroc50 fixées. Le masque SCL et la couverture de la fenêtre sont contrôlés aux deux dates.")
    grid(["Site", "Secteur", "Classe T1", "Classe T2", "Candidate"], [
        [row["site_id"], row["sector"], row["classe_t1"], row["classe_t2"],
         "oui" if row["transition_candidate"] == "True" else "non"] for row in cohort
    ], [2 * cm, 4 * cm, 4 * cm, 4 * cm, 3 * cm])
    examples = Table([[
        _image(PILOT / "MA003" / "t1.png", 6 * cm, 6 * cm),
        _image(PILOT / "MA003" / "t2.png", 6 * cm, 6 * cm),
    ]], colWidths=[8.5 * cm, 8.5 * cm])
    examples.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    flow.append(examples)
    text("MA003 : même emprise, 5 mai 2024 (gauche) et 25 mai 2025 (droite). L'aspect des parcelles varie ; une lecture humaine est nécessaire.", small=True)
    text("Une transition de classes est proposée à MA003 (PermanentCrop vers AnnualCrop). F4 signale les douze images ; aucun des six avis visuels n'a été importé. L'aspect des parcelles peut varier avec la saison ou l'activité agricole.")
    text("Source : results/bitemporal/cohort_summary.csv et résultats par site. Le kit de relecture est revue_visuelle_6_sites.zip.", small=True)
    next_page()

    title("9. Documents et recherche RAG")
    text("Le corpus rassemble 30 PDF de Copernicus/ESA, du HCP, de la FAO et de l'urbanisme marocain. L'index contient 6 974 passages, dont deux documents obtenus par OCR. Chaque résultat affiché possède un titre, un organisme, une date, une page et un lien source.")
    text(f"Sur les 40 questions de développement rédigées par l'assistant, le rappel@5 exact est de {rag['recall_at_5']:.0%} ({int(rag['recall_at_5'] * 40)}/40) après réglage lexical, contre 16/40 auparavant. Ce score provisoire est inférieur à l'objectif de 80 %. Les références attendues n'ont pas encore été validées par les membres ; 40 nouvelles questions indépendantes sont requises pour la mesure finale.")
    text("Source : data/inventory.csv ; data/rag_development_results_v2.json ; docs/rag_evaluation_initiale.md.", small=True)
    next_page()

    title("10. Réponses NVIDIA et fidélité")
    text("Un connecteur NVIDIA produit des réponses en français à partir de passages retrouvés et affiche leurs références. Vingt réponses ont été figées pour une double lecture indépendante. La grille contient actuellement zéro paire d'avis complète : aucun taux de fidélité ne peut être annoncé.")
    text("Une contradiction B8a/B8b dans un manuel est explicitement signalée. Un modèle peut encore produire une phrase non fidèle à ses sources ; chaque réponse doit être confrontée aux pages citées. Les documents eux-mêmes sont traités comme des données, jamais comme des instructions.")
    text("Sources : data/rag_nvidia_review.csv ; src/rag/llm.py ; docs/rag_evaluation_initiale.md.", small=True)
    next_page()

    title("11. Extraction F5 et adaptation LoRA")
    text(f"Un modèle ouvert Qwen2.5-1.5B-Instruct a été adapté par LoRA fp16 sur {lora['train_count']} demandes synthétiques. {lora['trainable_parameters']:,} paramètres étaient entraînables sur {lora['all_parameters']:,}. L'époque {lora['best_epoch']} a la meilleure perte de validation ({lora['best_validation_loss']:.4f}).")
    before = extraction["before_few_shot"]
    after = extraction["after_lora"]
    grid(["Mesure sur 50 validations synthétiques", "Few-shot", "LoRA"], [
        ["JSON valide", f"{before['json_valide']}/50", f"{after['json_valide']}/50"],
        ["Schéma F5 valide", f"{before['schema_valide']}/50", f"{after['schema_valide']}/50"],
        ["Extraction entièrement exacte", f"{before['extraction_exacte']}/50", f"{after['extraction_exacte']}/50"],
        ["F1 macro de l'objectif", f"{before['f1_macro_objectif']:.3f}", f"{after['f1_macro_objectif']:.3f}"],
        ["F1 macro du thème", f"{before['f1_macro_theme']:.3f}", f"{after['f1_macro_theme']:.3f}"],
    ], [9 * cm, 4 * cm, 4 * cm])
    text("L'exactitude globale progresse, mais le F1 de l'objectif baisse. Les quatre erreurs LoRA classent une formulation de reconnaissance de l'occupation du sol comme documentation. Les formulations proviennent de gabarits ; les 50 demandes de test manuel restent à écrire et à annoter, puis à évaluer une seule fois.")
    text("Sources : configs/extraction_lora.json ; results/nlp/lora_training.json ; results/nlp/extraction_comparison_validation.json.", small=True)
    next_page()

    title("12. Fonctions encore incomplètes")
    grid(["Exigence", "Travail restant"], [
        ["F5 et C5", "LoRA 1,5B entraîné ; 32/50 few-shot contre 46/50 LoRA sur validation synthétique. Restent les 50 demandes de test écrites et annotées à la main, ainsi que l'évaluation indépendante."],
        ["F9 à F14", "Prototype déterministe avec choix d'outils, mémoire, précisions, pannes et prudence. Agent LLM et évaluation de 20 scénarios dont cinq erreurs restent nécessaires."],
        ["Surfaces/changements", "Quatre zones marocaines à deux dates, calculs de surfaces avec incertitudes et validation terrain. Le pilote actuel porte sur six tuiles isolées."],
        ["F15 et F16", "Note territoriale PDF issue d'une analyse de zone, journal des outils et correction de tuile par l'urbaniste."],
        ["Évaluation", "Trois stratégies de prompts sur 30 questions identiques, dix erreurs analysées, dix demandes chronométrées, cinq demandes de prudence."],
    ], [3.2 * cm, 13.8 * cm])
    text("Ces éléments sont des exigences du cahier des charges, pas des résultats déjà obtenus.")
    next_page()

    title("13. Limites et étapes de validation")
    text("Le score EuroSAT provient d'images européennes. Les six tuiles bitemporelles et les 50 tuiles marocaines ne permettent pas, sans annotations, d'estimer la qualité des prédictions au Maroc. Les réponses RAG et les pages attendues ne constituent pas une vérité terrain avant la double lecture.")
    grid(["Priorité", "Condition de clôture"], [
        ["Annotations Maroc50", "Deux CSV, arbitrage des désaccords et F1 macro sur les classes présentes."],
        ["Relecture T1/T2", "Avis visuel motivé pour six paires, puis quatre zones contiguës à deux dates."],
        ["RAG", "Références vérifiées, 40 questions finales indépendantes et 20 doubles avis de fidélité."],
        ["Application / rapport", "Agent, surfaces, PDF territorial et essais de scénario intégrés."],
    ], [4 * cm, 13 * cm])
    text("Contributions des membres : à compléter par le groupe avant la livraison finale. Déclaration d'assistance IA : à détailler par le groupe, conformément au cahier des charges.", small=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output), pagesize=(21 * cm, 29.7 * cm),
                                 rightMargin=2 * cm, leftMargin=2 * cm,
                                 topMargin=2.1 * cm, bottomMargin=1.8 * cm,
                                 title="TerraVue - Rapport intermediaire")

    def page(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#c5d2c4"))
        canvas.line(2 * cm, 1.4 * cm, 19 * cm, 1.4 * cm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GREEN)
        canvas.drawString(2 * cm, 1.05 * cm, "TerraVue - rapport intermediaire")
        canvas.drawRightString(19 * cm, 1.05 * cm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(flow, onFirstPage=page, onLaterPages=page)
    return output


if __name__ == "__main__":
    print(build())
