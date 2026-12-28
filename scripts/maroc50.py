"""Prepare blind annotation kits, freeze predictions and score human reference labels."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import cohen_kappa_score
from src.config import EUROSAT_CLASSES
from src.vision.config import get_eurosat_config
from src.vision.dataset import get_eval_transforms
from src.vision.metrics import compute_classification_metrics
from src.vision.resnet18 import EuroSATResNet18

DATA = Path("data/external/maroc50")
RUN = "resnet18_20261227_173516"
OUT = Path("results") / RUN / "maroc50"
CLASSES = list(EUROSAT_CLASSES)
OPTIONS = CLASSES + ["Indetermine", "HorsTaxonomie"]
GUIDE = """# Annotation indépendante des tuiles marocaines

Extraire tout le ZIP, puis ouvrir annotation.html pour remplir la grille dans un navigateur.
Le bouton d'export produit annotation_membre_N.csv compatible avec la commande evaluate.
Le CSV vierge fourni peut aussi être rempli directement dans un tableur.

Observer l’image à sa résolution native ou agrandie. Une tuile représente 640 × 640 m.
Pour chaque ID, saisir la classe dominante et un indice visuel dans la colonne note.
Chaque membre travaille seul avant de comparer les deux grilles, sans consulter les prédictions.
AnnualCrop = culture annuelle, PermanentCrop = culture permanente, Forest = forêt,
HerbaceousVegetation = végétation herbacée, Pasture = pâturage, Highway = grand axe routier,
Industrial = industrie, Residential = habitat, River = cours d’eau, SeaLake = mer ou lac.
Les noms sont sensibles à la casse. Utiliser Indetermine si une seule acquisition ou un paysage
mixte ne permet pas de trancher et HorsTaxonomie pour un paysage dominé par une autre occupation
(par exemple sol aride nu). Documenter notamment les indices en faveur d’une culture, d’un pâturage
ou d’un sol nu. Pour lever un doute, consigner la source et la date de toute référence indépendante
utilisée. Ne pas déduire un usage agricole de la seule couleur.

Rendre le CSV complété. Après les deux lectures, discuter chaque désaccord et documenter la
décision commune. Les cas sans classe EuroSAT exploitable restent dans l’inventaire et sont
comptés séparément dans le bilan. Les numéros de tuile ne codent aucune classe.
"""


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    meta=pd.read_csv(DATA/"manifest.csv")
    assert len(meta)==meta.id.nunique()==meta.sha256.nunique()==50
    transform=get_eval_transforms(get_eurosat_config())
    checkpoint=torch.load(Path("models")/RUN/"best.pt",map_location="cpu",weights_only=True)
    assert checkpoint["classes"]==CLASSES and checkpoint["epoch"]==4
    model=EuroSATResNet18()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    tensors=[]
    sheet=Image.new("RGB",(1000,10*120),"white")
    draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(meta.itertuples()):
        path=DATA/"tiles"/f"{r.id}.png"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
        with Image.open(path) as im:
            assert im.mode=="RGB" and im.size==(64,64)
            tensors.append(transform(im))
            x,y=(i%10)*100,(i//10)*120
            sheet.paste(im.resize((96,96),Image.Resampling.NEAREST),(x,y))
            draw.text((x+24,y+98),r.id,fill="black")
    sheet.crop((0,0,1000,600)).save(OUT/"planche.png")
    with torch.inference_mode():
        probs=model(torch.stack(tensors)).softmax(dim=1)
    values,indices=probs.topk(3)
    preds=meta[["id","sha256"]].copy()
    for k in range(3):
        preds[f"classe_{k+1}"]=[CLASSES[i] for i in indices[:,k]]
        preds[f"score_{k+1}"]=values[:,k].tolist()
    preds.to_csv(OUT/"predictions_reservees.csv",index=False)
    for member in (1,2):
        form=meta[["id"]].assign(classe="",note="")
        form=form.sample(frac=1,random_state=member)
        html=(Path("presentation")/"maroc_annotation.html").read_text(encoding="utf-8")
        with ZipFile(OUT/f"membre_{member}.zip","w",ZIP_DEFLATED) as z:
            z.writestr(f"annotation_membre_{member}.csv",form.to_csv(index=False))
            z.writestr("annotation.html",html.replace("__MEMBER__",str(member)))
            z.writestr("guide.md",GUIDE)
            z.write(OUT/"planche.png","planche.png")
            for tile in meta.id:
                z.write(DATA/"tiles"/f"{tile}.png",f"tiles/{tile}.png")
    meta.to_csv(OUT/"manifest.csv",index=False)


def labels(path, ids):
    tab=pd.read_csv(path,keep_default_na=False,dtype=str).set_index("id")
    if not tab.index.is_unique or set(tab.index)!=set(ids):
        raise ValueError(f"{path}: 50 identifiants distincts attendus")
    tab=tab.loc[ids]
    if not tab.classe.isin(OPTIONS).all():
        raise ValueError(f"{path}: compléter les classes avec le vocabulaire du guide")
    return tab


def score(member1, member2, consensus):
    preds=pd.read_csv(OUT/"predictions_reservees.csv").set_index("id")
    a,b=labels(member1,preds.index),labels(member2,preds.index)
    diff=a.classe!=b.classe
    truth=a.classe.copy()
    if diff.any():
        template=pd.DataFrame(dict(membre1=a.classe[diff],membre2=b.classe[diff],classe="",motif=""))
        if consensus is None and not (OUT/"desaccords_a_resoudre.csv").exists():
            template.to_csv(OUT/"desaccords_a_resoudre.csv")
        if consensus is None:
            raise SystemExit(f"{diff.sum()} désaccords à arbitrer dans desaccords_a_resoudre.csv")
        c=pd.read_csv(consensus,keep_default_na=False).set_index("id")
        if (not c.index.is_unique or set(c.index)!=set(template.index) or
                not c.classe.isin(OPTIONS).all() or not c.motif.str.strip().ne("").all()):
            raise ValueError("Chaque désaccord nécessite une classe et un motif.")
        truth.loc[c.index]=c.classe
    keep=truth.isin(CLASSES)
    if not keep.any():
        raise ValueError("Aucune référence évaluable")
    report=compute_classification_metrics([CLASSES.index(v) for v in truth[keep]],
        [CLASSES.index(v) for v in preds.classe_1[keep]],CLASSES)
    eurosat=json.loads((OUT.parent/"test_metrics.json").read_text())
    present=[k for k,n in report.support_per_class.items() if n]
    maroc=float(np.mean([report.per_class_f1[k] for k in present]))
    europe=float(np.mean([eurosat["per_class_f1"][k] for k in present]))
    kappa=cohen_kappa_score(a.classe,b.classe) if len(set(a.classe)|set(b.classe))>1 else None
    summary=dict(n_total=50,n_evaluable=int(keep.sum()),exclusions=truth[~keep].value_counts().to_dict(),
                 accord=float((~diff).mean()),kappa=kappa,classes_absentes=sorted(set(CLASSES)-set(present)),
                 accuracy_maroc=report.accuracy,f1_maroc_classes_presentes=maroc,
                 f1_eurosat_memes_classes=europe,ecart_points=100*(maroc-europe),
                 f1_maroc_10_classes=report.f1_macro if len(present)==10 else None,
                 f1_eurosat_10_classes=eurosat["f1_macro"],support=report.support_per_class,
                 f1_par_classe=report.per_class_f1)
    (OUT/"evaluation.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    pd.DataFrame(report.confusion_matrix,index=CLASSES,columns=CLASSES).to_csv(OUT/"confusion.csv")
    preds.assign(membre1=a.classe,membre2=b.classe,reference=truth,evaluable=keep).to_csv(OUT/"analyse_tuiles.csv")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("prepare")
    ev=sub.add_parser("evaluate")
    ev.add_argument("membre1",type=Path)
    ev.add_argument("membre2",type=Path)
    ev.add_argument("--consensus",type=Path)
    args=parser.parse_args()
    if args.action=="prepare":
        prepare()
    else:
        score(args.membre1,args.membre2,args.consensus)

