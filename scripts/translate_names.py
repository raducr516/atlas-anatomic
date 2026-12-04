#!/usr/bin/env python3
"""Traduce în română câmpul `name` al structurilor rămase cu denumire latină/engleză.

Utilizare:
    python3 scripts/translate_names.py <catalog.json> [<catalog.json> ...]

Maparea vine din `ro_names_extra.json` (în același director cu scriptul):
    { "<english exact din catalog>": "<nume românesc>" }

Se modifică doar `name`, doar pentru structurile al căror `english` e în mapare
(plus suprascrierile pe `id` din ID_OVERRIDES, pentru cheile `english` ambigue).
Restul câmpurilor și ordinea cheilor rămân neschimbate; fișierul se scrie compact
(ensure_ascii=False, separators=(',', ':'), newline final). Scriptul e idempotent.
"""
import json
import re
import sys
from pathlib import Path

MAP_PATH = Path(__file__).resolve().parent / "ro_names_extra.json"

# `english` = "Marginal artery" desemnează structuri diferite în cele două corpuri:
# în corpul masculin e arcada marginală a colonului (id "marginal-artery"), în cel
# feminin e ramura marginală stângă a arterei circumflexe (id "marginal-artery-l",
# deja tradusă). De aceea cheia NU e în mapare și se tratează pe id.
ID_OVERRIDES = {
    ("marginal-artery", "Marginal artery"): "Artera marginală a colonului (arcada Drummond)",
}

# Nume românești deja „traduse” care aveau ordine nefirească, abrevieri sau calcuri (nume vechi → nume nou).
NAME_FIXES = {
    "Girul cingular (partea posteroventrală)": "Girusul cingular (partea posteroventrală)",
    "Girul drept (gyrus rectus)": "Girusul drept (gyrus rectus)",
    "Girul occipital lateral (mijlociu)": "Girusul occipital lateral (mijlociu)",
    "Girul parahipocampal (occipitotemporal medial)": "Girusul parahipocampic (occipitotemporal medial)",
    "Girul temporal superior (partea laterală)": "Girusul temporal superior (partea laterală)",
    "Al treilea peronier (fibular al treilea)": "Mușchiul fibular al treilea (peronier al treilea)",
    "Mușchiul lung peronier (fibular lung)": "Mușchiul fibular lung (peronier lung)",
    "Mușchiul scurt peronier (fibular scurt)": "Mușchiul fibular scurt (peronier scurt)",
    "Ligamentul lung plantar": "Ligamentul plantar lung",
    "Ligamentele tarsometatarsiene (Lisfranc) dorsale": "Ligamentele tarsometatarsiene dorsale (Lisfranc)",
    "Ligamentele tarsometatarsiene (Lisfranc) plantare": "Ligamentele tarsometatarsiene plantare (Lisfranc)",
    "Retinaculul flexorilor gleznei (lig. laciniat)": "Retinaculul flexorilor gleznei (ligamentul laciniat)",
    "Retinaculul flexorilor mâinii (lig. carpian transvers)": "Retinaculul flexorilor mâinii (ligamentul carpian transvers)",
    "Nucleul patului striei terminale": "Nucleul interstițial al striei terminale",
}
ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
SEGMENT = re.compile(r"\(([BS])(\d{1,2})\)")

# Denumiri latine cu greșeli de tipar sau trunchiate (după `english`).
LATIN_FIXES = {
    "Articular capsules of metatarsophalangeal joints": "Capsulae articulares articulationum metatarsophalangearum",
    "Ascending branch of left colic artery": "Ramus ascendens arteriae colicae sinistrae",
    "External pudendal veins": "Venae pudendae externae",
    "Frontal branch of superficial temporal artery": "Ramus frontalis arteriae temporalis superficialis",
    "Lateral circumflex femoral veins": "Venae circumflexae femoris laterales",
    "Lateral plantar veins": "Venae plantares laterales",
    "Lateral sacral veins": "Venae sacrales laterales",
    "Musculophrenic artery": "Arteria musculophrenica",
    "Palmar carpal branch of radial artery": "Ramus carpalis palmaris arteriae radialis",
    "Parietal branches of middle cerebral artery": "Rami parietales arteriae cerebri mediae",
    "Parieto-occipital artery": "Arteria parietooccipitalis",
    "Posterior division of internal iliac artery": "Divisio posterior arteriae iliacae internae",
    "Superior lateral brachial cutaneous nerve": "Nervus cutaneus brachii lateralis superior",
}


def polish(s: dict) -> bool:
    """Corecturi de stil pe un rând; întoarce True dacă a schimbat ceva."""
    name = NAME_FIXES.get(s.get("name"), s.get("name") or "")
    # segmente bronhopulmonare: (B8) / (S8) → (B VIII) / (S VIII), ca în restul catalogului
    name = SEGMENT.sub(lambda m: f"({m.group(1)} {ROMAN[int(m.group(2))]})" if int(m.group(2)) <= 10 else m.group(0), name)
    if name.startswith("Disc intervertebral "):
        name = "Discul intervertebral " + name[len("Disc intervertebral "):]
    latin = s.get("latin") or ""
    fix = LATIN_FIXES.get(s.get("english"))
    if fix:
        latin = f"({fix})" if latin.startswith("(") else fix
    changed = name != s.get("name") or latin != (s.get("latin") or "")
    if changed:
        s["name"] = name
        if latin:
            s["latin"] = latin
    return changed


def translate(path: Path, mapping: dict) -> int:
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    changed = 0
    for s in data.get("structures", []):
        new = ID_OVERRIDES.get((s.get("id"), s.get("english")))
        if new is None:
            new = mapping.get(s.get("english"))
        if new is not None and s.get("name") != new:
            s["name"] = new
            changed += 1
        if polish(s):
            changed += 1
    if changed:
        out = json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
        path.write_text(out, encoding="utf-8")
    return changed


def main(argv):
    if len(argv) < 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    mapping = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    total = 0
    for arg in argv[1:]:
        n = translate(Path(arg), mapping)
        total += n
        print(f"{arg}: {n} rânduri schimbate")
    print(f"Total: {total} rânduri schimbate")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
