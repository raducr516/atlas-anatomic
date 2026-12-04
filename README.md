# Atlas anatomic 3D

Atlas anatomic și histologic interactiv în browser (three.js), gratuit, în limba română, pentru laptop și iPad.

## Surse și licențe

- **Corp masculin și structuri adaptate în corpul feminin:** [Z-Anatomy](https://www.z-anatomy.com) (Gauthier Kervyn et al., derivând din BodyParts3D), licență **CC BY-SA 4.0** (`assets/CREDITE.txt`, `assets/LICENTA-Z-ANATOMY.txt`).
- **Corp feminin:**
  - **Human Reference Atlas / HuBMAP, Female v1.10 și v1.5** (Kristen Browne & Heidi Schlehlein, DOI `10.48539/HBM352.BTSQ.586`), licență **CC BY 4.0**;
  - **Visible Human Female Lower Extremity** (Andreassen et al., `https://digitalcommons.du.edu/visiblehuman/1/`), licență **CC BY 4.0**;
  - **BoneHub Visible Human Female** (Alavi & Asseln, `https://doi.org/10.57967/hf/10464`), licență **CC BY 4.0**;
  - **Organe pelvine, perineu, organe genitale externe feminine, suturi craniene, mușchi complementari, formațiuni aponevrotice/tendinoase și colectoare/lanțuri ganglionare limfatice:** modelate procedural pentru acest atlas (`scripts/female_vulva.py`, `scripts/female_pelvis.py`, `scripts/add_missing_muscles.py`, `scripts/add_cranial_sutures.py`, `scripts/add_papilian_locomotor.py`, `scripts/add_lymphatic_system.py`), licență **CC BY 4.0** (`assets/female/CREDITE-HRA.txt`).
- **Modele detaliate (histologie 3D):** create procedural pentru acest atlas (`detailed/`), licență **CC BY 4.0** (`detailed/CREDITE.md`).
- **Randare 3D:** three.js (`vendor/THREE-LICENSE.txt`), licență **MIT**.

Descrierile structurilor sunt texte originale în limba română, redactate după informațiile din Victor Papilian, *Anatomia omului, vol. I — Aparatul locomotor* (ed. a XI-a) și Frank H. Netter, *Atlas de anatomie a omului*, ediția a 3-a; lucrările tipărite nu sunt reproduse, fiind indicate doar numerele de planșă pentru studiu.
