#!/usr/bin/env python3
"""HRA brain structures of the female body carry inverted side labels (the row called "-l / stânga" holds the
geometry that lies on the body's right). Swap the geometry ranges of each mislabelled left/right pair so that
id, name, side and description match the side where the structure really is. Idempotent: it looks at the
actual position (+x = the body's left) and only touches pairs whose two halves are the wrong way round.

A few other clearly lateral pairs (EXTRA) are fixed the same way on both bodies.

Run:  ~/.venvs/atlas/bin/python scripts/fix_female_brain_sides.py [assets/female] [assets]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# other pairs found the wrong way round (both bodies); clearly lateral structures, so the test is unambiguous
EXTRA = {'lateral-temporomandibular-ligament-l', 'superficial-transverse-perineal-muscle-l'}


def main(d: Path) -> None:
    cat = json.loads((d / 'catalog.json').read_text(encoding='utf8'))
    pos = np.memmap(d / 'positions.bin', dtype='<f4', mode='r').reshape(-1, 3)
    rows = {r['id']: r for r in cat['structures']}

    def cx(r):
        return float(pos[r['start']:r['start'] + r['count'], 0].mean())

    swapped = 0
    for rid, left in rows.items():
        if not rid.endswith('-l') or left.get('count', 0) == 0:
            continue
        right = rows.get(rid[:-2] + '-r')
        if not right or right.get('count', 0) == 0:
            continue
        brain = left.get('category') in ('brain', 'organ') and left.get('system') == 'nervous' and 'female' in d.parts
        if not brain and rid not in EXTRA:
            continue
        xl, xr = cx(left), cx(right)
        # the head's midline is not exactly at x = 0, so compare the two halves with each other
        if xl < xr - 0.003:                     # "left" row sits to the right of the "right" row
            for key in ('start', 'count', 'regions'):
                left[key], right[key] = right.get(key), left.get(key)
            swapped += 1
    if swapped:
        (d / 'catalog.json').write_text(json.dumps(cat, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')
    print(f'{d}: {swapped} perechi stânga/dreapta corectate')


if __name__ == '__main__':
    for arg in sys.argv[1:] or [ROOT / 'assets' / 'female', ROOT / 'assets']:
        main(Path(arg).resolve())
