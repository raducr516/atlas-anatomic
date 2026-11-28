"""Render gallery thumbnails from the live scenes.

Usage (from the project root, with the static server running on :8765):
    python3 -m http.server 8765 &
    python detailed/tools/render_thumbs.py [model_id ...]

Needs Playwright (pip install playwright && playwright install chromium).
Writes detailed/thumbs/<id>.jpg (800×600).
"""
import asyncio
import pathlib
import re
import sys

from playwright.async_api import async_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'thumbs'
BASE = 'http://localhost:8765/detailed/model.html'


def model_ids():
    text = (ROOT / 'models' / 'registry.mjs').read_text(encoding='utf-8')
    return re.findall(r"id: '([^']+)'", text)


async def main(ids):
    OUT.mkdir(exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'])
        page = await browser.new_page(viewport={'width': 800, 'height': 600}, device_scale_factor=1)
        for mid in ids:
            await page.goto(f'{BASE}?m={mid}&thumb=1')
            await page.wait_for_selector('body[data-ready="1"]', state='attached', timeout=180000)
            await page.wait_for_timeout(800)
            await page.screenshot(path=str(OUT / f'{mid}.jpg'), type='jpeg', quality=86)
            print('thumb', mid)
        await browser.close()


if __name__ == '__main__':
    asyncio.run(main(sys.argv[1:] or model_ids()))
