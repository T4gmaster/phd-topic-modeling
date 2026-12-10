"""Generate a small *synthetic* corpus with the same schema as the real data.

The real corpus (forum posts) cannot be redistributed. These posts are written
from templates – no real user, no real quote – so the pipeline can be run
end-to-end.

    python scripts/make_synthetic_sample.py  ->  data/synthetic_sample.json
"""
from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

THEMES = {
    "sector_ai": [
        "the sector ai keeps building the wrong districts on my planets",
        "i turned off sector automation because it ignores my build plans",
        "sector ai wastes energy credits on useless buildings again",
        "letting the sector ai manage planets saves time but the output is bad",
    ],
    "planetary_automation": [
        "planetary automation finally builds research labs when jobs are free",
        "the new planetary automation designation focus works well for mining worlds",
        "automation toggles per planet are great once you set the designation",
        "planet automation should respect the build queue i set manually",
    ],
    "babysitting": [
        "i spend more time babysitting the ai than playing the game",
        "you have to babysit the automation every few years or it breaks",
        "micromanaging planets is tedious but the ai cannot be trusted",
        "constant babysitting of sectors kills the fun in late game",
    ],
    "trust_patch": [
        "after the latest patch the ai seems much better at managing the economy",
        "the developers fixed the bug where sector ai demolished buildings",
        "patch notes say automation was improved but i still see the same bug",
        "with the update i trust the automation to handle small colonies",
    ],
    "war_fleet": [
        "the ai fleet doomstacks and starves my economy of alloys",
        "fleet automation sends ships into enemy space without support",
        "war score and fleet power matter more than the ai thinks",
        "ai allies never help with the war they asked me to join",
    ],
}
FILLERS = ["honestly", "in my experience", "for me", "imo", "right now", "since release"]


def main(n_posts: int = 400, seed: int = 7) -> None:
    rng = random.Random(seed)
    start = date(2016, 5, 9)
    posts = []
    themes = list(THEMES)
    for i in range(n_posts):
        theme = rng.choice(themes)
        sents = rng.sample(THEMES[theme], k=2)
        text = f"{rng.choice(FILLERS)} {sents[0]}. {sents[1]}."
        offset = rng.randint(0, 8 * 365) if theme != "trust_patch" else rng.randint(5 * 365, 8 * 365)
        posts.append({
            "unique_id": f"syn_{i:04d}",
            "thread_id": f"thread_{rng.randint(1, 60):03d}",
            "date": (start + timedelta(days=offset)).isoformat(),
            "text": text,
            "_synthetic_theme": theme,
        })
    out = Path(__file__).resolve().parents[1] / "data" / "synthetic_sample.json"
    out.write_text(json.dumps(posts, indent=1))
    print(f"wrote {len(posts)} synthetic posts to {out}")


if __name__ == "__main__":
    main()
