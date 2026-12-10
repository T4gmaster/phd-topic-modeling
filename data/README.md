# Data

## Why the research corpus is not here

The study used posts scraped from the public forum of a strategy video game:
1,190,981 posts in 49,919 threads, cleaned to 713,247, filtered to posts about
the game's AI and automation; 3,114 posts entered the automation topic model.
Forum posts are user-generated content, so they are **not redistributed** –
no posts, user names or quotes appear anywhere in this repository.

## Schema

`scripts/run_sweep.py` expects a JSON list of records:

| field | type | required | meaning |
|---|---|---|---|
| `text` | string | yes | raw post text |
| `date` | ISO date | yes | posting date (used for temporal features) |
| `unique_id` | string | no | post identifier |
| `thread_id` | string | no | thread identifier (tested as a feature, not used in the final run) |

## `synthetic_sample.json`

400 template-generated posts with five planted themes (sector AI, planetary
automation, babysitting the AI, patches and trust, fleet AI), produced by
`scripts/make_synthetic_sample.py`. They contain no real content and exist only
so the pipeline and tests run end-to-end. The extra field `_synthetic_theme`
is the ground truth used by the tests.
