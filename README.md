<!-- py-canon:title:start -->
# covered — who gets covered in cable news
<!-- py-canon:title:end -->

`covered` measures **whose voices occupy the news** — at scale, across a
quarter-century of transcripts. It asks a simple question with antitrust tools:
how *concentrated* is news coverage among a small set of elite voices, and has
that changed over time?

Two voices are tracked **separately**, because they answer different questions:

- **(a) Speakers** — who is given a microphone, parsed from `NAME, ROLE:`
  speaker labels. We distinguish turns inside marked video or audio clips
  from turns outside them (called `live` in the tables). The labels alone
  cannot establish whether someone appeared live or was booked as a guest.
- **(b) Cited sources** — third-party individuals quoted or paraphrased in body
  text ("Senator Smith said…"), extracted with NLP.

The ruler is the **Herfindahl–Hirschman Index (HHI)** — the standard measure of
market concentration (sum of squared shares; `1/HHI` = the effective number of
equally-loud voices). It's reported per year alongside top-k share, normalized
HHI, entropy, and distinct-source counts.

First corpus: **CNN, 2000–2025, 336,902 transcript records** (Harvard Dataverse,
`doi:10.7910/DVN/ISDPJU`). The design can be applied to the sister
[notnews](https://github.com/notnews) corpora (Fox, MSNBC, …).

## Headline findings (CNN, 2000–2024)

The [annual coverage table](outputs/tables/coverage_annual.csv) counts 335,296
records in 2000–2025. URLs can repeat. We exclude partial 2025 from the
comparisons below. Each turn by a named speaker classified as an external
guest counts once, regardless of its length. Staff, unknown roles, unnamed
speakers and ambiguous IDs are excluded.

- **Clip turns became more concentrated.** Clip HHI rose from 0.00467 in
  2015 to 0.0212 in 2016 and peaked at 0.0439 in 2018. In 2017–2020 the
  ten leading sources accounted for 28.9–32.7% of clip turns each year.
  Outside marked clips, annual HHI ranged from 0.00084 to 0.00320.
- **Donald Trump led in clips even before taking office.** He led in 2016
  and accounted for 17.8–20.5% of clip turns and 9.6–10.7% of all named
  guest turns annually in 2017–2020. Other leaders included Al Gore in
  2000 and Jodi Arias in 2013.
- **Clips became more common.** Pooling named guest turns across years,
  the share inside marked clips rose from 36.3% in 2000–2009 to 47.7%
  in 2018–2024.

See [concentration by mode](outputs/tables/hhi_speakers_modes.csv) and
[leading sources](outputs/tables/top_sources_annual.csv). The separate
[presidential series](outputs/tables/president_share_annual.csv) matches
the officeholder on the air date. For 2000 the two Clinton labels contribute
101 and 2,191 turns (2,292 of 206,816). The speaker rankings and HHI retain
separate IDs for Bill Clinton and William J. Clinton. For 2001 the annual
rankings cannot separate Clinton turns before and after January 20.
Presidential counts and shares are blank for that year in the checked-in
table. Running `scripts/trend_speakers.py` with the dated transcripts fills
them in.

## Data

The corpus is **not** in this repo — it is access-restricted (research use
only) on Harvard Dataverse, `doi:10.7910/DVN/ISDPJU`, as eight compressed files
(`cnn-1…6.7z`, `cnn-7/8.csv.gz`), 2.5 GB.

```bash
# 1. Request access on Dataverse and get an API token, then:
export DATAVERSE_API_TOKEN=...        # never commit it

# 2. Download + extract all eras into data/raw/ (writes a checksum manifest)
make acquire
```

`acquire` writes `data/reference/manifest.json` recording the requested version (default `LATEST`) and
SHA-256 of every file; `.7z` archives are extracted to CSV by `make acquire` using the 7z CLI.

## Quickstart

```bash
make setup            # Python 3.13+ environment, dependencies and spaCy models
make check            # ruff + Pyright + pytest (run on fixtures, no data needed)
make acquire          # download the corpus (needs DATAVERSE_API_TOKEN)

# full corpus trends -> outputs/tables/
uv run python scripts/trend_speakers.py        # speaker HHI: all / live / clip (regex, minutes)
uv run python scripts/trend_attributions.py    # cited-source HHI, per-year sample (spaCy, ~40 min)
```

## How it works (pipeline)

```
download → parse speakers → extract citations → resolve entities → HHI → figures
 acquire     speakers.py      attribution.py       entities.py      hhi.py  figures.py
```

Every extracted record (a turn or a citation) carries full **provenance** —
parsed show slug, inferred host, dateline, headline/subhead, source URL, and
in-text character offsets — so any count can be traced back to its source
segment and audited. The annual speaker tables report unadjusted counts
and concentration. They do not include uncertainty from extraction errors.
The separate quotation analysis samples transcripts and requires its own run.

## Layout

```
covered/
  src/covered/        # the package (parsing, extraction, resolution, HHI, CLI)
  scripts/            # full-corpus trend drivers (memory-safe, chunked)
  tests/              # unit + golden-file + end-to-end (small spaCy model)
  data/
    raw/              # downloaded corpus            (gitignored)
    interim/ processed/  # parsed tables, registries (gitignored)
    reference/        # alias tables, role/cue lexicons, show map and generated manifest
    validation/       # optional validation labels
  outputs/tables/     # the annual HHI series        (tracked)
  outputs/figures/    # plots                        (gitignored)
```

## Reproducibility

- `uv.lock` records dependencies including the small spaCy fixture model.
  Record the versions of separately downloaded models for citation runs.
- `make check` runs Ruff lint, Pyright and pytest on fixtures.

## Caveats

- The alias table assigns some bare surnames to a frequent speaker. Other
  names depend on the transcript roster and the names in a processing chunk.
- The role lexicon can misclassify CNN contributors as guests. Such errors
  can affect both the rankings and concentration.
- 2025 covers January–March only (2,842 records).
