# Personality inference from digital records: analysis code

Code for the manuscript "Diverse digital records yield consistent personality inferences".

## Contents

- `src/prepare/`: the pipeline, in the order of the numbered scripts. It renders a person's records
  as a text profile, has a language model answer questionnaire statements as that person, embeds
  the answers, and fits ridge models to self-reported IPIP-NEO-120 scores. Cohort and variant
  definitions and the figure scripts are in the same folder.
- `src/prepare/resources/`: the German wording of the questionnaire items.
- `lib/prompts/` and `lib/utils/`: the prompt templates and the code that builds the profiles.
- `results/typealone_stage2_20261124/`: the analysis scripts. `code/` holds the comparison of the
  five record types; `review_checks_20261125/` holds one folder per further analysis, numbered
  like the amendments in the Supplementary Information.

## Documentation

- `docs/pipeline.md`: what each pipeline and library script does and how it is called.
- `docs/analyses.md`: the specification of each analysis script.

## Not included

Participant-level data (records, profiles, generated answers, embeddings, predictions, questionnaire
scores) are personal data and cannot be shared publicly; see the manuscript's data availability
statement. The code that queries the panel's databases is withheld: the functions concerned keep
their names and signatures and raise `NotImplementedError`. Everything downstream of the profile
files runs on any data in the same format.

## Setup

```bash
pip install -r requirements.txt
```

## Licence

MIT, see `LICENSE`. `lib/utils/taxonomies/taxonomy.txt` is a third-party product taxonomy under the
MIT licence; see `lib/utils/taxonomies/NOTICE`.
