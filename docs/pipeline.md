# Pipeline and library scripts

What each script does and how it is called. Run the numbered scripts from `src/prepare/`.

## `lib/utils/build_prompts.py`

```text
Build behavioral system prompts for users.

Fetches user behavioral data from Supabase/ClickHouse and stores each prompt
section as a separate column. Prompts can be assembled on-the-fly from any
subset of sections using build_prompt().
```

## `lib/utils/clickhouse_query_utils.py`

```text
Data access layer (withheld).

The original module queries the panel's databases. The queries are not published, because they show
the schema of those databases. Each function keeps its name and signature, so that the calling code
can be read, and raises NotImplementedError.
```

## `lib/utils/prompt_builder.py`

```text
Utility functions for building the text profiles.

All add_* functions wrap their content in XML tags to enable selective filtering.
The full prompt can be filtered using the filter_prompt_sections() function or
the Agent.get_system_prompt() method with exclude_sections/include_sections parameters.

Available XML section tags:
- demographics: Age and gender information
- household: Education, income, family composition, employment, housing
- youtube_categories: Top YouTube content categories
- youtube_topics: Top YouTube content topics
- search_activity: Recent search queries
- youtube_likes: Liked YouTube videos
- youtube_watches: Watched YouTube videos
- top_youtube_channels: Most watched YouTube channels
- tiktok_comments: User's TikTok comments
- top_urls: Most visited domains
- page_titles: Page titles from specific domains
- product_categories: Product browsing categories
- amazon_orders: Amazon order history
- top_apps: Top used Android apps
- ios_apps: iOS app installations
- question: Survey question to answer

Example:
    # Build full prompt with all sections
    prompt = build_full_prompt(
        user_id="12345",
        users=users_df,
        interest_youtube_categories=categories_df,
        interest_youtube_topics=topics_df,
        # ... other data
    )
    
    # Filter to only include specific sections
    filtered = filter_prompt_sections(
        prompt,
        include_sections=['demographics', 'household', 'youtube_categories']
    )
    
    # Or exclude certain sections
    filtered = filter_prompt_sections(
        prompt,
        exclude_sections=['search_activity', 'top_urls']
    )
```

## `src/prepare/01_fetch_survey.py`

```text
Step 1: Fetch Big5 ground truth survey scores.

Fetches the survey responses, filters to participants with a current consent
for this study, processes and scores them,
and stores the result as a parquet file.

Usage:
    python -u 01_fetch_survey.py
```

## `src/prepare/02_build_profiles.py`

```text
Step 2: Subsample profiles_complete.parquet and render text profiles.

Reads raw consumer data from `profiles_complete.parquet` (lists of dicts per
section, all data), keeps the cohort's users, trims each category to the
cohort's window and budget, and renders every section as plain text (German)
using the existing `prompt_builder` helpers.

Which users and how many items per category are *not* decided here — both come
from the cohort in cohorts.yaml, so a run is described in one place. The result
is written per cohort as `profiles_{cohort}.parquet`.

With --from-variant nothing is rendered: the sections of an existing variant file
are copied into further variants. A fresh rendering would draw other search
queries and videos (subsample() is unseeded), so this is how a new variant keeps
the very records the existing variants of its cohort were generated from.

Usage:
    python -u 02_build_profiles.py --cohort main
    python -u 02_build_profiles.py --cohort balanced10 --from-variant ablation_all --variants ablation_only_search,ablation_only_comment
```

## `src/prepare/04_generate_responses_ollama.py`

```text
Step 4: Generate LLM responses for each variant, served by a local Ollama.

The response file does not record which model answered. Do not run two models
for the same cohort, variant and question set: resuming only fills in what is
missing, so the file would end up holding answers from two different models
without recording which is which. A second model gets a variant of its own
(see all_data_gptoss120b in variants.yaml).

Re-running is safe and picks up where the last run stopped: a user is skipped
only once every question of the set has an answer, so a run cut short leaves
gaps that the next run fills.

Which questions are asked comes from --questions:

    b5_15    the 15 hand-written statements in config.py (default), one per
             prompt — the way the responses already on disk were produced
    ipip120  all 120 IPIP NEO items from config.py, five per prompt

A batched prompt puts one question from each Big Five domain to the model at
once and gets five paragraphs back, which are split apart again and stored one
per question, exactly as unbatched answers are. For the 120 items that is 24
requests per user instead of 120. Rendering and splitting both come from
config.py.

How the model answers comes from --mode:

    paragraph  one paragraph of prose per statement, for embedding (default)
    direct     one digit 1-5 per statement — the questionnaire answered
               outright, no text. Same questions, same batching, own output
               file (`__direct` suffix), never embedded.

Requests can be spread over several Ollama hosts to raise throughput. The host
that answered is logged per response, so it can be ruled out as an explanation
afterwards.

Usage:
    python -u 04_generate_responses_ollama.py --cohort main [--variants search] [--limit 10]
    python -u 04_generate_responses_ollama.py --cohort main --questions ipip120
    python -u 04_generate_responses_ollama.py --cohort main --questions ipip120 --mode direct
    python -u 04_generate_responses_ollama.py --cohort main --hosts http://127.0.0.1:11434,http://second-host:11434
```

## `src/prepare/05_embed_responses_ollama.py`

```text
Step 5: Embed LLM response texts using Ollama (qwen3-embedding:8b).

For each variant with responses, embeds one column per question of the chosen
question set using the local Ollama embedding endpoint.

The embedding file does not record which model produced it. Do not run two
embedding models for the same cohort and variant — see the note in main().

--questions must match the set step 4 was run with: it selects both the file to
read and the columns to embed.

Usage:
    python -u 05_embed_responses_ollama.py --cohort main [--variants search]
    python -u 05_embed_responses_ollama.py --cohort main --questions ipip120
```

## `src/prepare/06_assemble_features.py`

```text
Step 6: Assemble final matrices (Big Five targets + Ollama embeddings).

For each variant embedding file, this script aligns users to the survey labels,
flattens every question embedding of the chosen question set, and writes:
  - X: feature matrix
  - y: Big Five targets
  - user_ids: aligned user IDs
  - feature_names: flattened embedding feature names

--questions must match the set steps 4 and 5 were run with. It changes the width
of X: 15 questions x 768 dimensions against 120 x 768.

Usage:
    python -u 06_assemble_features.py [--variants passive_signals,expressed_preferences]
    python -u 06_assemble_features.py --cohort main --questions ipip120
```

## `src/prepare/07a_train_ridge_cv.py`

```text
Step 7: Train Ridge models to predict Big Five traits from embeddings.

Predicts the five domain averages by default, or the six facets of one domain
with `--target facets [--domain N]` — see targets.py for what that switches.

Usage:
    python -u 07_train_ridge_cv.py [--variants passive_signals,expressed_preferences, --folds 5, --alpha 1.0, --seed 42, --pca-components 128]
    python -u 07a_train_ridge_cv.py --cohort main --questions ipip120
    python -u 07a_train_ridge_cv.py --cohort main --target facets --domain N
```

## `src/prepare/08a_optimize_ridge_cv.py`

```text
Step 8: Optimize folds, alpha, and PCA components for Ridge CV.

Searches against the five domain averages by default, or against the six facets
of one domain with `--target facets [--domain N]` — the same switch 07a takes,
so the command this prints can be run as-is.
```

## `src/prepare/09_visualize_ridge_predictions.py`

```text
Step 9: Visualize predicted vs actual Big Five traits.

Outputs, per (cohort, target):
  .store/figures/{slug}_{tag}_{trait}_pred_vs_actual.png   scatter per trait
  .store/figures/metrics_overview_{cohort}_{tag}.png       r and R² per trait
  .store/analysis/metrics_{cohort}_{tag}.md                exact r, R2 and RMSE

And once per `--target facets` run without `--domain`:
  .store/figures/metrics_facets_{cohort}_{model}.png       r and R2, all 30 facets

Both overview figures are dot-and-whisker plots, one row per trait, and they are
drawn bare — no title, no dataset name, no sample size, no footnote. They are
meant to be dropped into the manuscript under a caption that says those things
once. See the "Overview figure style" block below.

--eval-mode decides where a number comes from:
  oof     (default) rerun the cross-validation with the hyperparameters saved in
          the trained model. Those were chosen by step 8 on the same consumers
          the number is scored on, so it is slightly optimistic.
  nested  choose alpha and the PCA width inside every outer fold, by an inner
          cross-validation on that fold's training consumers alone (see the
          "Nested cross-validation" block below), and score the held-out fold
          with that choice. Needs no trained model,
          only the feature file; ridge only. Everything is written under the tag
          `{model}_nested`, next to the 'oof' outputs rather than over them, and
          the choices per fold go to .store/analysis/nested_choices_{cohort}_{tag}.csv.
  train   in-sample fit of the saved model; a diagnostic, not a result.
```

## `src/prepare/11_correlation_by_item_count.py`

```text
Step 11: How the correlation grows with the number of items a prompt carried.

One point is one run — one (cohort, variant) pair — drawn at the item budget the
cohort grants that variant's category and at the correlation its trained model
reaches. Points of the same category are joined into a line, so the figure
answers "what does the tenth, the hundredth, the thousandth search query still
add?".

No model is trained here. Every point comes from a model 07a already wrote
to .store/model, and the models select themselves by name:

    purchase_min200_show10__purchase_ridge.joblib
    purchase_min200_show50__purchase_ridge.joblib
    purchase_min200_show200__purchase_ridge.joblib   -> one 'purchase' line

The metrics themselves are stored nowhere. 07a keeps the fitted model, its
PCA and the target columns, and prints its CV numbers to the console only, so a
number has to be produced here. --eval-mode decides how:

  oof (default)  Rerun the cross-validation each saved model was scored with,
                 taking its own alpha, l1_ratio and PCA width out of the bundle.
                 This reproduces the number that run reported — provided --folds
                 and --seed match the training call — and it is the only mode
                 whose points are comparable between runs.
  saved          Apply the saved model once to the consumers it was fitted on.
                 Cheap, but IN-SAMPLE: the correlation is inflated by overfitting,
                 and the inflation grows as the cohort shrinks and as the
                 regularization weakens. A small cohort then outranks a large one
                 on nothing but its size, and the figure ends up ranking cohorts
                 by how much they overfit. Useful as a diagnostic, misleading as
                 a result.

Either way the runs may differ in consumers and hyperparameters, and the figure
does not correct for that: a difference between two points is "these two runs",
not "this much more data".

--frozen-model removes two of those three differences. It names one training run
(e.g. all_consumers__all_data), and that run's fold models score every point —
no model per run is read, so a run needs only its feature file. Every point then
comes from the same model, with the same hyperparameters, trained on the same
number of consumers; what still differs between the lines is who is in each
cohort. The question changes with it: not "what can be learned from N items of
this type alone" but "what does one model built on full profiles read out of a
profile holding only N items of this type" — a transfer test, and a harder one,
since such profiles lie far from what the model was trained on. Scoring is out of
fold exactly as in 12_shap_datatype_value.py, whose functions are used here: a
consumer who was in the frozen run is scored by the fold that never trained on
them, anyone else by the fit on all rows.

The x axis is the cohort's cap, not what a prompt really carried: a consumer
with fewer items renders fewer.

Outputs:
  .store/figures/{name}.png    one line per category, markers with 95 % CI
  .store/analysis/{name}.csv   the numbers behind the figure, one row per run

Usage:
    python -u 11_correlation_by_item_count.py
    python -u 11_correlation_by_item_count.py --variants search,watch,like,comment,purchase
    python -u 11_correlation_by_item_count.py --model elasticnet --name elasticnet_doses
    python -u 11_correlation_by_item_count.py --variants search,watch,like,comment,purchase         --frozen-model all_consumers__all_data
```

## `src/prepare/12_shap_datatype_value.py`

```text
Step 12: Which data type carries the prediction? Shapley values over data types.

The players are the data types a prompt can contain — search, watch, like,
comment, purchase. A coalition is one variant in variants.yaml: `ablation_all`
holds all five, each `ablation_no_*` holds four. The value of a coalition is the
out-of-fold correlation of the model built from exactly those types, so a
player's Shapley value is the average correlation it adds across the coalitions
it could join.

Why not the `shap` package on the feature matrix: the features are dimensions of
the embedded LLM answers, and every one of them is produced from the *whole*
prompt. No dimension belongs to "search" or to "purchase", so no attribution over
those dimensions — however computed — can be read as a statement about data
types. The type has to be varied in the prompt, which is what the ablation does.

Two modes, chosen automatically:

  exact   Every one of the 2^k coalitions has a run, so the Shapley value is
          computed the way it is defined: the marginal contribution of a type,
          averaged over all orders in which the types could be added.
  loo     Only the full set and the leave-one-out runs exist. Reported instead is
          v(all) - v(all without i): what a type adds *last*, when every other
          type is already in the prompt. Redundant types look worthless there
          (another type already carries their signal) and complementary types
          look better than their Shapley value. It is one term of the Shapley
          average, not a cheaper estimate of it.

Run this on a cohort that requires every type of everyone — `balanced10` does.
Then all coalitions describe the same consumers, and a difference between two of
them is the data type rather than a different sample. The consumers are
intersected across coalitions anyway, and the split is identical everywhere, so
the comparison stays paired all the way into the bootstrap.

Two ways to value a coalition, chosen by --model:

  per coalition   (default) A model is fitted for every coalition, here rather
                  than read from .store/model, with one alpha and one PCA width
                  for all of them: a type must not look valuable because its run
                  happened to be tuned better. The value of a type is what it is
                  worth to a model that may adapt to the types it gets.
  frozen          --model names a training run (e.g. all_consumers__all_data),
                  and its fold models score every coalition without refitting.
                  The value of a type is then what it is worth to ONE model
                  built on full profiles — the transfer question:
                  does a model trained on everything read a profile that
                  lacks a type, and gain from the type being added?
                  The saved bundle is not used for scoring: it is the final fit
                  on everyone, and the coalition consumers were among them, so
                  their survey answers are in it. The fold models are refitted
                  from the run's feature file with the bundle's own recipe, and
                  each consumer is scored by the fold that never saw them; a
                  consumer the run never trained on gets the fit on all rows.

--transfer adds the opposite direction to the per-coalition run, on the same
consumers, folds and recipe: the model fitted WITHOUT a type scores profiles that
contain it, with no refit. For each type i:

  value           v(all) - v(all without i): the type's worth with retraining
  transfer gain   the model without i, scored on all types, minus v(all without i):
                  what the type adds to a model that has never seen it
  retrain gap     v(all) minus the same transfer score: what retraining adds on top
  alone           the model without i, scored on i alone, beside a model fitted on
                  i alone (needs the ablation_only_* runs; left out without them)

Only the feature files (step 06) are required, plus, for --model, that run's
feature file and its step-7a bundle (for alpha and the PCA width).

Outputs:
  .store/figures/{name}.png              contribution per type, and per type x trait
                                         (drawn bare, see figure_style.py)
  .store/analysis/{name}.csv             the contributions with their intervals
  .store/analysis/{name}_coalitions.csv  the value of every coalition that was run
  .store/analysis/{name}_transfer.csv    --transfer: every measure above per type
  .store/figures/{name}_transfer_completeness.pdf/.png
                                         --transfer: % of the full model without
                                         the type, and with it added untrained
  .store/figures/{name}_transfer_alone.pdf/.png
                                         --transfer: % of the full model on the
                                         type alone (needs ablation_only_*)
  {name} is shap_datatype_value_{cohort}, with the question set appended unless it
  is the default, then _frozen_{model} for a frozen run, so no two runs overwrite
  each other.

Usage:
    python -u 12_shap_datatype_value.py
    python -u 12_shap_datatype_value.py --cohort balanced10 --alpha 100 --pca-components 64
    python -u 12_shap_datatype_value.py --questions ipip120 --bootstrap 5000
    python -u 12_shap_datatype_value.py --questions ipip120 --transfer
    python -u 12_shap_datatype_value.py --model all_consumers__all_data
```

## `src/prepare/cohorts.py`

```text
Run definition: which users enter the analysis, and how much of their data.

A cohort answers two questions that belong together, because both determine
how much information a model gets to see:

  require:  the minimum items a user needs to be eligible  (WHO)
  limits:   the items per category rendered into a prompt  (HOW MUCH)

Both are independent of variants.yaml, which decides WHICH sections a prompt
contains. One fixed cohort is used across all variants, so differences in
predictive performance can be attributed to the data category rather than to a
different subsample or a different amount of data.

Counts and caps are both applied to the raw profiles_complete.parquet, within
the same trailing window, so a user who qualifies on N items also has those N
items available in their prompt.

Outputs, per cohort in cohorts.yaml:
  .store/cohorts/{name}.csv    one row per user: category counts, one bool per
                               criterion, and `in_cohort`
  .store/cohorts/{name}.json   resolved definition + N, for reproducibility

Usage:
    python -u cohorts.py                  # build every cohort in cohorts.yaml
    python -u cohorts.py --cohort main    # build a single cohort
    python -u cohorts.py --recount        # discard the cached section counts
```

## `src/prepare/config.py`

```text
Shared constants, paths, and variant definitions for the Big5 data preparation pipeline.

Both question sets live here too — the 15 hand-written statements and the full
IPIP NEO-120 inventory — registered side by side in `QUESTION_SETS` and reached
only through `load_question_set()`. So do the two response modes — a paragraph
per statement, or a single 1-5 score — in `RESPONSE_MODES`, reached through
`load_response_mode()`.
```

## `src/prepare/fig_datatype_value_refit.py`

```text
Value of each data type with one type removed (figure `fig_datatype_value`),
with the intervals of the refitted bootstrap.

Not a pipeline step: it reads one aggregate file and draws it. No
participant-level data is read.

Input   results/typealone_stage2_20261124/review_checks_20261125/
        amendment36_38/amendment36.json, key "unadjusted":
        differences_mean[type]["recentred"] = [loss in mean r, lo, hi] and
        differences_type_domain[type][domain]["recentred"][0] (the 25 losses by
        type and domain). n = 313, ten records per type. The point values are
        those of 12_shap_datatype_value.py (reproduced to 0.000 by Amendment
        36); the interval is the 95% bootstrap over people with the principal
        components and the ridge regression refitted in every draw, centred on
        the estimate (Amendment 36).

Drawing The layout of plot_contributions in 12_shap_datatype_value.py,
        unchanged: left, loss in mean r per removed type with its interval;
        right, the same loss by domain as a matrix. Rows sorted by the loss.

Usage (from src/prepare, like the other figure scripts):
    python3 -u fig_datatype_value_refit.py
Writes manuscript/figures/fig_datatype_value.png (300 dpi).
```

## `src/prepare/fig_pipeline_schematic.py`

```text
Schematic of the feature pipeline (manuscript figure `fig_pipeline`).

Not a pipeline step and not numbered like one: it reads no data and draws a
diagram. It lives here, next to the numbered steps, because it shares
`figure_style` with them — the same Latin Modern face and the same Okabe-Ito
hues as every other figure of the paper.

What the diagram has to get right:

  * A request carries FIVE statements, one from each domain, not one. The 120
    items of the main analysis are 24 requests per participant
    (config.IPIP120_BATCH_SIZE, QuestionSet.batches()).
  * The persona instruction and the profile are the SYSTEM prompt; the request
    to explain the statements is the USER message
    (04_generate_responses_ollama.py, build_prompt / render_question_prompt).
  * The instruction asks the model to "explain your views", in one paragraph
    per statement (config.QUESTION_BATCH_TEMPLATE) — not how it "feels".
  * The 120 x 768 matrix is FLATTENED to 92,160 features before PCA reduces it
    to 64 components (06_assemble_features.py, 07a_train_ridge_cv.py).
  * The pipeline does not end at the components: a ridge regression maps them
    to the five domain and thirty facet scores.
  * The five trace types appear in the manuscript's order, plus the contextual
    summaries the full model also sees.

The drawing shows the MAIN analysis. The trace-type comparison and the
dose-response runs use 15 statements, one per request (15 x 768 = 11,520
features); the caption says so rather than the figure.

Prompts and responses are German in the run and are shown in English. The
response line paraphrases the register of a generated paragraph and quotes no
participant data.

Usage (from src/prepare, like every other script here):
    python -u fig_pipeline_schematic.py
Writes manuscript/figures/fig_pipeline.pdf (vector, the one \includegraphics
uses) and fig_pipeline.png (preview).
```

## `src/prepare/fig_typealone_map.py`

```text
Type-alone map: which domain counts from which data type (figure `fig_typealone_map`).

Not a pipeline step: it reads one aggregate file of the decisive stage-two run
and draws it. No participant-level data is read.

Input   results/typealone_stage2_20261124/final/tier_a.json, key "adj":
        types, r, sim_lo, sim_hi (5 x 5, rows = types, columns = N E O A C),
        cell_counts (5 x 5 bool), q_sim (critical value of the simultaneous band).
        "adj" = partial r beyond age, age^2, female, female x age; point = mean
        over 20 split seeds; band = simultaneous 95% over all 25 cells
        (seed-42 bootstrap, 2,000 draws, people drawn jointly across types),
        with the out-of-fold predictions held fixed (the criterion set in
        advance; 12 cells exclude zero).

        results/typealone_stage2_20261124/review_checks_20261125/
        amendment25_33/amendment30.json, key
        "simultaneous_band_recentred": cells[type][domain] = [r, lo, hi] and
        cells_excluding_zero[type]. Simultaneous 95% band from a bootstrap over
        people that refits the principal components and the ridge regression in
        every draw, centred on the estimate (Amendment 30; nine cells exclude
        zero).

Drawing One small dot-and-whisker panel per domain (columns N E O A C), one row
        per data type. The whisker is the refitted band. Three kinds of cell:
        filled in the domain color with a bold value = the refitted band
        excludes zero (9 cells); open in the domain color = only the band with
        the fit held fixed excludes zero (3 cells); open and grey = neither.
        All panels share one x axis, so positions compare across domains.

Row order: search, comment, purchase, watch, like -- the order of the types'
mean adjusted r, NOT the file's order (search, comment,
like, purchase, watch). Rows are re-indexed by name, so the file order cannot
silently mislabel a row.

n per type (decisive set): search 913, comment 796,
like 819, purchase 813, watch 813.

Usage (from src/prepare, like the other figure scripts):
    python3 -u fig_typealone_map.py
Writes manuscript/figures/fig_typealone_map.pdf (vector) and .png (300 dpi).
```

## `src/prepare/figure_style.py`

```text
The one dot-and-whisker figure the manuscript uses, and the style behind it.

Steps 09 and 12 both draw the same kind of chart: a row per thing, a point per
number, a whisker per interval, zero as the reference line. They share this module
so the two cannot drift — the same blue means Neuroticism in every figure of the
paper, and a change here reaches all of them.

The figures are drawn bare: no title, no dataset name, no sample size, no
footnote. Each goes into the manuscript beside a caption that says those things
once, and a caption repeated inside the image only costs space.

Callers build two things and hand them to `draw_overview`:

  rows    (label, color, bold, group) top to bottom. A changing `group` opens a
          gap and draws a separator; `bold` marks a row as the one that matters —
          a bold label, a heavier point, a heavier whisker.
  series  one entry per line of comparison (a model variant, say), each with
          `values`/`lo`/`hi` arrays per panel key, in row order. One series takes
          the row colors; several are dodged inside their row, colored apart and
          named by a legend.
```

## `src/prepare/targets.py`

```text
What a training run predicts: the five Big Five domains, or the six facets of one.

Steps 7 and 8 take `--target domains|facets [--domain N]`, and this module is the
single place that decides what that means — which survey columns are the targets,
which rows survive, and what the model file is called.

Step 9 rebuilds the same model name when it plots (`resolve_targets()` there), so
the suffix built here is a contract between the two: change it on one side only
and 09 stops finding the model it is meant to draw.

Domain targets come straight out of the feature file's `y`. Facet targets are not
in there at all — they are read from the survey parquet and aligned on the feature
file's `user_ids`, exactly the way 09 aligns them, so a model trained here is
scored there on the same people in the same order.
```
