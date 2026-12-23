# Analysis scripts

The specification of each analysis script: inputs, what is computed, and outputs. Folder names
follow the amendment numbers of the Supplementary Information.

## `results/typealone_stage2_20261124/code/freeze.py`

```text
Everyone (outside the 313) with all 120 answers complete, per type; source
hosted API if complete there, else vLLM (Amendment 2: hosted-API answers win). Writes /mnt/secure/freeze.tsv
(type, user_id, stack). Prints counts only.
```

## `results/typealone_stage2_20261124/code/interaction.py`

```text
Type x trait interaction from overlap_draws.npz (aggregates only; runs locally).

Point = interaction computed from seed-mean r (seeds 0-9). Uncertainty from the
seed-42 paired bootstrap draws; intervals are shifted to the point estimate
(point + quantiles of [draw - seed-42 estimate]) so point and interval agree.

Interaction cell (type t, trait d) in a set of k types:
  r[t,d] - mean_d' r[t,d'] - mean_t' r[t',d] + grand mean   (double-centred)
For a pair this equals +-(spec_a - spec_b)/2; pairs are also reported as the
specificity difference spec_a[d] - spec_b[d] (spec = r - mean of the other four).

Omnibus "no interaction" per set: Wald statistic theta' pinv(Cov_boot) theta,
df = rank of the bootstrap covariance, chi-square p value.
Simultaneous 95% band: max over the cells of |draw - est| / sd (bootstrap
max-statistic), band = point +- q95 * sd.

Usage: python3 interaction.py <dir with overlap_draws.npz/meta>
```

## `results/typealone_stage2_20261124/code/server_analysis.py`

```text
Runs ON THE ANALYSIS SERVER (data only in /mnt/secure tmpfs).

Mode "final": waits for gs://B/freeze/READY (written once every person on the freeze
list is embedded), then:
  1. pulls inputs (analysis_inputs.parquet: ids, five scores, birth year, gender; sha-checked), the
     hosted-API embeddings of the 313 (base313/), and the stage-two embedding units on the freeze list (sha);
  2. assembles per type the step-06 matrices typealone10__ablation_only_<t>__ipip120.npz: X = the 120
     question embeddings (ipip120 order) side by side, y = the five scores, users with complete scores,
     rows sorted by user id; the 313 from base313 (hosted API), stage two from the units (hosted API if
     complete there, else vLLM, as on the freeze list); writes stack.tsv (type, id, gem|vll);
  3. runs typealone_analysis.py (rule document with amendments 1-3: cohorts, non313, gemonly,
     gemonly_non313, stackcov, overlap; Tier A) and interaction.py (Tier B);
  4. pushes aggregates only to gs://B/results/<mode>/ (json/md and the bootstrap-draw npz; no rows).
Mode "dryrun313": the same chain on the 313 only (base313), results to results/dryrun313/.
Usage: python3 server_analysis.py <final|dryrun313>
```

## `results/typealone_stage2_20261124/code/typealone_analysis.py`

```text
Type-alone analysis per block.

Input: step-06 feature files typealone10__ablation_only_<type>__ipip120.npz (each type's
own cohort: everyone with >= 10 records of the type whose answers are complete), the
survey (scores, age, gender).

Per type (own cohort): KFold 5 / PCA 64 in-fold / Ridge 100, out-of-fold predictions for
splits 0-19 (point = mean over splits) and 42 (bootstrap, 2000 draws over people, shifted
to the point). r per trait raw and beyond age, age^2, female, female*age.

Outputs, in the overlap_draws format read by reanalysis_20261120/interaction.py:
  cohorts|<types>       each type on its own cohort (different people per type;
                        independent bootstraps) -> type x trait table, double-centred
                        interaction, simultaneous band, omnibus
  overlap|<types>       the same out-of-fold predictions evaluated only on people who
                        have ALL listed types (paired bootstrap over those people):
                        all five types, and every pair with n >= MIN_OVERLAP
Aggregates only.

Amendment 3 (2026-11-24): with an optional 6th argument, a stack file (tsv: type, user_id, stack in
{gem, vll}), two reporting-only additions are produced beside the decisive sets:
  gemonly|<types>, gemonly_non313|<types>   hosted API answers only (Tier A in tier_a_gemonly.json;
                                            the likes x Agreeableness cell read from gemonly_non313)
  stackcov|<types>                          all people, "adj" also partials out a stack indicator
                                            (1 = vLLM) next to age, age^2, female, female*age
Usage: python3 typealone_analysis.py <features_dir> <survey.parquet> <out_dir> <max_n_per_type|0> <balanced313_ids.txt> [stack.tsv]
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment10_chatgpt_agreement/amend10_agreement.py`

```text
Amendment 10: convergent agreement, built on the unchanged Amendment 6 model (same code path up to the fit).
Transfer to an unseen data type (ChatGPT prompts), rule document Amendment 6. Runs ON THE ANALYSIS SERVER, data in tmpfs only.

1. Assemble the frozen decisive set exactly as the final chain did (freeze list sha 6adc1980..., base313 + stage-two
   units, all sha256-checked): one row per person and type, X = 120 question embeddings x 768, y = five domain scores.
2. Remove every person of the ChatGPT cohort from training, in all types (assert afterwards).
3. One pooled model (PCA 64 fitted on the training rows, Ridge alpha 100), the five types pooled; applied unchanged
   to the ChatGPT profiles (embeddings of the gemma-4-31b-it answers, same questionnaire, same embedding model).
4. Outcome: r of prediction and survey score per trait, raw and beyond age, age^2, female, female x age; primary =
   mean over the five traits (adjusted) with a 95% percentile bootstrap over people (2,000 draws, seed 42).
   Criterion: transfer shown if that interval excludes zero.
5. Benchmarks: the same model on the same people's search and comment profiles (paired differences, same draws);
   the pooled model's cross-validated accuracy per training type (5 folds by person, 20 seeds).
Usage: python3 chatgpt_transfer.py <OUTNAME>     (expects /mnt/secure/ct/chatgpt_emb.npz with ids, qids, E)
Aggregates only to gs://B/results/<OUTNAME>/.
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment11_chatgpt_direct_transfer/a11_embed.py`

```text
Amendment 11: embed the rendered ChatGPT profiles directly (build_prompt(row), as Part 1). Runs on <gpu-vm> (tmpfs).
In: /mnt/secure/a7/chatgpt_profiles.parquet (streamed from the run VM). Out: gs://B/results_amend7/chatgpt/direct_emb.npz
(ids, E[n,768]) + .sha256. Deletes the profile copy afterwards.
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment11_chatgpt_direct_transfer/amend11_direct_transfer.py`

```text
Amendment 11: direct-embedding transfer vs the Amendment 6 LLM reader (same code path for the LLM reader).
Transfer to an unseen data type (ChatGPT prompts), rule document Amendment 6. Runs ON THE ANALYSIS SERVER, data in tmpfs only.

1. Assemble the frozen decisive set exactly as the final chain did (freeze list sha 6adc1980..., base313 + stage-two
   units, all sha256-checked): one row per person and type, X = 120 question embeddings x 768, y = five domain scores.
2. Remove every person of the ChatGPT cohort from training, in all types (assert afterwards).
3. One pooled model (PCA 64 fitted on the training rows, Ridge alpha 100), the five types pooled; applied unchanged
   to the ChatGPT profiles (embeddings of the gemma-4-31b-it answers, same questionnaire, same embedding model).
4. Outcome: r of prediction and survey score per trait, raw and beyond age, age^2, female, female x age; primary =
   mean over the five traits (adjusted) with a 95% percentile bootstrap over people (2,000 draws, seed 42).
   Criterion: transfer shown if that interval excludes zero.
5. Benchmarks: the same model on the same people's search and comment profiles (paired differences, same draws);
   the pooled model's cross-validated accuracy per training type (5 folds by person, 20 seeds).
Usage: python3 chatgpt_transfer.py <OUTNAME>     (expects /mnt/secure/ct/chatgpt_emb.npz with ids, qids, E)
Aggregates only to gs://B/results/<OUTNAME>/.
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment12_outright_placement/amend12_placement_vllm.py`

```text
Amendment 12 on the self-hosted deployment (vLLM, gemma-4-31B-it bf16, thinking on): outright trait placement.
Same user prompt, system message (build_prompt(row)), temperature 0.5 as fixed in the amendment; max_tokens 2,500.
In (tmpfs): /mnt/secure/place/typealone10_ablation_only_<t>.parquet, /mnt/secure/place/ids_<t>.txt (freeze set + 313).
Out: /mnt/secure/place/out/placement_<t>.parquet (answers only). Resumable. Usage: python3 p.py [--test 3] [conc]
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment12_outright_placement/amend12_scoring.py`

```text
Amendment 12 scoring (outright placement), built on the Amendment 7 Part 1 scorer (same assembly, folds, bootstrap,
shifted intervals). Readers: llm (decisive recipe), place (placements as given, no fitted model), place_lin (out-of-fold
linear regression per trait on the five placements, KFold 5, seeds 0-19). Profiles without a valid placement are dropped.
Original header follows.
Amendment 7, Part 1 scoring. Runs ON THE ANALYSIS SERVER (tmpfs /mnt/secure only), aggregates to gs://B/results_amend12/scoring/.

LLM-mediated features: assembled exactly as the decisive chain (freeze.tsv sha 6adc1980..., base313 + stage-two units,
the hosted API wins as on the freeze list). Direct features: results_amend7/p1/emb_<t>.npz (one 768-d vector per profile).
Same people per type (the decisive cohorts). Targets and covariates from analysis_inputs.parquet.

Primary (both readers): KFold 5, seeds 0-19 (point = mean over seeds), PCA 64 in-fold (Gram), ridge alpha 100; r beyond
age, age^2, female, female x age. Bootstrap: seed-42 predictions, 2,000 draws over the union of people (rng 42), joint
across types and readers. Secondary (direct reader only): within each outer training fold, PCA in {none, 64, 128, 256}
x alpha in {0.01, 0.1, 1, 10, 100, 300, 1000} chosen by inner 5-fold CV on mean raw r; same outer splits/bootstrap.
Reported: per type mean adj r (both readers), paired LLM - direct per type and averaged over types; for each reader the
313 contrast (comments + search)/2 - (likes + watch)/2 on the 313 (OOF predictions from the full cohort restricted to the
313; draws over the 313); direct reader 5x5 table and Tier A count (simultaneous band, max-|t|).
Usage: python3 a7_p1_analysis.py
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment13_rank1_deviation/amend13_deviation.py`

```text
Amendment 13: size of the departure from proportionality (rank-one model of Amendment 8). Aggregates only. Run once.
Usage: python3 amend13_deviation.py <overlap_draws.npz> <out.json>
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment14_fullprofile_outright_placement/amend14_fullplace_vllm.py`

```text
Amendment 14: outright placement on FULL profiles (the August profiles_all_consumers_all_data.parquet, N = 2,959),
self-hosted vLLM (gemma-4-31B-it bf16, thinking on, max-model-len 40,960). Request identical to Amendment 12
(system = build_prompt(row), the Amendment 12 question verbatim, temperature 0.5, max_tokens 2,500, one retry on a parse
failure). A profile that does not fit (vLLM rejects prompt + max_tokens > 40,960) is NOT truncated: recorded as nofit.
In:  /mnt/secure/fp/ref/profiles_all_consumers_all_data.parquet (tmpfs only).
Out: answers only, /mnt/secure/fp/out/placement_full.parquet, pushed to gs://B/results_amend14/ every 100 (resumable).
Usage: python3 p.py [--test N]
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment14_fullprofile_outright_placement/amend14_scoring.py`

```text
Amendment 14 scoring: outright placement on the full profiles vs the LLM-mediated reader (Amendment 7 Part 2 recipe:
nested CV, outer seeds 0-4, point = mean; seed-42 bootstrap, 2,000 draws, shifted intervals). Readers: llm (the full-model
features, streamed into tmpfs), direct_full (Part 2 embeddings, descriptive), place (placements as given, nothing fitted),
place_lin (OOF linear regression on the five placements, same folds). People without a valid placement (not fitting the
context, parse failure) are excluded from all readers (counted). Runs ON THE ANALYSIS SERVER. Aggregates only.
Usage: python3 amend14_scoring.py   (A14_LOCAL=1 A14_W=<dir> A14_CODE=<dir> for a synthetic test)
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment15_chatgpt_outright_placement/amend15_placement_vllm.py`

```text
Amendment 15 (ChatGPT prompts, 192 people of Amendment 6; request identical to Amendment 12), copy of the Amendment 12 script with
TYPES = ["chatgpt"] and output in /mnt/secure/place/out15/. Original header: Amendment 12 on the self-hosted deployment (vLLM, gemma-4-31B-it bf16, thinking on): outright trait placement.
Same user prompt, system message (build_prompt(row)), temperature 0.5 as fixed in the amendment; max_tokens 2,500.
In (tmpfs): /mnt/secure/place/typealone10_ablation_only_<t>.parquet, /mnt/secure/place/ids_<t>.txt (freeze set + 313).
Out: /mnt/secure/place/out/placement_<t>.parquet (answers only). Resumable. Usage: python3 p.py [--test 3] [conc]
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment15_chatgpt_outright_placement/amend15_scoring.py`

```text
Amendment 15: outright placement on the 192 ChatGPT profiles vs the transferred LLM reader of Amendment 6 (LLM reader
recomputed with the Amendment 6/11 code path, unchanged up to P_llm). Placement: no fitted model. Original header follows.
Amendment 11: direct-embedding transfer vs the Amendment 6 LLM reader (same code path for the LLM reader).
Transfer to an unseen data type (ChatGPT prompts), rule document Amendment 6. Runs ON THE ANALYSIS SERVER, data in tmpfs only.

1. Assemble the frozen decisive set exactly as the final chain did (freeze list sha 6adc1980..., base313 + stage-two
   units, all sha256-checked): one row per person and type, X = 120 question embeddings x 768, y = five domain scores.
2. Remove every person of the ChatGPT cohort from training, in all types (assert afterwards).
3. One pooled model (PCA 64 fitted on the training rows, Ridge alpha 100), the five types pooled; applied unchanged
   to the ChatGPT profiles (embeddings of the gemma-4-31b-it answers, same questionnaire, same embedding model).
4. Outcome: r of prediction and survey score per trait, raw and beyond age, age^2, female, female x age; primary =
   mean over the five traits (adjusted) with a 95% percentile bootstrap over people (2,000 draws, seed 42).
   Criterion: transfer shown if that interval excludes zero.
5. Benchmarks: the same model on the same people's search and comment profiles (paired differences, same draws);
   the pooled model's cross-validated accuracy per training type (5 folds by person, 20 seeds).
Usage: python3 chatgpt_transfer.py <OUTNAME>     (expects /mnt/secure/ct/chatgpt_emb.npz with ids, qids, E)
Aggregates only to gs://B/results/<OUTNAME>/.
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment16_overlap_agreement/amend16_overlap.py`

```text
Amendment 16 (rule document, Amendments 16 to 21): cross-type agreement by content overlap, in the 313.
Runs ON THE ANALYSIS SERVER (tmpfs /mnt/secure only). Aggregates only (no ids, no text).

Predictions and partialling: exactly Amendment 9 (amend9_crosstype.py, subset "all"): per type, out-of-fold predictions
of the decisive type-alone model (PCA 64, ridge 100, KFold 5, split seeds 0-19) on each type's full decisive cohort
(freeze.tsv sha 6adc1980..., base313 + stage-two units), averaged per person over the 20 splits, restricted to the 313;
residuals on age, age^2, female, female x age. Reproduction check vs results/final/overlap_draws.npz as in Amendment 9.
Overlap: per person and type pair, cosine of the person's two Amendment 7 Part 1 plain-text profile embeddings
(results_amend7/p1/emb_<type>.npz), standardised within pair across the 313.
Primary: Amendment 9 same-trait agreement (correlation of the two types' residual predictions for the same trait),
computed within the lowest-overlap third of each pair (residualised within that third, as the statistic is computed
within the subset), averaged over 10 pairs x 5 traits; bootstrap over people (2,000 draws, seed 42), thirds re-formed
within each draw (tercile cut points of the drawn sample's overlap, so duplicates stay together). Beside it: middle and
highest thirds; Amendment 9 "beyond the self-report" version (self-reported trait also partialled) in the lowest third.
Secondary: slope of the per-person agreement term (product of the two standardised residual predictions) on
standardised overlap, pooled over pairs and traits (OLS with intercept); person-level bootstrap, everything (residuals,
standardisation, overlap standardisation) recomputed within each draw. Intervals: percentiles of the draws (as in
Amendment 9: point and draws come from the same per-person mean predictions; no 20-split shift applies).
Usage: python3 amend16_overlap.py <out.json>
       (A16_LOCAL=1 A16_W=<dir> A16_CODE=<dir with reanalysis.py> for a synthetic test: inputs already in W,
        nothing pulled or pushed, freeze sha not asserted)
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment17_retest/amend17_retest.py`

```text
Amendment 17 (rule document, Amendments 16 to 21): six-month retest. Runs ON THE ANALYSIS SERVER (tmpfs). Aggregates only.

Data: wave-1 and wave-2 IPIP-NEO-120 domain scores (big5_survey.parquet, big5_survey_w2.parquet, streamed from local storage
store into tmpfs); people with complete domain scores in both waves = the pairs of SI Table S5 (n = 472, checked and
reported). Predictions: the full model's stored out-of-fold domain predictions (seed 42, reanalysis_20261110 recipe;
predictions/all_consumers__all_data__ipip120_seed42.csv, the file hh_adjusted.py takes), restricted to people with both
waves. Covariates (age, age^2, female, female x age) from analysis_inputs.parquet (bucket), as in hh_adjusted.py.
Primary: per trait and as the mean over traits, partial r of the prediction with the wave-2 score beyond the same
trait's wave-1 score, age, age^2, female, female x age; 95% bootstrap interval over people (2,000 draws, seed 42).
Only seed-42 predictions are stored (no 20-split point), so intervals are plain percentiles of the draws.
Usage: python3 amend17_retest.py <big5_survey.parquet> <big5_survey_w2.parquet> <pred_domains_seed42.csv> <out.json>
       (A17_LOCAL=1 A17_W=<dir> A17_CODE=<dir with reanalysis.py>: synthetic test, inputs.parquet already in W,
        nothing pulled or pushed)
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment18_no_household_items/amend18_nohh.py`

```text
Amendment 18 (rule document, Amendments 16 to 21): full model in people without household items. Descriptive.
Runs ON THE ANALYSIS SERVER (tmpfs). Aggregates only.

Data: the stored full-model out-of-fold predictions (seed 42, reanalysis_20261110 predictions file, as hh_adjusted.py),
and the household indicator exactly as hh_adjusted.py derives it: the household column of the profile source
(gs://B/inputs/profiles.parquet) -> 02_build_profiles.build_household_df -> the four raw
items add_household_info renders (employment, professional field, housing, online-shopping spending); a person's
headline profile had a household section iff at least one of the four is non-missing (2,109 of 2,959; asserted).
Reported: mean r over the five domains, raw and beyond age, age^2, female, female x age, in people without any household
item, in the others, and the difference (without minus with), 95% bootstrap intervals: 2,000 draws (seed 42) within each
group separately (as the subgroup analyses of reanalysis_20261110 B_main), difference draw by draw; partial r
residualised within each group. Seed-42 predictions only (no 20-split point stored): plain percentile intervals.
Usage: python3 amend18_nohh.py <pred_domains_seed42.csv> <repo_dir> <out.json>
       (A18_LOCAL=1 A18_W=<dir> A18_CODE=<dir with reanalysis.py>: synthetic test, inputs.parquet and profiles.parquet
        already in W, count assertion skipped, nothing pushed)
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment19_equal_tuning/amend19_equal_tuning.py`

```text
Amendment 19 (same tuning for every reader; rule document, Amendments 16 to 21).
Runs ON THE ANALYSIS SERVER (tmpfs /mnt/secure only); one aggregate JSON (no ids) to gs://B/results_amend19/amendment19.json.

Set 1, the frozen decisive ten-record set (freeze.tsv sha 6adc1980...; assembly exactly as a7_p1_analysis.py /
amend12_scoring.py: stage-two units + base313, the hosted API wins as on the freeze list; same people per type; outer KFold 5,
split seeds 0-19, point = mean over seeds; bootstrap 2,000 draws over the union of people, rng 42, joint across types and
readers; intervals shifted to the point = point + percentiles(draw - seed-42 estimate)). Readers, all recomputed here
so that every paired difference uses identical draws:
  llm           LLM-mediated reader, fixed recipe (PCA 64 in-fold, ridge alpha 100)  = decisive analysis (PRIMARY)
  llm_tuned     LLM-mediated reader, nested tuning exactly as the tuned direct reader of Amendment 7: within each outer
                training fold, components none/64/128/256 x alpha 0.01/0.1/1/10/100/300/1000 chosen by an inner 5-fold CV
                (KFold, same seed as the outer split) on mean raw r over the five traits
  direct        direct embedding (Amendment 7 Part 1), fixed recipe
  direct_tuned  direct embedding, the same nested tuning (= Amendment 7 secondary)
  place         outright placement (Amendment 12), nothing fitted
Reported: per type and averaged over types, mean r beyond age, age^2, female, female x age for every reader; paired
differences llm_tuned - direct_tuned and llm_tuned - place (per type and averaged); descriptive rows with tuned settings:
the 313 contrast (comments + search)/2 - (likes + watch)/2 on the 313 (OOF predictions from each type's full cohort
restricted to the 313; draws over the 313, rng 42) and the Tier A count (simultaneous 95% band over the 25 cells,
max-|t|, as the decisive tier_a).

Set 2, the ChatGPT transfer (Amendment 6/11 code path: one pooled model on the frozen set's five types with every person
of the 192 removed from training; applied unchanged to the 192). Readers: llm (Amendment 6), llm_tuned (the Amendment 11
secondary procedure applied to the LLM features: grid chosen by 5-fold CV by person inside the training people only,
fold = rng(0) permutation of the training people mod 5), direct and direct_tuned (Amendment 11), place (Amendment 15).
One fitted model per reader, so intervals are percentile intervals of the 2,000 draws (rng 42) as in Amendments 11/15.
Paired differences llm_tuned - direct_tuned and llm_tuned - place on the same people and draws.

Stored values (a7_p1_shifted.json, amendment11.json, amendment12.json, amendment15.json) are NOT used as inputs; they are
listed under "stored_values_for_check" and compared with the recomputed values in "reproduction_check".
Usage (analysis server):  python3 amend19_equal_tuning.py
Local synthetic test:  A19_LOCAL=1 A19_W=<dir made by synth_inputs.py> A19_CODE=<dir with reanalysis.py> python3 amend19_equal_tuning.py
Env: A19_NPROC (default: all cores) worker processes.
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment20_type_ranking_without_313/amend20_without313.py`

```text
Amendment 20 (rule document, Amendments 16 to 21): type ranking without the 313. Descriptive.
Runs ON THE ANALYSIS SERVER (tmpfs) by rule; it reads aggregate stored draws only (no participant-level file).

Data: the stored decisive predictions' accuracies, results/final/overlap_draws.npz (typealone_analysis.py;
20 splits + seed-42 draws, 2,000, rng 42):
  non313|search+comment+like+purchase+watch|<t>|adj_*   each type's decisive cohort model (out-of-fold predictions from
      the full cohort) evaluated on cohort members outside the 313; ONE bootstrap over the union of those people, joint
      across types (per-type n: search 600, comments 483, likes 506, purchases 500, watch 500);
  overlap|search+comment+like+purchase+watch|<t>|adj_*  the same predictions on the 313 (paired bootstrap over the 313).
Reported:
 (1) per type, mean partial r beyond age, age^2, female, female x age among cohort members not in the 313 (point = mean
     over splits 0-19; interval shifted: point + percentiles(draw - seed-42 estimate)) and the ranking;
 (2) the contrast (comments + search)/2 - (likes + watch)/2 among them, unpaired (different people per type), from the
     stored joint draws, shifted;
 (3) per type, weighted estimate w*r(313) + (1-w)*r(rest), w = share of the 313 among all eligible people of the type
     (>= 10 records of the type in the type-alone rendering; counts from the render of results_amend7/p1/checks.json
     "produce": profiles per type, of which 313 balanced and others_ge10 the rest). Interval: weighted combination of
     the shifted deviations of the two (independent) draw sets. Comments: no weighting (everyone eligible is in its
     cohort, 313 + 483 = 796); its decisive cohort value is given instead.
Usage: python3 amend20_without313.py <out.json>
       (A20_LOCAL=1 A20_W=<dir>: overlap_draws.npz and p1_checks.json already in W; nothing pulled or pushed)
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment21_refit_inference/amend21_refit_inference.py`

```text
Amendment 21 (inference with refitting; rule document, Amendments 16 to 21).
Runs ON THE ANALYSIS SERVER (tmpfs /mnt/secure only); one aggregate JSON (no ids) to gs://B/results_amend21/amendment21.json.
Set: the frozen decisive set (freeze.tsv sha 6adc1980...; assembled exactly as a7_p1_analysis.py / amend12_scoring.py),
fixed recipe (KFold 5, split seeds 0-19, PCA 64 fitted in-fold, ridge alpha 100), partial r beyond age, age^2, female,
female x age.

(i) Permutation test. For each type, the self-reports and the covariates are permuted together across the people of that
type's cohort; features and fold assignments stay fixed. Because the components are unsupervised, the out-of-fold
prediction of split s is linear in the targets, P_s = M_s y, with M_s the fold-wise ridge operator on the in-fold PCA-64
scores (built from the same eigendecomposition as reanalysis.oof; checked to reproduce it). Every permutation is
therefore an exact refit: P_s = M_s y[pi]. Statistic = the decisive statistic, mean over the 20 splits of the partial r,
for the 25 type x trait cells and the five type means (mean over traits). One-sided p = (1 + #{T* >= T}) / (N + 1).
Permutation b of type t uses rng = default_rng([42, type index, b]) (independent of the number of workers).
The count of cells below the decisive rule's level is reported beside the rule's 12 (tier_a.json, adjusted): the rule's
level is a simultaneous 95% band over the 25 cells (familywise .05, max-|t|), so the primary count uses familywise
one-sided p values from the single-step max-T permutation distribution (cells standardised by their permutation mean and
SD; max over the 25 cells within permutation index b); the Bonferroni count (raw one-sided p < .05/25) is given beside it.

(ii) Bootstrap with refit. People are redrawn jointly over the union of the five cohorts (draw b = row b of
default_rng(42).integers(0, n_union, (n, n_union)), i.e. the first rows of the published draws); in every draw and type the
folds are rebuilt on the drawn people with duplicates kept together (KFold(5, shuffle, random_state=42) over the distinct
drawn people; every copy of a person goes to that person's fold), PCA 64 and ridge are refitted. Statistics: the five type
means and the same-people 313 contrast (comments + search)/2 - (likes + watch)/2 on the drawn members of the 313
(predictions from each type's full drawn cohort). Interval = point + percentiles(draw - seed-42 estimate) (decisive
convention); reported: the ratio of interval widths, refit / published (published = results/final/overlap_draws.npz:
sets "cohorts|..." for the type means and "overlap|search+comment+like+purchase+watch" for the 313 contrast).

The number of draws (and permutations) is stated BEFORE computing: run --time-probe first; it measures the analysis server rate and
prints the projected time for 1,000 draws / 10,000 permutations and the largest draw count that fits about one hour. The
run mode then takes --draws N and --perms N explicitly (both are recorded in the JSON).
Usage (analysis server):
  python3 amend21_refit_inference.py --time-probe
  python3 amend21_refit_inference.py --perms 10000 --draws <N stated from the probe>
Local synthetic test: A21_LOCAL=1 A21_W=<dir made by synth_inputs.py> A21_CODE=<dir with reanalysis.py> python3 ...
Env: A21_NPROC (default: all cores). Assembled matrices (Gram matrices, targets, covariates, integer positions; no ids)
are cached in <W>/a21_cache/ so that the probe and the run assemble only once; delete <W> after the run.
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment22_equal_selection/amend22_scoring.py`

```text
Amendment 22 scoring (equal-selection check; rule document "Amendment 22").
Runs ON THE ANALYSIS SERVER (tmpfs /mnt/secure only); one aggregate JSON (no ids) to gs://B/results_amend22/scoring/amendment22.json.

Decisive set assembled exactly as a7_p1_analysis.py / amend19 / amend21 (freeze.tsv sha 6adc1980..., stage-two units +
base313, the hosted API wins as on the freeze list). For search and watch, the 313's features are REPLACED by the features of the
re-rendered latest-ten profiles (results_amend22/es_<t>_emb.parquet, step-05 format: index user_id, columns <q>_emb, 768
each), converted to the decisive layout: questions in the order sorted by the number after the last "q" (as the decisive
chain), each 768-d vector float32, concatenated (120 x 768 = 92,160 features per profile). Everyone else in each cohort
keeps the frozen features. Fixed recipe (KFold 5, split seeds 0-19 and 42, PCA 64 in-fold, ridge alpha 100) on each type's
full cohort; evaluation on the 313 exactly as the published "overlap|search+comment+like+purchase+watch" set: people with
all five types in sorted-id order, partial r beyond age, age^2, female, female x age; point = mean over seeds 0-19;
bootstrap = ra.boot_idx(313) (rng 42, 2,000 draws; the same draw indices as the published overlap set), interval =
point + percentiles(draw - seed-42 estimate). The "old" values are recomputed with the frozen features and asserted to
reproduce results/final/overlap_draws.npz (points, seed-42 estimates, draws). Comments, likes (and purchases) are
unchanged: their 313 predictions are the published ones (recomputed identically, asserted).
Reported: per re-rendered type new vs old mean adj r and per trait, paired difference new - old; the same-people contrast
(comments + search)/2 - (likes + watched)/2 with the re-rendered types beside the published one; the reading by the rule.
Usage (analysis server):  python3 amend22_scoring.py
Local synthetic test: A22_LOCAL=1 A22_W=<dir made by synth_inputs.py> A22_CODE=<dir with reanalysis.py> python3 amend22_scoring.py
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment22_equal_selection/es_embed_par.py`

```text
Same call and checkpoint layout as embed_resumable.py (embed mode), questions distributed over 4 Ollama servers (one per GPU).
ollama.Client(host).embed(model="qwen3-embedding:8b", input=text, dimensions=768), one text per call, empty -> "".
Usage: python3 es_embed_par.py <type> <answers.parquet> <ckpt_dir> <host1,host2,...> [threads_per_host]
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment22_equal_selection/es_newest.py`

```text
Newest-first check, all 313: rendered ten (after the 2 header lines) equal the ten newest timestamped items in the window.
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment22_equal_selection/es_render.py`

```text
Render big-5 profiles with a pinned 'now' and seeded sampling (analysis server, /dev/shm only).

Wraps src/prepare/cohorts.py and 02_build_profiles.py WITHOUT editing them:
- datetime.now() in both modules is pinned to --date (window cutoff and the
  recency weights of search/watch sampling),
- random.Random() in 02 is replaced by Random instances drawn from one master
  RNG seeded with --seed (deterministic given the same input and order),
- the source is read once, only the columns ablation profiles need.

Modes (aggregates only are written; no user ids, no record text):
  validate  --dates d1,d2,...  compare with the August files in --ref-dir:
            (a) per-user section counts vs his _section_counts_365d.csv,
            (b) our balanced10 cohort vs his balanced10.csv,
            (c) render ablation_all for HIS 313 and compare like/comment/purchase
                sections character by character,
            (d) at the best date: share of his search/watch lines in our window pool.
  render    --date d --seed s: balanced10 (ours) ablation_all + only_<type> via
            derive_variants, and everyone with >= 10 records per type
            (ablation_only_<type>, limit 10); report counts and prompt lengths.

Usage (inside the copied repo on the analysis server):
  python3 render_pinned.py validate --repo /dev/shm/big5/repo/big-5 --ref-dir /dev/shm/big5/ref       --dates 2026-05-18,2026-08-10,2026-08-20 --seed 20261120 --out /dev/shm/big5/out/val.json
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment24_crossreader/amend24_crossreader.py`

```text
Amendment 24: cross-reader agreement in the 313. Runs ON THE ANALYSIS SERVER (tmpfs); aggregates only.

Readers per person, type and trait (the 313 of the balanced cohort):
  R1 llm     questionnaire reader, fixed recipe (PCA 64, alpha 100): per-person mean over split seeds 0-19 of the
             out-of-fold predictions from each type's decisive cohort model (exactly as Amendment 9, subset "all")
  R2 direct  tuned plain-embedding reader (Amendment 7 Part 1 embeddings, nested tuning exactly as Amendment 19
             "direct_tuned"), out of fold in each type's decisive cohort, per-person mean over split seeds 0-19
  R3 place   outright placements (Amendment 12), used as given
Agreement (as Amendment 9): residualise on age, age^2, female, female x age within the 313; correlation across people.
  within reader: same trait, 10 unordered type pairs; across readers: 20 ordered type pairs (A != B)
  comparison: different traits on the same type pairs; same minus different
  beyond the self-report: self-reported trait also partialled out; expected value if only via the self-report
  ratio: across / sqrt(within_a * within_b), reported only if both within intervals exclude zero
Covariate part (R1): covariate list fixed from availability counts (>= 80% of the 313) BEFORE any agreement is computed.
Intervals: percentile intervals of 2,000 bootstrap draws over people (seed 42), as Amendment 9.

Usage (analysis server):  python3 amend24_crossreader.py
Local synthetic test:  A24_LOCAL=1 A24_W=<dir made by synth_inputs.py> A24_CODE=<dir with reanalysis.py> python3 amend24_crossreader.py
Env: A24_NPROC (default: all cores).
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment25_33/a2533_main.py`

```text
Amendments 25 to 29 and 31 to 33 (rule document, "Amendments 25 to 33").
Runs ON THE ANALYSIS SERVER (tmpfs /mnt/secure only). Writes one aggregate JSON per amendment (no ids, no text, no per-person
rows) to <W>/out/amendment<k>.json and, on real data, to gs://B/results_amend25_33/. Amendment 30 is amend30_refit.py.

Common to all parts (rule preamble): partial r beyond age, age^2, female, female x age; 95% percentile intervals of a
bootstrap over people (2,000 draws, seed 42, ra.boot_idx); type-alone predictions = the decisive ones (frozen set,
freeze.tsv sha 6adc1980..., PCA 64, ridge 100, KFold 5, split seeds 0-19), out of fold in each type's full decisive
cohort, per person the mean over the 20 splits (as Amendment 9). Assembly verbatim from amend24_crossreader.py.

Per part (details in the rule; implementation choices are stated in each JSON under "implementation"):
 25 R1 agreement across types in the 313 beyond (a) household fields, (b) text proxies, (c) both.
 26 5 x 5 agreement matrices within and across the readers R1 (questionnaire reading), R2 (tuned plain embeddings,
    nested tuning verbatim from Amendment 19/24), R3 (outright placements, Amendment 12).
 27 shared component across types and the wave-2 questionnaire beyond wave 1 (gate n >= 150).
 28 accuracy per character: (i) decisive convention (point = mean over the 20 splits; interval = point +
    percentiles(draw - seed-42 estimate) on the decisive joint draws over the union, regenerated with default_rng(42)
    as in Amendment 21, median recomputed per draw); 313 contrast of the ratios as the published 313 contrast;
    (ii) median split within each cohort.
 29 (i) stored values only; (ii) cohort members meeting the dose-response entry threshold (counts from the profile
    source, a2533_text.py).
 31 (i) comments vs search queries per domain and per facet (Amendment 5 F-A facet predictions), simultaneous bands;
    (ii) ChatGPT vs search / comments (pooled Amendment 6 model, verbatim from chatgpt_transfer.py).
 32 ChatGPT predictions by profile length.  33 questionnaire data quality.
Simultaneous 95% band (31): max-|t| over the components of the bootstrap deviations from the point
(q = 95th percentile of max_j |draw_j - point_j| / SD_j; band = point +/- q SD_j), as the decisive band.

Inputs in <W> (real run: pulled from the bucket unless marked local):
  inputs.parquet freeze.tsv units.txt base313/ u*.npz (emb units) d_<t>.npz (Amendment 7 p1) pl_<t>.parquet (Amendment 12)
  chatgpt_emb.npz placement_chatgpt.parquet (Amendment 15) overlap_draws.npz (results/final)
  text.parquet hh.pkl (a2533_text.py, tmpfs)
  local: big5_survey.parquet big5_survey_w2.parquet pred_seed42.csv (reanalysis_20261110 full-model seed-42 OOF)
       tier_a.json correlation_by_item_count.csv facets_facets.json (aggregates)
Usage (analysis server): python3 a2533_main.py [parts, e.g. 25,26]      (default: all)
Local synthetic test: A2533_LOCAL=1 A2533_W=<dir from make_synth_2533.py> A2533_CODE=<dir with reanalysis.py> python3 a2533_main.py
Env: A2533_NPROC (default all cores).
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment25_33/a2533_text.py`

```text
Amendments 25, 28, 29 (rule document, Amendments 25 to 33): per-person text measures, record counts and household
fields. Runs ON THE ANALYSIS SERVER (tmpfs /mnt/secure only). Writes per-person intermediates ONLY to tmpfs (<W>/text.parquet,
<W>/hh.pkl) for a2533_main.py, and one aggregate JSON of checks (<W>/a2533_text_checks.json; no ids, no text).

1. Render: render_pinned.py produce (date 2026-08-20T14:12:08, seed 20261120, the 313 sorted), exactly the call of
   Amendment 7 Part 1 (p1_render_embed.py), which reproduced the generation's profiles (order_comment sha check;
   Amendment 22 gate 313/313 identical). Acceptance: every (type, person) of the frozen set and every one of the 313 is
   rendered; order files start with the 313 sorted; median len(build_prompt(row)) over frozen set + 313 per type equals
   the Amendment 7 Part 1 check values (639, 749, 1176, 1283, 1152). If any check fails, nothing is written.
2. Text measures per person and type, on the record text the reader saw (the fixed introductory sentence and the
   section heading removed): the type's sections of the profile row; per section the first line (its heading) is
   dropped. Character-count definition: the variant whose cohort medians reproduce the stored medians of
   cohort_textvolume/review_checks.json (search 363, comments 474, likes 900, purchases 1,009, watched 876) is used;
   variants (fixed here, before anything is computed): v1 body lines joined by "
" across sections; v2 body lines
   joined by "
" with the record numbering ("1. ") removed; v3 the sections as rendered (headings kept), joined by
   "

". If none reproduces all five medians, v1 is used and a deviation is recorded. Text proxies (Amendment 25 b)
   are always computed on v1 text: log characters, English share among the listed function words (lower-cased runs of
   letters), Unicode category P marks per 100 characters.
3. Record counts per person and type in the 365-day window before the dose-response cohorts' build time
   (2026-08-11T16:08:22, earlier_results/cohorts/*_min*_show10.json built_at), from the profile source with
   cohorts._count_items (Amendment 29 ii); concordance with the stored counts and entry flags of those cohort files.
4. Household fields: build_household_df(profile source household column), as hh_adjusted.py (Amendment 25 a).
Usage: python3 a2533_text.py            (env A2533_W, A2533_REPO, A2533_COH: dirs; A2533_LOCAL=1 synthetic test)
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment25_33/amend30_refit.py`

```text
Amendment 30 (rule document, Amendments 25 to 33): refitted intervals for all 25 cells. Runs ON THE ANALYSIS SERVER (tmpfs).
Scheme: exactly the bootstrap with refitting of Amendment 21 (ii) (amend21_refit_inference.py; assembly, operators,
draws and job_boot copied verbatim below): the first 1,000 of the published draws (default_rng(42) over the union),
people redrawn jointly across types, folds rebuilt per draw and type on the distinct drawn people (KFold 5, shuffle,
random_state 42) with duplicates kept together, PCA 64 and ridge 100 refitted. No permutations (Amendment 21 (i) is
unchanged and gives the 12 counting cells). Kept per draw: the 25 cells, the five type means and the 313 contrast.
Intervals for every cell, type mean and the contrast:
  plain      = the convention of Amendment 21: point + percentiles(draw - seed-42 estimate) (the five type means and the
               contrast must reproduce amendment21.json intervals_refit to 1e-4);
  recentred  = point + percentiles(draw - mean of the draws).
Simultaneous 95% band over the 25 cells: q = 95th percentile over draws of max over cells |draw - mean| / SD, band =
point +/- q SD (recentred); number of cells whose band excludes zero, beside the permutation count of Amendment 21 (12).
Usage: python3 amend30_refit.py --draws 1000
Local synthetic test: A30_LOCAL=1 A30_W=<dir made by synth_inputs.py> A30_CODE=<dir with reanalysis.py> python3 amend30_refit.py --draws 20
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment36_38/a36_loo_refit.py`

```text
Amendment 36 (rule document, "Amendments 36 to 38"): refitted intervals for the
leave-one-out figure. Runs ON THE ANALYSIS SERVER (tmpfs /mnt/secure). Writes one aggregate JSON (no ids, no per-person rows).

Data: the 120-item balanced files balanced10__ablation_{all,no_<type>}__ipip120.npz (X 313 x 92,160, y, user_ids),
as read by src/prepare/12_shap_datatype_value.py, which produced the published values.
1. Reproduction (published recipe, verbatim from 12_shap_datatype_value.py): consumers intersected and sorted;
   KFold(5, shuffle, random_state 42); sklearn PCA(64, random_state 42) fitted in the fold; Ridge(alpha 100); pooled
   out-of-fold predictions; value = unadjusted mean r over the five domains; difference = all minus no_<type>; paired
   2,000-draw bootstrap (default_rng(42), batches of 250, np.quantile 2.5/97.5). Must reproduce the stored
   shap_datatype_value_balanced10_ipip120.csv (contribution, ci_lo, ci_hi for all five types) to 0.001; else stop.
2. Refit bootstrap: the first 1,000 of those 2,000 draws; the same people in all six conditions of a draw; folds rebuilt
   on the distinct drawn people (KFold(5, shuffle, random_state 42)), copies of a person in one fold; PCA 64 (exact,
   via the Gram matrix, ra.pca_scores) and Ridge(alpha 100) refitted in every draw and condition. Kept per draw: the
   six condition means, the five differences in mean r, the 25 type x domain differences, unadjusted and beyond age,
   age^2, female, female x age (residualised within the drawn sample).
Intervals: plain = percentiles of the refit draws; recentred = point + percentiles(draw - mean of draws); fixed-fit =
the published paired bootstrap (fits held fixed). Point = the published-recipe value.
Usage: python3 a36_loo_refit.py   (env A36_W, A36_REF, A36_INPUTS, A36_CODE, A36_NPROC)
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment36_38/a37_nohh_facets.py`

```text
Amendment 37 (rule document, "Amendments 36 to 38"): the full model by domain and facet in people without household
items. Descriptive. Runs ON THE ANALYSIS SERVER (tmpfs). One aggregate JSON (no ids).

Data: the stored full-model out-of-fold predictions of Amendment 18 (reanalysis_20261110 predictions,
all_consumers__all_data__ipip120_seed42.csv: domains) and the stored facet predictions of the same recipe
(all_consumers__all_data__ipip120_facets_seed42.csv: 30 facet targets and OOF predictions; fixed recipe PCA 64, ridge
100, KFold 5 seed 42, fitted on all 2,959; nothing is fitted within a group). Household indicator exactly as Amendment 18
(amend18_nohh.py): build_household_df(profile source household column), at least one of the four rendered items.
Check first: Amendment 18 reproduces to 1e-4 (raw 0.351 / 0.375, beyond age and gender 0.285 / 0.301; stored
amendment18.json values 0.3510, 0.3749, 0.2852, 0.3010). Else stop.
Reported: for the 850 and the 2,109, per domain (5) and facet (30): raw r and partial r (age, age^2, female, female x
age, residualised within group), 95% bootstrap intervals (2,000 draws, seed 42, ra.boot_idx within each group), and
the difference without minus with, draw by draw (groups drawn separately). Count of the 35 differences whose interval
excludes zero (raw and partial) beside 1.75. Full-sample domain values of this recipe vs the printed figure values.
Usage: python3 a37_nohh_facets.py <repo_dir>   (env A37_W, A37_CODE)
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment36_38/a38_references.py`

```text
Amendment 38 (rule document, "Amendments 36 to 38", and its implementation note): how often a generated answer takes
up words of the person's own records. Descriptive. Runs ON THE ANALYSIS SERVER (tmpfs); no paragraph, record or word list
leaves it; one aggregate JSON.

Data (implementation note): the decisive type-alone answers that are still stored, i.e. the frozen vLLM sets with all
120 answers non-empty in gs://B/gen/gen-a100-{4,5}/typealone10__ablation_only_<t>__ipip120_vllm.parquet; the frozen
ten-record profiles re-rendered with render_pinned.py produce (date 2026-08-20T14:12:08, seed 20261120), the render
accepted in Amendments 25 to 33 (checked again here: the Amendment 7 full-prompt medians).
Tokens: casefold, runs of letters/digits (every other character splits), keep length >= 5 (variant: >= 7) with a letter.
Record words: tokens of the type's sections of the profile row with each section's first line (its heading) removed;
the intro section is not included. Removed from each paragraph: the tokens of its statement and of the fixed prompt
text (the intro section, the type's section heading lines, and the user-message template of the batch with the
statements left empty). Own = shares >= 1 remaining token with own record words; baseline = with the record words of
the next person of the same type in the order of the type's order file among the analysed people (last -> first).
Bootstrap over people, 2,000 draws, seed 42 (ra.boot_idx); a person's 120 paragraphs and baseline partner stay together.
Spearman per type over the 30 facets: specific reference rate vs the facet's type-alone accuracy beyond age, age^2,
female, female x age of the decisive predictions (decisive recipe on the frozen embeddings, full decisive cohort, mean
over split seeds 0-19 of the per-split partial r), n = 30, no test.
Usage: python3 a38_references.py   (env A38_W, A38_CODE, A38_REPO, A38_PROF, A38_SURVEY)
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment7_direct_embedding/a7_p1_analysis.py`

```text
Amendment 7, Part 1 scoring. Runs ON THE ANALYSIS SERVER (tmpfs /mnt/secure only), aggregates to gs://B/results_amend7/p1_results/.

LLM-mediated features: assembled exactly as the decisive chain (freeze.tsv sha 6adc1980..., base313 + stage-two units,
the hosted API wins as on the freeze list). Direct features: results_amend7/p1/emb_<t>.npz (one 768-d vector per profile).
Same people per type (the decisive cohorts). Targets and covariates from analysis_inputs.parquet.

Primary (both readers): KFold 5, seeds 0-19 (point = mean over seeds), PCA 64 in-fold (Gram), ridge alpha 100; r beyond
age, age^2, female, female x age. Bootstrap: seed-42 predictions, 2,000 draws over the union of people (rng 42), joint
across types and readers. Secondary (direct reader only): within each outer training fold, PCA in {none, 64, 128, 256}
x alpha in {0.01, 0.1, 1, 10, 100, 300, 1000} chosen by inner 5-fold CV on mean raw r; same outer splits/bootstrap.
Reported: per type mean adj r (both readers), paired LLM - direct per type and averaged over types; for each reader the
313 contrast (comments + search)/2 - (likes + watch)/2 on the 313 (OOF predictions from the full cohort restricted to the
313; draws over the 313); direct reader 5x5 table and Tier A count (simultaneous band, max-|t|).
Usage: python3 a7_p1_analysis.py
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment7_direct_embedding/a7_p2_analysis.py`

```text
Amendment 7, Part 2 scoring (full model). The full version only (the five-types version is not run). Runs ON THE ANALYSIS SERVER (tmpfs). Aggregates to gs://B/results_amend7/p2_results/.

Readers on the same 2,959 people and the same folds: llm (the LLM-mediated features, all_consumers__all_data__ipip120),
direct_full (embedding of the full August profile), direct_five (same profiles with contextual summaries and household
removed). Nested CV as in the main analysis: outer KFold 5; inside each training fold the number of components
(none, 64, 128, 256) and alpha (0.01 ... 1,000) are chosen by inner 5-fold CV on mean raw r over the five domains.
PCA-ridge is computed exactly from one eigendecomposition of the centred training Gram matrix per fold (identical to
PCA on the training rows + sklearn Ridge with intercept). Outer split seeds 0-4 (point = mean) and 42 (bootstrap,
2,000 draws over people, seed 42). Outcomes: mean r raw and beyond age, age^2, female, female x age, per trait; paired
differences llm - direct_full, llm - direct_five, direct_full - direct_five.
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment7_direct_embedding/p1_render_embed.py`

```text
Amendment 7, Part 1: render the type-alone profiles again and embed them directly. Runs ON <gpu-vm> (tmpfs).

1. render_pinned.py produce (date 2026-08-20T14:12:08, seed 20261120, the balanced ids from base313) -> per type
   typealone10_ablation_only_<t>.parquet + order_<t>.txt, exactly as for generation.
2. Acceptance: every (type, person) of the frozen decisive set (freeze.tsv sha 6adc1980...) and every one of the 313
   is present; the order files start with the 313 sorted; order_comment.txt equals the copy kept on the run VM
   (sha256 compare).
3. Text = build_prompt(row), i.e. the profile text the LLM received as its system message (fixed framing, identical for
   everyone, plus the ten records); no questionnaire item. One ollama.embed call per profile (qwen3-embedding:8b,
   dimensions=768), as the answers were embedded.
4. Writes per type gs://B/results_amend7/p1/emb_<t>.npz (ids, E[n,768]) + .sha256, and p1/checks.json. No text leaves.
Usage: python3 p1_render_embed.py
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment7_direct_embedding/p2_fetch_embed.py`

```text
Amendment 7, Part 2, on <gpu-vm> (tmpfs).
1. Fetch profiles_all_consumers_all_data.parquet (the full profiles of the main analysis) and
   features/all_consumers__all_data__ipip120.npz (the LLM-mediated features of the same people).
2. Two text versions per person: FULL = build_prompt(row) (what the LLM read); FIVE = build_prompt(row) with every
   section other than intro and the five record types blanked (contextual summaries and household removed).
3. Chunks at line boundaries, <= 4,000 characters; each chunk embedded (qwen3-embedding:8b, dimensions=768); chunk
   vectors averaged weighted by chunk length, scaled to unit length.
4. Household fields actually rendered: counts of each household label in the household section (names/counts only).
Out (embeddings and aggregates only): gs://B/results_amend7/p2/{emb_full.npz, emb_five.npz, llm_features.npz, checks.json}.
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment8_rank1/amend8_rank1.py`

```text
Amendment 8: proportional (rank-one) test of the 25 type x trait cells. Aggregates only (stored draws). Run once.
Usage: python3 amend8_rank1.py <overlap_draws.npz> <out.json>
```

## `results/typealone_stage2_20261124/review_checks_20261125/amendment9_crosstype_agreement/amend9_crosstype.py`

```text
Amendment 9: cross-type agreement of predictions in the 313. Runs ON THE ANALYSIS SERVER (tmpfs); aggregates only.
Usage: python3 amend9_crosstype.py <overlap_draws.npz> <out.json>
```

## `results/typealone_stage2_20261124/review_checks_20261125/chatgpt_transfer/chatgpt_transfer.py`

```text
Transfer to an unseen data type (ChatGPT prompts), rule document Amendment 6. Runs ON THE ANALYSIS SERVER, data in tmpfs only.

1. Assemble the frozen decisive set exactly as the final chain did (freeze list sha 6adc1980..., base313 + stage-two
   units, all sha256-checked): one row per person and type, X = 120 question embeddings x 768, y = five domain scores.
2. Remove every person of the ChatGPT cohort from training, in all types (assert afterwards).
3. One pooled model (PCA 64 fitted on the training rows, Ridge alpha 100), the five types pooled; applied unchanged
   to the ChatGPT profiles (embeddings of the gemma-4-31b-it answers, same questionnaire, same embedding model).
4. Outcome: r of prediction and survey score per trait, raw and beyond age, age^2, female, female x age; primary =
   mean over the five traits (adjusted) with a 95% percentile bootstrap over people (2,000 draws, seed 42).
   Criterion: transfer shown if that interval excludes zero.
5. Benchmarks: the same model on the same people's search and comment profiles (paired differences, same draws);
   the pooled model's cross-validated accuracy per training type (5 folds by person, 20 seeds).
Usage: python3 chatgpt_transfer.py <OUTNAME>     (expects /mnt/secure/ct/chatgpt_emb.npz with ids, qids, E)
Aggregates only to gs://B/results/<OUTNAME>/.
```

## `results/typealone_stage2_20261124/review_checks_20261125/facet_partwhole_correction/facet_analysis_b2.py`

```text
Facet part-whole correction (rule document correction note, 25 Nov 2026): mode facetsB2 = F-B as stored (B) plus
B2: control = mean of the OTHER five facets of the domain instead of the domain score. Otherwise identical to
facet_analysis.py (Amendment 5).

Exploratory facet analysis (rule document Amendment 5). Runs ON THE ANALYSIS SERVER, data in tmpfs only.

Same recipe and bootstrap as typealone_analysis.py (KFold 5 / PCA 64 in-fold / Ridge 100, seeds 0-19 for the
point, seed 42 for the bootstrap, 2000 draws drawn jointly over the union of people, rng seeded 42). Only the
targets change, plus the F-B residualisation.

Modes:
  domains  the five domain targets b5_<d>_avg on the "cohorts" set -> validity check against the decisive
           tier_a.json (must reproduce r and the band to < .001)
  facets   the 30 facet targets b5_<d>_f<i>:
           F-A  partial r beyond age, age^2, female, female*age
           F-B  partial r beyond the same plus the facet's own domain score (b5_<d>_avg)
           sets: cohorts (all people) and gemonly (hosted-API answers only; robustness)
           simultaneous 95% band over all 150 type x facet cells (max-|t|, as in tier_a)
Usage: python3 facet_analysis.py <features_dir> <targets.parquet> <out_dir> <domains|facets> <stack.tsv>
Writes aggregates only (json).
```

## `results/typealone_stage2_20261124/review_checks_20261125/facet_partwhole_correction/facet_driver_b2.py`

```text
Facet part-whole correction driver (25 Nov 2026): same assembly as facet_driver.py, then facet_analysis_b2.py facetsB2.
Runs ON THE ANALYSIS SERVER (tmpfs /mnt/secure only). Exploratory facet analysis, rule document Amendment 5.

1. Assemble the decisive feature matrices exactly as the final chain did (freeze/READY list, the 313 from
   base313, stage-two units from emb/, all sha256-checked; the hosted API wins as on the freeze list).
   Column order of X does not affect the Gram matrix, so the question order is taken from the units.
2. Targets: /mnt/secure/fa/facets_in.parquet (30 facet scores, streamed from local storage) joined with the
   decisive analysis_inputs.parquet (five domains, birth year, gender).
   Check: mean of each domain's six facets vs the domain score (r >= .99).
3. Validity: facet_analysis.py in "domains" mode must reproduce the decisive tier_a.json (< .001).
4. Only then: facet_analysis.py "facets". Aggregates to gs://B/results/<OUTNAME>/.
Usage: python3 facet_driver.py <OUTNAME>
```

## `results/typealone_stage2_20261124/review_checks_20261125/facet_partwhole_correction/facet_fullmodel_b2.py`

```text
Facet part-whole correction, full model (rule document correction note, 25 Nov 2026). Runs ON THE ANALYSIS SERVER (tmpfs).

Input: the stored seed-42 out-of-fold facet predictions of the full model (reanalysis_20261110,
predictions/all_consumers__all_data__ipip120_facets_seed42.csv) and the survey domain scores.
Recomputes, exactly as reanalysis.py did: partial r of facet and prediction given the own domain score
(control only, no demographics), bootstrap seed 42, 2,000 draws (boot_idx over the same rows in the same order).
Old: control = domain score b5_<d>_avg (includes the facet). New: control = mean of the other five facets.
The 20-seed point estimates need the features; here the point is seed 42 (the intervals are identical to the
stored ones because they were seed-42 based too). Aggregates only to stdout/json.
Usage: python3 facet_fullmodel_b2.py <pred.csv> <survey.parquet> <out.json>
```

## `results/typealone_stage2_20261124/review_checks_20261125/household_adjusted/hh_adjusted.py`

```text
Household-adjusted accuracy of the full model (rule document note 25 Nov 2026, descriptive). Runs ON THE ANALYSIS SERVER (tmpfs).

Household fields as rendered (add_household_info): education_years, academic_degree, hh_adults_amount,
hh_children_amount, is_married, net_equiv_income, derived with handle_household_survey_de from the raw household
column of the profile source (gs://B/inputs/profiles.parquet). Missing -> indicator + 0; categorical
(academic_degree, is_married) as dummies; numbers as provided.
(a) seed-42 out-of-fold predictions of the full model (reanalysis_20261110 predictions file): mean r over five domains
    raw, beyond age, age^2, female, female x age, and beyond those plus household; 95% bootstrap (2,000, seed 42).
(b) baseline ridge from demographics + household alone: outer KFold 5 seeds 0-19 (point = mean), alpha by inner 5-fold
    CV over 0.01-1,000 on mean raw r, bootstrap on seed 42 predictions.
Usage: python3 hh_adjusted.py <pred_domains_seed42.csv> <repo_dir> <out.json>
```

## `results/typealone_stage2_20261124/review_checks_20261125/table_s5_recompute/s5_retest.py`

```text
SI Table S5 (retest of the IPIP-NEO-120): recompute every value from the two survey files. Aggregates only (no ids).

Definitions (as behind retest_ceiling.csv of 11 Aug 2026 and SI Table S5 / its paragraph):
- Pairs: people (user_id) with complete domain scores (b5_N_avg .. b5_C_avg all non-missing) in BOTH waves.
  Duplicated ids in a file are counted and the first row kept.
- Domain score: b5_<D>_avg, the mean of the 24 keyed items (1-5 metric). Facet score: b5_<D>_f<k>, the sum of 4 items.
- Per domain: wave-1 and wave-2 M and SD (SD with ddof = 1) in the pairs; Delta M = mean(w2 - w1);
  Cronbach's alpha of the 24 keyed items (b5_q1..b5_q120; item j belongs to domain "NEOAC"[(j-1) % 5]) in each wave;
  retest r = Pearson r between waves with a Fisher-z 95% CI; p of r; mean absolute difference (mae).
- Facets: retest r with Fisher-z CI, means per wave, shift (as in the facet rows of retest_ceiling.csv).
- Retest interval: days between wave-1 and wave-2 completed_at (ISO 8601, UTC), M, SD, min, max, in the pairs.
- Counts: rows per wave, duplicate ids, wave-2 rows without a wave-1 record, pairs, pairs that fail the cleaning rules
  of the main sample in either wave (incomplete 120 items, attention item not "Unzutreffend", one answer for all
  120 items) - reported, not excluded, because S5 is defined on complete domain scores.
Optional: a third argument, a text file with one user_id per line (the 2,959 analysis sample), adds the wave-1 means
of that sample for the "retest subsample vs analysis sample" sentence (e.g. Conscientiousness 3.57 vs 3.46).

Usage (analysis server):
  python3 -I s5_retest.py /mnt/secure/a17/big5_survey.parquet /mnt/secure/a17/big5_survey_w2.parquet out.json [sample_ids.txt]
Local synthetic test only:  python3 -I s5_retest.py --selftest
```
