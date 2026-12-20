---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-3e073c54b80b7247**

[Dataset website](https://earino.github.io/factory-nyc-dob-boiler-defects/versions/v-3e073c54b80b7247/) · [GitHub release](https://github.com/earino/factory-nyc-dob-boiler-defects/releases/tag/v-3e073c54b80b7247) · [Hugging Face](https://huggingface.co/datasets/earino/factory-nyc-dob-boiler-defects/tree/v-3e073c54b80b7247) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 0bb2eebee22958d16087c5effd2bb330607201041fec75350e788a40eec85e34
<!-- /dataset-factory:links -->

# Will a New York City boiler's next annual compliance inspection find defects? Forward prediction from DOB NOW: Safety Boiler filings

Will this New York City boiler's next initial annual compliance inspection find at least one defect?

Derived from New York City Department of Buildings (DOB), via NYC Open Data. This is not its official product.

Prediction time: Before the scored annual inspection, using only filings with strictly earlier inspection dates for the same boiler and building. No publisher reporting lag is documented; event-time availability is unverified. Fixed scored windows are train 2018-2021, eval 2023, and holdout 2025, with 2022 and 2024 as embargo years.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.7284933158848562,
    "brier": 0.06485598929610555
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.07026035123491385
  },
  "calendar_identity": {
    "auc": 0.5780866020288091,
    "brier": 0.08332154904716937
  },
  "persistence": {
    "auc": 0.7048659334597975,
    "brier": 0.06643745777525174
  }
}
```

## Limitations

- The portal is a current-vintage, daily-updated snapshot; historical rows can be revised or overwritten and older versions are not retained, so this is a retrospective reconstruction rather than proof of historical operational availability.
- defects_exist is inspector-recorded and may vary by inspector and inspection type; it is not an independent engineering assessment.
- The source includes applicant and owner names and license numbers; the construction must drop these to avoid personal information.
- Boilers repeat across years; chronological splits and prior-only features reduce but do not eliminate boiler-level overlap, so the evaluation measures forward prediction under entity overlap.
- 2017 and 2026 are partial years; boiler_model is sparse; the field description says true/false while observed values are Yes/No.
- NYC Open Data terms disclaim warranties and ask republishers to identify source, version and modifications; our CC0 release applies only to the derived contribution.
- No causal claim: associations may reflect building age, maintenance practices, or inspector behavior.
- Current-vintage Socrata snapshot: historical row revisions and overwrites are not observable, so pre-inspection availability is retrospective and unverified.
- Scored rows are limited to train 2018-2021, eval 2023, and holdout 2025; 2022 and 2024 are embargo years and 2026 partial-year rows are not shipped.
- Defects Exist is inspector-recorded and may vary by inspector and inspection type; it is not an independent engineering assessment.
- Boilers repeat across years; chronological splits and prior-only features reduce but do not eliminate boiler-level overlap.
- Missing Boiler Make, Pressure Type, Inspection Type, or BIN values are preserved as missing, not zero-filled; applicant and owner names and license numbers are dropped.
- No publisher reporting period or publication lag is documented; timing is event-time and unverified.
- No label-derived group rates are constructed; prior_defect_count is a per-boiler historical count from strictly earlier Initial filings.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
