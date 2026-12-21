# Fur Good Pages

A phone-first tool for a rescuer or small shelter: it turns one animal's profile into a
fundraising page in a few minutes, and a model running in the browser decides what the page
shows first.

This is an entry to **PetFinder.my - AI Fur Good** (Kaggle, 2026-27).

## What is actually modelled

A gradient-boosted profile model reads the listing (species, age, breed, sex, colour, fee,
photo count, description, state, health fields) and places it in one of five bands, each with
the fast-adoption rate observed for that band on held-out rescuers.

The model never sees the rescuer. That matters: grouped cross-validation by `RescuerID` is
therefore already a new-rescuer estimate, and the page says so rather than implying the score
knows anything about your shelter.

## What we tested and what failed

We tested every editable lever a rescuer has - photo count, video, description length,
urgency wording, vaccination, deworming, sterilisation, health, fee, age, quantity - for
whether it moves adoption **within the same rescuer**, with a cluster bootstrap and a paired
comparison. None of them survived with a positive sign and an interval excluding zero.
So the product ships no prescriptive "fix this and your score goes up" advice. It names what
is missing and it shows the band, and nothing more. The notebooks in this repo are the
evidence.

## Files

- `index.html`, `app.js`, `styles` - the static site. No framework, no build step.
- `profile_model.bin` - the model, as typed arrays: node features, float64 thresholds,
  left/right children, leaf values, per-node default-child flags, tree roots.
- `calibration.json` - isotonic knots fitted on grouped out-of-fold predictions.
- `bands.json` - held-out band edges, observed rates and Wilson intervals.
- `demo/hero.jpg` - demo photograph, CC0 (Karen Arnold / publicdomainpictures.net).

## Parity

`parity_test.mjs` runs 200 held-out rows through the browser predictor and compares them to
the model's own raw scores. The published result and the model's sha256 are in the Kaggle
notebook; the file here is a local reproduction of the notebook model from the public 2019
adoption dataset, same code and seed, and it carries its own hash rather than borrowing the
notebook's.

## Licence

MIT for the code. The model is trained on the PetFinder.my 2019 adoption dataset published
for Kaggle competitions; use of that data is subject to the competition rules.
