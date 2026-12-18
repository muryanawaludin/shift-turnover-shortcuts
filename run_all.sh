#!/usr/bin/env bash
# Full pipeline. About 7 hours on a 4-core CPU (embedding about 1.5 h, one SHIFT run 3-5 min).
# Put glassdoor_reviews.csv and employee_reviews.csv in data/ (or set SHIFT_DATA).
set -euo pipefail
cd "$(dirname "$0")/src"
python clean.py                      # 1. clean Glassdoor reviews -> work/clean.pkl
python prep.py                       # 2. 200k sample, neutralisation, tense flip, probe features, folds
python embed.py pros cons pros_n cons_n   # 3. sentence embeddings (original and neutralised)
python embed_flip.py                 # 4. embeddings of tense-flipped text (first 20k reviews, for CPS)
python base_tab.py                   # 5. B0, B1, B2, B8
python base_text.py                  # 6. B3 TF-IDF (original and neutralised) + CPS
python base_lda.py                   # 7. B4 LDA
python base_bertopic.py              # 8. B5 BERTopic-style (seed 0)
for s in 0 1 2 3 4; do for c in neut orig; do python run_shift.py $c $s; done; done   # 9. SHIFT, ablations, B6
for c in neut orig; do python run_shift_T.py $c 0; done                               # 10. SHIFT on temporal split
python alt_splits.py                 # 11. random and temporal splits for B2, B3, B8
python transfer.py                   # 12. Glassdoor -> Indonesia transfer
python analyse.py                    # 13. aggregation, Wilcoxon + Holm, stability
python nb_figs.py                    # 14. Nadeau-Bengio tests, Figures 2 and 3
python rating_sheet.py               # 15. theme rating sheet for the human validation
