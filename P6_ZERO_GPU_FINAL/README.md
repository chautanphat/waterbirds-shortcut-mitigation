# Who Gets the Weight? | P6 CPU analysis

The accompanying PDFs and Overleaf archive were compiled separately. This archive reproduces the new summaries and visualizations from retained P5A inputs. No training, sampler fitting, credentials or downloads of datasets are needed. Review reports/revision_changelog.md first.

From this directory use Python 3.10 and run the following commands individually.

```
python -m pip install -r requirements.txt
python scripts/p6.py
python scripts/exhibits.py
python scripts/verify_numbers.py
```

The scripts read inputs and write to results and figures. Keep Python assertions enabled. The CSV rows and generated LaTeX tables were checked in a clean copy without raw features. Match the six generated .tex files to tables in the Overleaf project, and class_context.pdf and matched.pdf to figures. The two standalone class plots are provided for reuse. Earlier material is retained in the article and supplement source. The original P5A archive remains the underlying historical record.

All contrasts are in percentage points unless marked as relative changes. The verification script checks identities, paired intervals and reference values. It does not validate scientific claims, identify mechanisms, or certify compliance with an individual conference. See reports/artifact_inventory.md for the reproduction boundary.
