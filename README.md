# Wafer Inspection Analytics Dashboard

A Streamlit project for wafer-level inspection analysis, defect reporting, disposition comparisons, and explainable anomaly review.

## Start the dashboard

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The supplied workbook is loaded automatically when placed beside `app.py`. You can also upload an `.xlsx`, `.xls`, or `.csv` workbook in the sidebar. `WaferID` is required.

## Reports

- Overview of wafer label counts, batch composition, and wafer-level summary
- Good wafers rejected / bad wafers accepted, confusion matrix, and wafer detail when an independent disposition field is present
- Defect measurement distributions and coverage by category, feature, and domain value
- Per-wafer measurement comparison and anomaly review ranking
- Data quality checks for duplicate/conflicting labels and missing fields
- Downloadable filtered source records, wafer summaries, and misclassification records

## Important interpretation note

The supplied workbook has 98,631 rows and 10 distinct wafer IDs. It contains one `Yield` label per wafer but no separate accept/reject disposition column. `OriginalQualityID` is `-1` throughout. As a result, the source alone cannot establish false rejects or false accepts. In the dashboard, select an appropriate independent reference quality field and disposition field when available. The app calculates those reports only from rows where both mappings are present.

The AI page runs unsupervised Isolation Forest over per-wafer numeric defect summaries when scikit-learn is installed. It flags unusual wafers for review; the score is not a probability or quality verdict. Descriptive findings are generated from observed data and are not an external LLM analysis.
