# Dataset

This project uses the **2018 County Health Rankings National Data** workbook from
County Health Rankings & Roadmaps, a program of the University of Wisconsin
Population Health Institute, supported by the Robert Wood Johnson Foundation.

1. Visit the [official historical data page](https://www.countyhealthrankings.org/health-data/methodology-and-sources/data-documentation/national-data-documentation-2010-2023).
2. Under **2018 County Health Rankings**, download **2018 County Health Rankings National Data** (the `.xls` workbook, not the analytic CSV).
3. Save it here as `2018 County Health Rankings Data.xls`, or pass its actual path with `--data`.

The source link currently points to [the v2 workbook](https://www.countyhealthrankings.org/sites/default/files/2018%20County%20Health%20Rankings%20Data%20-%20v2.xls).
The workbook is not redistributed in this repository. Consult the provider's documentation for measure definitions, source years, and data-use terms.

The script reads the **Ranked Measure Data** sheet with its two-row header,
validates all required column names, and drops rows without the target value.
The supplied workbook produced **3,142 usable county observations** and **28 predictors**.
The original sheet has 3,143 rows, including one row without county or target data.
The 2018 release combines measures from different source years; it is not a longitudinal forecasting dataset.

The exact input SHA-256 is recorded in [`results/run_metadata.json`](../results/run_metadata.json).
A revised provider download can differ from the input used for the committed results;
compare the checksum when reproducing them. The code validates the schema, not the checksum.
