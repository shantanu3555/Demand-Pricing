# Raw data goes here

1. Download **"Breakfast at the Frat"** from dunnhumby's Source Files page:
   https://www.dunnhumby.com/source-files/ (free sign-up).
2. Put the `.xlsx` file in this folder, as is. The loader finds the
   transaction, product and store sheets by name and skips any title rows.
   Three CSVs named `*transaction*.csv`, `*product*.csv` and `*store*.csv` also work.
3. Run `python -m src.cli prepare --source real`.

The file is not committed to git: check dunnhumby's terms before sharing it.
