# Dataset Documentation

## Choice of Dataset
As permitted by the Week 11 project instructions, this project uses the **Combined Cycle Power Plant (CCPP)** dataset from Week 09 (stored in `eee213-lab09/data/ccpp.csv`).

## Source and Licence
- **Dataset:** Combined Cycle Power Plant (CCPP)
- **Authors:** P. Tüfekci and H. Kaya (2014)
- **Source / Download:** UCI Machine Learning Repository — https://doi.org/10.24432/C5002N
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Course file path:** `eee213-lab09/data/ccpp.csv` (9,568 rows, 5 columns, 0 missing values, 41 exact duplicate rows kept for the standard 80/20 split)

## Variables and Target
- **Features (inputs):**
  - `AT`: Ambient Temperature (°C)
  - `V`: Exhaust Vacuum (cm Hg)
  - `AP`: Ambient Pressure (mbar)
  - `RH`: Relative Humidity (%)
- **Target (output):**
  - `PE`: Net hourly electrical energy output (MW) — continuous regression target
