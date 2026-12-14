#!/bin/sh
# Downloads the two public datasets into data/raw (about 110 MB zipped).
set -e
cd "$(dirname "$0")/../data/raw"
curl -sSfL -o pums_ca.zip https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_pca.zip
B=https://www.cms.gov/research-statistics-data-and-systems/downloadable-public-use-files/synpufs/downloads
for f in de1_0_2008_beneficiary_summary_file_sample_1.zip de1_0_2008_to_2010_inpatient_claims_sample_1.zip de1_0_2008_to_2010_outpatient_claims_sample_1.zip; do
  curl -sSfL -o "$f" "$B/$f"
done
for z in *.zip; do unzip -o -q "$z"; done
