# Benches

`benches/run.sh` runs every rusmlai bench and its Python twin, each on one core and on all cores, and writes one table. It takes about 8 hours. The head of the script says what it needs: the `.venv` of [CONTRIBUTING.md](../CONTRIBUTING.md) and Kaggle's Playground Series S6 files.

[RESULTS.md](RESULTS.md) has the results of the 2026-12-24 run, which the speed table in the README comes from: the machine, the versions, the settings on both sides, the timings and every row where Python was faster.
