#!/usr/bin/env python3
import subprocess
import sys

sys.path.insert(0, "${root}/slurm/cmds")
from _driver import tee_streams

DATASET = "${dataset}"
INPUT   = "${input}"
CSV     = "${csv}"
TIMING  = "${timing}"
MYTIME  = "${mytime}".split()
MKIN    = "${root}/make-input"
UTIL_PY = "${util}/.venv/bin/python"
ABM272  = "/projects/illinois/eng/cs/chackoge/illinoiscomputes/abm/v5v6/refactored/multifield_seed/abm272_multifield/output"

NETZSCHLEUDER = {"friendster", "twitter_social", "dbpedia_link", "microsoft_concept",
                 "wikipedia_link", "bitcoin", "livejournal"}
DATABANK      = {"cen", "abm14"}

tee_streams("${stdout}", "${stderr}")

if DATASET in NETZSCHLEUDER:
    subprocess.run([*MYTIME, "-o", TIMING, "--",
                    f"{MKIN}/.venv/bin/python", f"{MKIN}/netzschleuder.py", DATASET],
                   cwd=MKIN, check=True)
elif DATASET in DATABANK:
    subprocess.run([*MYTIME, "-o", TIMING, "--",
                    UTIL_PY, f"{MKIN}/databank.py", DATASET],
                   cwd=MKIN, check=True)
elif DATASET == "abm272":
    for kind in ("edgelist", "nodelist"):
        subprocess.run(["ln", "-sfn", f"{ABM272}/abm272mf_{kind}.parquet",
                        f"{INPUT}/abm272.{kind}.parquet"], check=True)
    subprocess.run([*MYTIME, "-o", TIMING, "--",
                    UTIL_PY, "${util}/pq2csv.py",
                    f"{INPUT}/abm272.edgelist.parquet", f"{INPUT}/abm272.raw", "--threads", "4"],
                   check=True)
    subprocess.run(f"uniq {INPUT}/abm272.raw.csv > {CSV}.tmp && mv {CSV}.tmp {CSV}"
                   f" && rm {INPUT}/abm272.raw.csv", shell=True, check=True)
else:
    sys.exit(f"make-input: no source for dataset {DATASET}")
