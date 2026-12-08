"""Render derived/R1.6.1_rerun_STATUS.md from derived/logs/r161/state.tsv (job, state, detail, ISO time; last line per job wins)."""
import datetime
from pathlib import Path

R = Path(__file__).resolve().parents[1]
rows = {}
order = []
p = R / "derived/logs/r161/state.tsv"
for line in p.read_text().splitlines() if p.exists() else []:
    j, s, d, t = (line.split("\t") + ["", "", "", ""])[:4]
    if j not in rows:
        order.append(j)
    rows[j] = (s, d, t)
L = ["# R1.6.1 Gurugram re-run: status", "",
     f"Updated {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}. Engine: tag R1.6.1 (4374220), export "
     "`~/Documents/FloodAstraPlus-R1.6.1`. Driver: `case/r161_rerun_mac.sh` (log `derived/logs/r161/driver.log`, per-run logs in the same folder).", "",
     "| Step | State | Detail | Time |", "|---|---|---|---|"]
L += [f"| {j} | {rows[j][0]} | {rows[j][1]} | {rows[j][2]} |" for j in order]
(R / "derived/R1.6.1_rerun_STATUS.md").write_text("\n".join(L) + "\n")
