# =============================================================================
# run_remaining_overnight.py — run all remaining stages in sequence (unattended)
#   03  Stage 2 (resumes; skips anything already finished)
#   03b Stage 2 domain-balanced adaptation
#   04  Stage 3 GSE307415 (+ domain-balanced versions)
#   05  Stage 4 human cross-species test
# Everything printed is also written to results/overnight_log.txt.
# If one script fails, the error is logged and the next script still runs.
# =============================================================================
import sys, time, runpy, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abc_config as C

LOG = C.RESULTS / "overnight_log.txt"
SCRIPTS = ["03_stage2_GSE334868.py",
           "03b_stage2_domain_balanced.py",
           "04_stage3_GSE307415.py",
           "05_stage4_human.py"]


class Tee:
    """Write to the console and to the log file at the same time."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s); st.flush()
    def flush(self):
        for st in self.streams:
            st.flush()


with open(LOG, "a", encoding="utf-8") as fh:
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = Tee(old_out, fh); sys.stderr = Tee(old_err, fh)
    try:
        t_all = time.time()
        print(f"\n##### Overnight run started {time.strftime('%Y-%m-%d %H:%M')} #####")
        for s in SCRIPTS:
            t0 = time.time()
            print(f"\n\n##################  START {s}  ({time.strftime('%H:%M')})  ##################")
            try:
                runpy.run_path(str(HERE / s), run_name="__main__")
                print(f"##################  DONE  {s}  in {(time.time() - t0) / 60:.1f} min  ##################")
            except Exception:
                traceback.print_exc()
                print(f"!!!!!!!!!!!!!!!!!!  FAILED {s} — continuing with the next script  !!!!!!!!!!!!!!!!!!")
        print(f"\n##### All finished {time.strftime('%Y-%m-%d %H:%M')} — total {(time.time() - t_all) / 3600:.1f} h #####")
    finally:
        sys.stdout, sys.stderr = old_out, old_err
