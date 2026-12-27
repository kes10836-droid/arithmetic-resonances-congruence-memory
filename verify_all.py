#!/usr/bin/env python3
"""Reproduce the exact computations accompanying Arithmetic Resonances and Congruence Memory."""
import argparse, json, os, pathlib, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent
STAGES = "GHIJKLMX"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", default=STAGES, help="Subset in GHIJKLMX, e.g. LM; X is the supplemental p=5 check")
    parser.add_argument("--output", type=pathlib.Path, default=ROOT/"rerun_results",
                        help="Directory to receive generated JSON rather than modifying reference data")
    args=parser.parse_args()
    stages=args.stages.upper()
    if not stages or any(d not in STAGES for d in stages) or len(set(stages))!=len(stages):
        parser.error("stages must be a nonempty subset of GHIJKLMX without duplicates")
    args.output.mkdir(parents=True,exist_ok=True)
    summary={}
    with tempfile.TemporaryDirectory(prefix="xi_verify_") as td:
        td=pathlib.Path(td)
        for src in (ROOT/"code").glob("*.py"):
            (td/src.name).write_bytes(src.read_bytes())
        for d in stages:
            local=td/("verify_article_extra.py" if d=="X" else f"verify_XI_{d}.py")
            name="article_extra_results.json" if d=="X" else f"XI_{d}_results.json"
            t=time.monotonic()
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
            proc=subprocess.run([sys.executable,str(local)],cwd=td,env=env,capture_output=True,text=True)
            (args.output/f"XI_{d}.log").write_text(proc.stdout+proc.stderr,encoding="utf-8")
            if proc.returncode:
                print(f"XI-{d}: FAILED; see {args.output/f'XI_{d}.log'}",file=sys.stderr)
                return proc.returncode
            got=json.loads((td/name).read_text())
            want=json.loads((ROOT/"results"/name).read_text())
            if got.get("status")!="PASS" or got!=want:
                print(f"XI-{d}: JSON differs from reference results",file=sys.stderr)
                (args.output/name).write_text(json.dumps(got,indent=2)+"\n")
                return 1
            (args.output/name).write_text(json.dumps(got,indent=2)+"\n")
            summary[d]={"status":"PASS","reference_match":True,"seconds":round(time.monotonic()-t,3)}
            print(f"XI-{d}: PASS; reference JSON matches ({summary[d]['seconds']} s)",flush=True)
    (args.output/"verification_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return 0
if __name__=="__main__":
    sys.exit(main())
