# Compatibility entry point. No method is silently replaced with a frozen selection.
import subprocess,sys
from subsets import ROOT
if __name__=='__main__':
    raise SystemExit(subprocess.call(['bash',str(ROOT/'run_full.sh'),*sys.argv[1:]]))
