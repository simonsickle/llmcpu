"""Use the pinned Win64 test harness with the experimental opt-in preserved."""
from pathlib import Path
import argparse
import os
import sys

from patches import require
from verify import build

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("source",type=Path)
parser.add_argument("build",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
root=args.source.resolve()
build(candidate=root)
sys.path.insert(0,str(root/"scripts"))
import check_win64_abi as abi

require(abi.ROOT==root,"Unexpected Win64 harness")
directory=args.build.resolve()
out=args.output.resolve()
out.mkdir()
binary=abi.link(abi.build_config(directory),directory,out)
# check_win64_abi.main() normally clears all LLMCPU_* flags.
# Call the same verifier with the candidate and its tracing enabled.
env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
env.update(LLMCPU_STOCK="0",LLMCPU_TRACE="1",LLMCPU_MX_VBMI="1")
abi.verify(binary,env)
