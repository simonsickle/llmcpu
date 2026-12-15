"""Exercise publication and invalid report rejection using only synthetic records."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import audit
import fixtures
import journal
import report


def trial(tmp,doc,name=None):
    path=tmp/((name or doc["case"])+".json")
    body=(json.dumps(doc,indent=2)+"\n").encode()
    path.write_bytes(body)
    path.with_name(path.name+".rows").write_bytes(journal.rebuild(doc,body))
    return path,audit.digest(body)


def test(tmp):
    s,hs=trial(tmp,fixtures.score("step"))
    doc=fixtures.score("full")
    f,hf=trial(tmp,doc)
    t=fixtures.timing()
    t["proofs"]=dict(step=hs,full=hf)
    timing,ht=trial(tmp,t)
    h=fixtures.score("history")
    h["timing"]=ht
    history,_=trial(tmp,h)
    template=doc["runs"]["upstream"]["scores"]
    with (patch.object(audit,"FULL_IDS",template["input_sha256"]),
          patch.dict(audit.GOLD,mapped=(template["top_sha256"],template["logits_sha256"]))):
        assert len(report.package(tmp/"first",[s],None))==1
        assert len(report.package(tmp/"scores",[f],tmp/"first"))==2
        assert len(report.package(tmp/"measured",[timing],tmp/"scores"))==3
        assert len(report.package(tmp/"all",[history],tmp/"measured"))==4
        assert "Pending" in (tmp/"measured"/"README.md").read_text()
        assert "Pending" not in (tmp/"all"/"README.md").read_text()
        fixtures.reject(report.collect,[timing,s])
        fixtures.reject(report.collect,[s,f,history])
        h["timing"]="1"*64
        invalid,_=trial(tmp,h,name="bad-history")
        fixtures.reject(report.collect,[s,f,timing,invalid])
        temp_log=timing.with_name(timing.name+".rows")
        temp_log.write_bytes(temp_log.read_bytes()[:-1])
        fixtures.reject(report.package,tmp/"bad",[s,f,timing],None)
        readme=tmp/"all"/"README.md"
        readme.write_bytes(readme.read_bytes()+b"\n")
        fixtures.reject(report.verify,tmp/"all")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as root:
        test(Path(root))
    print("Incremental archival, hash links, journal and report mutation checks passed.")
