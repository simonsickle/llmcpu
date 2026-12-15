"""Confirm the two 12-row builds agree, including every unused proposal column."""
import audit

def compare():
    folder=audit.ROOT/"runs"
    private=audit.load(folder/"roster45-both-short.json")
    native=audit.load(folder/"short-replay.json")
    require=audit.require
    require(private["server_sha256"]!=native["server_sha256"] and
            private["strict_pass"] is native["strict_pass"] is False,"Wrong controls")
    for record in (private,native):
        summary=audit.audit(record)
        require([g["correct"] for g in summary]==[4,4,0,4] and
                sum(g["columns"] for g in summary)==34_185_600,"Incorrect per-field result")
    teams=[s.split(";")[2] for s in (audit.ROOT/"staff.csv").read_text(encoding="utf-8").splitlines()[1:13]]
    missing=audit.digest(teams[:9]+teams[11:])
    for original,replay in zip(private["groups"],native["groups"],strict=True):
        for name,row in replay["arms"].items():
            reference=original["arms"][name]
            require(all(reference[k]==v for k,v in row.items() if k!="scores"), "Changed answer or request")
            old=[{k:v for k,v in g.items() if k!="unused_columns"} for g in reference["scores"]["native_views"]]
            require(old==row["scores"]["graphs"],"Changed positions, deliveries or raw output hashes")
            if row["field"]=="Team":
                require(row["answer_sha256"]==missing and row["finish"]=="stop","Wrong omissions")
    print("All 16 launch records agree, including the same Team failure in all four modes.")

if __name__=="__main__":
    compare()
