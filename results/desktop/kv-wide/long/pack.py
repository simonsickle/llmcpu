"""Private collection. Verify every archive input before writing a new public record."""
import gzip
from pathlib import Path
import archive as a

s=a.ROOT/'local-runs/slot91'
c=s/'long91'
src=a.ROOT/'local-runs/index-check'
read=lambda path:path.read_bytes().decode()
a.need((c/'frozen').is_file(),'Complete finish.sh before collection')
old=a.files(src/'release90')
new=a.files(src/'long91')
before={k:read(src/'release90'/k) for k in a.hashes(read(a.D/'before.sha256'))}
a.need({k for k in old if old[k]!=new[k]}==set(before),'Unexpected edits')
for name in ('guard.sh','partial.cpp','before.sha256','after.sha256'):
    a.need(read(s/'long'/name)==read(a.D/name),name)
scripts={k:read(s/k) for k in ('prepare.sh','kernel.sh','finish.sh','link.py')}
a.need(scripts['link.py']==read(a.D/'link.py'),'Changed link script')
for name in ('prepare','wide','restricted','relink'):
    scripts[name+'.log']=read(s/(name+'.log'))
logs={k:read(c/k) for k in ('base','tree','server.sha256','link.log','linux-cmake.log','desktop-avx2-cmake.log')}
guards={}
for mode in ('wide','restricted'):
    a.need((c/(mode+'-passed')).exists(),mode)
    for suffix in ('-check.log','-kquants.log','.sha256'):
        logs[mode+suffix]=read(c/(mode+suffix))
    folder=Path('/dev/shm/longguard91-'+mode)
    guards[mode]={x.name:read(x) for x in folder.iterdir() if x.suffix in ('.sha256','.log')}
    for k,h in a.hashes(guards[mode]['linked.sha256']).items():
        a.need(a.digest(Path(k).read_bytes())==h,k)
    build=src/'long91/build'/('linux' if mode=='wide' else 'desktop-avx2')
    for k,h in a.hashes(logs[mode+'.sha256']).items():
        a.need(a.digest((build/k).read_bytes())==h,k)
link=logs['link.log'].splitlines()
for row in link:
    if len(row)>65 and row[64:66]==' /':
        a.need(a.digest(Path(row[65:]).read_bytes())==row[:64],row)
a.need(Path('/dev/shm/relink-long91/control').read_bytes()==
       (src/'release90/build/linux/bin/llama-server').read_bytes(),'Control differs')
raw=dict(preimages=before,inputs=old,logs=logs,guard=guards,driver=scripts,
         author=read(s/'long/candidate.patch'))
release=(c/'release.patch').read_bytes()
info=a.inspect(raw,release)
a.need(new==info['sources'],'Final source set')
for name,data in [('release.patch.gz',gzip.compress(release,mtime=0)),
                  ('native.json.gz',gzip.compress(a.encode(raw),mtime=0)),('build.json',a.encode(info))]:
    with (a.D/name).open('xb') as stream:
        stream.write(data)
with (a.D/'SHA256SUMS').open('xb') as stream:
    stream.write(a.sums())
a.verify()
print('Verified native collection',a.SERVER)
