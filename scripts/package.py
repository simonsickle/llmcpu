"""Create a source and benchmark archive without weights or Python environments."""
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED


def package(output):
    project=Path(__file__).resolve().parent.parent
    directories=('src','tests','scripts','results')
    top=('.gitignore','.gitattributes','Makefile','README.md','RESULTS.md','BF16.md','LICENSE','LICENSE.ggml','LICENSE.llama2.c')
    files=[project/name for name in top]
    for root in directories:
        files.extend(p for p in sorted((project/root).rglob('*')) if p.is_file()
                     and '__pycache__' not in p.parts)
    with ZipFile(output,'w',ZIP_DEFLATED,compresslevel=9) as z:
        for path in files:
            if path.is_symlink() or path.stat().st_size>10_000_000:
                raise ValueError(f'Unexpected archive input {path}')
            z.write(path,'cpu-llm/'+str(path.relative_to(project)))
    print(f'{len(files)} files, {output.stat().st_size:,} bytes')


if __name__=='__main__':
    package(Path(sys.argv[1]))
