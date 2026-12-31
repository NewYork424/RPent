"""Build an isolated LIBERO client from this checkout. Never alter the source tree."""
from pathlib import Path
import argparse
import shutil
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def build(dest):
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    repo = dest / 'RPent'
    repo.mkdir()
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache')
    for folder in ('rpent', 'robots', 'components'):
        shutil.copytree(ROOT / folder, repo / folder, ignore=ignore)
    shutil.copytree(HERE / 'modules', repo, dirs_exist_ok=True, ignore=ignore)
    shutil.copytree(HERE / 'client', dest, dirs_exist_ok=True, ignore=ignore)
    for file in (ROOT / 'rpent/tools').rglob('*.py'):
        assert file.read_bytes() == (repo/file.relative_to(ROOT)).read_bytes()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest')
    build(parser.parse_args().dest)
