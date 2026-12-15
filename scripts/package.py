"""Build a local npm-shaped archive, without installation or registry access."""
from hashlib import sha256
from pathlib import Path
import gzip
import io
import json
import tarfile
from argparse import ArgumentParser
from xml.etree import ElementTree

parser = ArgumentParser(description=__doc__)
parser.add_argument('--release', '--npm', action='store_true', help='build the GitHub Release without changing the linked plugin')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
package = root / 'plugin'
names = (
    'package.json', 'client.js', 'cordis.patch.yml', 'icon.svg',
    'core/records.js', 'core/extensions.js', 'host/index.js', 'host/storage.js',
    'host/process.js', 'host/debug-process.js', 'host/debug-session.js', 'host/inspect-project.js', 'host/python-environments.js',
    'host/scaffold.js', 'host/experiments.js', 'host/analysis-measurement.js', 'host/project-index.js', 'host/project-reuse.js',
    'host/experiment-files.js', 'host/experiment-parser.js', 'host/experiment-settings.js', 'host/experiment-forward.js', 'host/experiment-mapping.js',
    'host/training-cards.js', 'host/training-declarations.js', 'python/studio_training.py', 'python/studio_loss_formula.py',
    'host/graph-skill.js', 'host/drawing-overview.js', 'host/bundled-skills.js', 'host/atlas.js', 'host/atlas-sections.js', 'core/atlas-layout.js',
    'host/canvas.js', 'host/legacy.js', 'core/overview.js', 'python/studio_recommend.py',
    'core/shape-flow.js', 'core/input-spec.js', 'python/studio_signature.py', 'python/studio_quick.py',
    'skills/dlstudio-model-graph/SKILL.md', 'skills/dlstudio-model-graph/references/model-patterns.md',
    *('skills/algorithm-development/' + item for item in (
        'SKILL.md', 'templates/实验总结模板.md', 'references/standard.md', 'references/project-layout.md', 'references/migration.md',
        'references/experiment-design.md', 'references/freeze-and-run.md', 'references/git-conventions.md',
        'references/evaluation-and-promotion.md', 'scripts/check_project.py',
        'examples/minimal/实验项目.json', 'examples/minimal/src/model.py', 'examples/minimal/configs/studio.json',
        'examples/migration/README.md', 'examples/migration/实验项目.json', 'examples/migration/config.json',
        'examples/migration/legacy.py', 'examples/migration/example.py', 'examples/migration/evidence/freeze.json',
        'examples/migration/evidence/base1.json', 'examples/migration/evidence/change1.json', 'examples/migration/evidence/change2.json',
    )),
    'python/studio_runner.py', 'python/studio_probe.py', 'python/studio_static.py', 'python/studio_debug.py',
    'python/studio_construct.py', 'python/studio_flow.py', 'python/studio_frameworks.py', 'python/studio_ports.py',
    'locale/zh.json', 'locale/en.json',
)
files = {}
for name in names:
    path = package / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(name)
    files['package/' + name] = path.read_bytes()
manifest = json.loads(files['package/package.json'])
assert manifest['name'] == '@local/deep-learning-studio'
if args.release:
    local = manifest['name'].encode()
    public = 'dsh-deep-learning-studio'
    manifest.pop('private')
    manifest.update(name=public, keywords=['dsh-plugin', 'deepseek-harness', 'pytorch'],
                    repository={'type': 'git', 'url': 'git+https://github.com/Yes-Maaan/dsh-deep-learning-studio.git', 'directory': 'plugin'},
                    license='UNLICENSED')
    files['package/package.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode()
    for entry in ('package/cordis.patch.yml', 'package/client.js'):
        if files[entry].count(local) != 1:
            raise ValueError(f'Unexpected plugin identifier in {entry}')
        files[entry] = files[entry].replace(local, public.encode())
    readme = (root / 'scripts' / 'release-readme.md').read_text(encoding='utf-8')
    files['package/README.md'] = readme.replace('{{version}}', manifest['version']).replace('{{engine}}', manifest['engines']['dsh']).encode()
    assert f"/v{manifest['version']}/{public}-{manifest['version']}.tgz".encode() in files['package/README.md']
assert manifest['engines']['dsh'] == '>=0.3.0-rc.2'
for key in ('.', './client', './icon'):
    assert manifest['exports'][key].removeprefix('./') in names
assert manifest['name'].encode() in files['package/' + manifest['dsh']['bundle']['patch'].removeprefix('./')]
for language in ('en', 'zh'):
    assert json.loads(files[f'package/locale/{language}.json'])['meta']['title']
assert ElementTree.fromstring(files['package/icon.svg']).tag.endswith('}svg')
for file, data in files.items():
    if file.endswith('.py'):
        compile(data, file, 'exec')
buffer = io.BytesIO()
with gzip.GzipFile(mode='wb', fileobj=buffer, mtime=0) as compressed:
    with tarfile.open(mode='w|', fileobj=compressed) as archive:
        for name, data in files.items():
            item = tarfile.TarInfo(name)
            item.size = len(data)
            archive.addfile(item, io.BytesIO(data))
content = buffer.getvalue()
with tarfile.open(fileobj=io.BytesIO(content), mode='r:gz') as archive:
    assert {member.name: archive.extractfile(member).read() for member in archive} == files
target = root / 'dist' / (manifest['name'].split('/')[-1] + '-' + manifest['version'] + '.tgz')
target.parent.mkdir(exist_ok=True)
if target.exists():
    if target.read_bytes() != content:
        raise FileExistsError('同版本已有不同内容的包，请核对版本。')
else:
    with target.open('xb') as handle:
        handle.write(content)
assert target.read_bytes() == content
print(target.name, len(files), len(content), sha256(content).hexdigest())
