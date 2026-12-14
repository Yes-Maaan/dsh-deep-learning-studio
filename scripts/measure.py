"""Measure only trusted example forwards. Each condition runs in a fresh process."""
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('weather', 'resnet18')
MODES = ('native', 'events', 'stats', 'slice')


def measure_example(example, mode):
    import psutil
    dlls = Path(sys.prefix) / 'Library' / 'bin'
    if os.name == 'nt' and dlls.is_dir():
        dll_handle = os.add_dll_directory(str(dlls))
        from PIL import Image  # noqa: F401
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(ROOT / 'plugin' / 'python'))
    from studio_probe import observe
    from studio_runner import tensor_digest, state_digest
    project = ROOT / 'examples' / example
    spec = importlib.util.spec_from_file_location('measured_model', project / 'model.py')
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(17)
    model = module.build_model({}).eval()
    inputs = module.build_input({})
    args, kwargs = inputs['args'], inputs['kwargs']
    identity = {'input': tensor_digest((args, kwargs)), 'state': state_digest(torch, model)}
    options = {'maxElements': 0 if mode == 'events' else 65536}
    if mode == 'slice':
        options.update(sliceBytes=1024, slices=[dict(module='', occurrence=1, io='outputs',
                                                     index=0, start=0, count=64)])
    process = psutil.Process()
    initial = process.memory_info().rss
    times = []
    with torch.no_grad():
        for n in range(7):
            start = time.perf_counter_ns()
            if mode == 'native':
                out, evidence = model(*args, **kwargs), None
            else:
                out, evidence = observe(model, args, kwargs, options, project)
                if evidence['status'] == 'failed':
                    raise ValueError(evidence.get('error'))
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if n >= 2:
                times.append(round(elapsed, 3))
            if n != 6:
                del out, evidence
    memory = process.memory_info()
    if mode == 'slice':
        assert len(evidence['events'][-1]['outputs'][0]['slice']['values']) == 64
    return dict(model=example, mode=mode, environment=[platform.platform(), sys.version.split()[0],
                str(torch.__version__), 'cpu', torch.get_num_threads()], seed=17, warmup=2,
                timesMs=times, medianMs=statistics.median(times), preForwardRssBytes=initial,
                peakProcessBytes=getattr(memory, 'peak_wset', None), finalRssBytes=memory.rss,
                evidenceBytes=len(json.dumps(evidence, separators=(',', ':'), ensure_ascii=False).encode()) if evidence else 0,
                output=tensor_digest(out), **identity)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] in MODELS and sys.argv[2] in MODES:
        print(json.dumps(measure_example(*sys.argv[1:])))
    elif len(sys.argv) == 2:
        target = Path(sys.argv[1])
        with target.open('x', encoding='utf-8') as report:
            for name in MODELS:
                baseline = None
                for setting in MODES:
                    # A real temporary file avoids Windows sandbox pipe restrictions.
                    import tempfile
                    with tempfile.TemporaryFile('w+b') as stream:
                        subprocess.run([sys.executable, '-I', '-B', str(Path(__file__).resolve()), name, setting],
                                       env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'},
                                       check=True, timeout=120, stdout=stream)
                        stream.seek(0)
                        row = json.load(stream)
                    current = [row[k] for k in ('input', 'state', 'output')]
                    if baseline is None:
                        baseline = current
                    if current != baseline or not all(current):
                        raise ValueError('输入、参数或输出与原生运行不一致')
                    print(json.dumps(row, ensure_ascii=False), file=report, flush=True)
                    print(name, setting, row['medianMs'], 'ms', row['peakProcessBytes'], row['evidenceBytes'], flush=True)
    else:
        raise SystemExit('请指定新的测量记录路径。')
