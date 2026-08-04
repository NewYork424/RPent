#!/usr/bin/env python3
"""Run strict raw Qwen benchmark while Pi0.5 VLA server is resident."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


def nvidia_smi():
    try:
        gpu = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"
        ], text=True, timeout=5).strip()
        used, free, util = [int(x.strip()) for x in gpu.split(',')[:3]]
        apps_out = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"
        ], text=True, timeout=5).strip()
        apps=[]
        for line in apps_out.splitlines():
            parts=[x.strip() for x in line.split(',')]
            if len(parts)>=3:
                apps.append({'pid':parts[0], 'process_name':parts[1], 'used_memory_mib':parts[2]})
        return {'gpu_used_mib':used, 'gpu_free_mib':free, 'gpu_util':util, 'apps':apps}
    except Exception as exc:
        return {'error':repr(exc)}


def start_vla(pi05_path: str, log_path: Path):
    env=os.environ.copy()
    env['PI05_CHECKPOINT_PATH']=pi05_path
    log=log_path.open('w')
    cmd=[
        '/root/code/libero/rpent/.venv/bin/python',
        'robots/libero/vla_server.py',
        '--transport','http','--host','127.0.0.1','--port','0',
        '--model-path',pi05_path,
    ]
    proc=subprocess.Popen(cmd, cwd='/root/code/libero/rpent', env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    start=time.perf_counter()
    deadline=time.time()+240
    while time.time()<deadline:
        if proc.poll() is not None:
            log.close()
            raise RuntimeError(f'vla exited early code={proc.returncode}; see {log_path}')
        txt=log_path.read_text(errors='ignore') if log_path.exists() else ''
        if 'RPC server listening' in txt:
            log.close()
            return proc, time.perf_counter()-start
        time.sleep(1)
    proc.terminate()
    log.close()
    raise TimeoutError(f'vla not ready; see {log_path}')


def stop(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(timeout=10)


def main():
    root=Path('/mnt/public/nieyi/code/libero/qwen_monitor')
    out=root/'bench_qwen8_strict_raw_colocated_pi05.json'
    summary_out=root/'bench_qwen8_strict_raw_colocated_pi05_summary.json'
    vla_log=out.with_suffix('.vla_server.log')
    pi05='/mnt/public/nieyi/code/libero/checkpoints/pi05-libero'
    events=[]
    proc=None
    total_start=time.perf_counter()
    try:
        events.append({'event':'initial', **nvidia_smi()})
        proc, vla_load_s=start_vla(pi05, vla_log)
        events.append({'event':'after_vla_load','vla_load_s':vla_load_s, **nvidia_smi()})
        cmd=[
            '/mnt/public/nieyi/code/libero/qwen_monitor/.venv/bin/python',
            'scripts/bench_qwen_termination.py',
            '--model-path','/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct',
            '--samples-dir','/mnt/public/nieyi/code/libero/qwen_monitor/samples/libero_batch_20260801_boundary',
            '--output-json',str(out),
            '--prompt-variant','strict_predicate',
            '--input-variant','main_pair_wrist_raw_state',
            '--predicate-schema','auto',
            '--image-size','224',
            '--warmup','1',
            '--repeat-stability','0',
        ]
        bench_start=time.perf_counter()
        completed=subprocess.run(cmd, cwd='/root/code/libero/rpent', text=True, capture_output=True)
        bench_wall_s=time.perf_counter()-bench_start
        events.append({'event':'after_benchmark_subprocess','bench_wall_s':bench_wall_s, **nvidia_smi()})
        if completed.returncode != 0:
            raise RuntimeError('benchmark failed\nSTDOUT:\n'+completed.stdout[-4000:]+'\nSTDERR:\n'+completed.stderr[-4000:])
        bench=json.loads(out.read_text())
        summary={
            'with_vla_server': True,
            'vla_load_s': vla_load_s,
            'bench_wall_s': bench_wall_s,
            'total_wall_s': time.perf_counter()-total_start,
            'bench_metrics': bench.get('metrics'),
            'by_schema': bench.get('by_schema'),
            'after_load_nvidia_smi': bench.get('after_load_nvidia_smi'),
            'final_nvidia_smi': bench.get('final_nvidia_smi'),
            'torch_allocated_mib': bench.get('torch_allocated_mib'),
            'torch_reserved_mib': bench.get('torch_reserved_mib'),
            'resource_events': events,
            'stdout_tail': completed.stdout[-2000:],
            'stderr_tail': completed.stderr[-2000:],
        }
        summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    finally:
        stop(proc)
        events.append({'event':'after_vla_stop', **nvidia_smi()})
        # Update summary with final cleanup event if it exists.
        try:
            summary_out=Path('/mnt/public/nieyi/code/libero/qwen_monitor/bench_qwen8_strict_raw_colocated_pi05_summary.json')
            if summary_out.exists():
                data=json.loads(summary_out.read_text())
                data['resource_events_after_cleanup']=events
                summary_out.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        except Exception:
            pass

if __name__ == '__main__':
    raise SystemExit(main())
