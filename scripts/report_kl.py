#!/usr/bin/env python3
"""Offline DarwinLM evaluation. Run from the msmm environment.
python scripts/report_kl.py outputs/kl-restart-... --db outputs/.../db
For longer searches pass --save_freq 1 to evo_struct_prune_search.py.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
MERGED = 'merged_per_subject_mmlu.csv'


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def score(path, expected_model=None):
    with path.open(encoding='utf-8-sig') as f:
        rows = [row for row in csv.reader(f) if row]
    subjects = [r for r in rows if r[0].startswith('mmlu_local_')]
    overall = [r for r in rows if r[0] == 'overall']
    models = [r[1] for r in rows if r[0] == 'model_path']
    if expected_model and (len(models) != 1 or Path(models[0]).resolve() != expected_model.resolve()):
        raise ValueError(f'Unexpected model in {path}: {models}')
    if (len(subjects) != 57 or len({r[0] for r in subjects}) != 57
            or len(overall) != 1 or int(overall[0][1]) != 14042
            or sum(int(r[1]) for r in subjects) != 14042):
        raise ValueError(f'Incomplete MMLU result: {path}')
    n = sum(round(float(r[2]) * int(r[1])) for r in subjects)
    if not math.isclose(n / 14042, float(overall[0][2]), abs_tol=1e-6):
        raise ValueError(f'MMLU total mismatch: {path}')
    return 100 * n / 14042


def mmlu(model, out, cards, temporary=False):
    path = out / MERGED
    if not path.exists():
        if out.exists() and any(out.iterdir()):
            raise RuntimeError(f'No merged CSV yet in {out}. Wait for the current run or move a failed run aside.')
        print(f'[MMLU] 57 subjects / 5-shot -> {out}', flush=True)
        env = dict(os.environ, PYTHON_BIN=sys.executable, MODEL_PATH=str(model),
                   CARDS=cards, OUT_ROOT=str(out), NUM_FEWSHOT='5', BATCH_SIZE='1')
        subprocess.run(['bash', 'scripts/run_mmlu_parallel.sh'], cwd=ROOT, env=env, check=True)
    result = score(path, None if temporary else model)
    print(f'[MMLU] {out.name} {result:.2f}%')
    return result


def test_blocks(model, file):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    with file.open(encoding='utf8') as f:
        rows = [json.loads(s)['text'] for s in f if s.strip()]
    if len(set(rows)) < 10:
        raise ValueError('Expected real WikiText-2 test data, found repeated smoke data')
    ids = tok('\n\n'.join(rows), add_special_tokens=False, verbose=False)['input_ids']
    if len(ids) < 4096:
        raise ValueError('Need >= 4096 test tokens')
    return torch.tensor([ids[p:p+512] for p in [i*(len(ids)-512)//7 for i in range(8)]])


def measure(path, blocks, targets):
    import torch
    import torch_npu  # noqa: F401
    from transformers import AutoModelForCausalLM
    device = 'npu:0'
    torch.npu.set_device(device)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
             attn_implementation='sdpa', local_files_only=True).eval().to(device)
    prompt = blocks[:1, :256].to(device)
    sync = torch.npu.synchronize

    def timed():
        sync()
        start = time.perf_counter()
        out = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        sync()
        first = time.perf_counter()
        for _ in range(128):
            out = model(input_ids=token, use_cache=True,
                        past_key_values=out.past_key_values, logits_to_keep=1)
            token = out.logits[:, -1].argmax(-1, keepdim=True)
        sync()
        return 128 / (time.perf_counter()-first), 1000*(first-start)

    with torch.inference_mode():
        timed()
        torch.npu.reset_peak_memory_stats()
        runs = [timed() for _ in range(5)]
        peak = torch.npu.max_memory_allocated() / 2**30
        teacher = not targets
        divergence = 0.0
        for i, seq in enumerate(blocks):
            logits = model(seq[None].to(device), use_cache=False).logits[0, :-1]
            if teacher:
                targets.append(logits.cpu())
            else:
                for a, b in zip(targets[i].split(64), logits.split(64)):
                    logp = a.to(device).float().log_softmax(-1)
                    logq = b.float().log_softmax(-1)
                    divergence += (logp.exp() * (logp - logq)).sum().item()
        kl = divergence / (len(blocks)*(blocks.shape[1]-1))
        if not math.isfinite(kl) or kl < -1e-5:
            raise ValueError(f'Invalid KL {kl}')
    rates, firsts = zip(*runs)
    rate = statistics.median(rates)
    return dict(kl_nats=max(0., kl), decode_tok_s=rate, ms_per_token=1000/rate,
                first_ms=statistics.median(firsts), peak_gib=peak, rates=list(rates))


def levels(path):
    pairs = [s.split(':') for s in path.read_text().splitlines() if s.strip()]
    return {n.strip(): int(v) for n,v in pairs}


def signature(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()


def report(args):
    run = args.run.resolve()
    search = run/'search'
    final = run/'exported_model'
    meta = load(search/'search_summary.json')
    export = load(final/'export_summary.json')
    base = Path(export['base_model']).resolve()
    if export['shrink_mlp'] or Path(meta['model']).resolve() != base:
        raise ValueError('Expected a matching, unshrunk HF export')
    out = run/('report_cpu_first' if args.cpu_first else 'report')
    out.mkdir(exist_ok=True)
    cards = args.cards
    if len(set(cards.split(','))) != len(cards.split(',')) or not all(c.isdigit() for c in cards.split(',')):
        raise ValueError('Provide distinct numeric cards')
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=cards.split(',')[0], HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    os.environ['MMLU_CPU_FIRST'] = '1' if args.cpu_first else '0'
    os.environ.pop('MMLU_PROBE', None)
    if args.probe_only:
        probe = Path(tempfile.mkdtemp(prefix='probe-', dir=out))
        env = dict(os.environ, PYTHON_BIN=sys.executable, MODEL_PATH=str(final),
                   CARDS=cards.split(',')[0], MMLU_PROBE='1', OUT_ROOT=str(probe),
                   NUM_FEWSHOT='5', BATCH_SIZE='1')
        subprocess.run(['bash', 'scripts/run_mmlu_parallel.sh'], cwd=ROOT, env=env, check=True)
        return
    gen = meta['generations']
    cfg = levels(search/'best_config.txt')
    if cfg != meta['final_levels'] or not cfg:
        raise ValueError('best_config and search summary disagree')
    configs = {gen: cfg, 0: dict.fromkeys(cfg, int(meta['target_level']))}
    for g in range(1,gen):
        files = list(search.glob(f'evo-*-configuration-*-{g-1}step.txt'))
        if len(files) == 1:
            configs[g] = levels(files[0])
            if configs[g].keys() != cfg.keys():
                raise ValueError(f'Unexpected layers in {files[0]}')
        else:
            print(f'[skip] no unique saved config for generation {g}')
    print(f'[plan] G0 vs G{gen}: {sum(cfg[k]!=v for k,v in configs[0].items())}/{len(cfg)} modules changed')
    baseline = args.baseline or Path(os.getenv('MMLU_ROOT','/workspace/host_home/MMLU'))/'results/qwen25_base_parallel_8npu'/MERGED
    base_acc = score(baseline, base) if baseline.exists() else mmlu(base,out/'mmlu_base',cards)
    final_acc = mmlu(final,out/'mmlu_final',cards)
    print(f'[MMLU] {base_acc:.2f}% -> {final_acc:.2f}% ({final_acc-base_acc:+.2f} pp)')
    blocks = test_blocks(base, args.test_file)
    targets = []
    measured = {}
    rows = []

    def record(g, model, acc):
        import torch
        metrics = measure(model, blocks, targets)
        gc.collect()
        torch.npu.empty_cache()
        item = dict(generation=g, mmlu_pct=acc, **metrics)
        print(f'[{g}] KL={metrics["kl_nats"]:.5f}  MMLU={acc:.2f}%  decode={metrics["decode_tok_s"]:.2f} tok/s')
        rows.append(item)
        save(out/f'{g}.json',item)
        if g != 'base':
            measured[signature(configs[g])] = item

    record('base',base,base_acc)
    record(gen,final,final_acc)
    for g, config in sorted(configs.items()):
        if g == gen:
            continue
        key = signature(config)
        if key in measured:
            other = measured[key]
            print(f'[reuse] G{g} == G{other["generation"]} (same config)')
            rows.append(dict(other, generation=g, reused_from=other['generation']))
            continue
        db = args.db.resolve()
        folder = out/f'g{g}_{key[:10]}'
        folder.mkdir(exist_ok=True)
        file = folder/'config.txt'
        file.write_text('\n'.join(f'{n}: {v}' for n,v in config.items())+'\n')
        if not all((db/n/f'{v}.pth').is_file() for n,v in config.items()):
            raise ValueError(f'Supply the original database via --db, checked {db}')
        if shutil.disk_usage(out).free < export['orig_total_params']*2 + 2**30:
            raise RuntimeError('Need room for one temporary BF16 checkpoint')
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            subprocess.run([sys.executable,'export_pruned_model.py','--model_name_or_path',str(base),
                '--sparse_weights_path',str(db),'--sparse_config_path',str(file),
                '--output_dir',tmp,'--device','cpu','--dtype','bfloat16','--attn_implementation','sdpa'],
                cwd=ROOT,check=True)
            acc = mmlu(Path(tmp),folder/'mmlu',cards,temporary=True)
            record(g,Path(tmp),acc)
    rows[1:] = sorted(rows[1:],key=lambda r:r['generation'])
    details = dict(model=base.name, rows=rows, cards=cards, backend='Transformers BF16 SDPA, batch 1, greedy KV cache',
                   prompt_tokens=256, decode_steps=128, warmups=1, repeats=5, kl='teacher || checkpoint, 8 x 511 positions on WikiText-2 test',
                   tokens_sha256=hashlib.sha256(blocks.numpy().tobytes()).hexdigest(),
                   mmlu='5-shot 57 subjects 14042 test questions, chat template, weighted accuracy',
                   search_fitness=meta['final_train_fitness'])
    save(out/'metrics.json',details)
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['generation','kl_nats','mmlu_pct','decode_tok_s','ms_per_token','first_ms','peak_gib','reused_from'],extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    draw(details,out)
    print('[SUCCESS]', out/'curves.png')


def draw(details, out):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (3840, 1440), 'white')
    d = ImageDraw.Draw(im)
    ink, grey, guide = '#112840', '#566779', '#dbe3e9'
    def label(x,y,text,size,anchor='lm',color=ink,bold=False):
        try:
            font=ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',size)
        except OSError:
            font=ImageFont.load_default(size=size)
        d.text((x,y),str(text),font=font,fill=color,anchor=anchor,
               stroke_width=1 if bold else 0)
    rows=details['rows']
    series=rows[1:]
    last=series[-1]['generation']
    label(90,95,'DarwinLM  /  '+details['model'],64,bold=True)
    for x in range(2510,2660,34):
        d.line((x,95,x+17,95),fill=grey,width=6)
    label(2700,95,'Original model',42)
    d.line((3150,95,3290,95),ink,7)
    d.ellipse((3206,81,3234,109),fill=ink)
    label(3320,95,'Pruned model',42)
    d.line((90,180,3750,180),guide,4)
    specs=[('kl_nats','KL divergence (nats)','#1268ae',4),
           ('mmlu_pct','MMLU 5-shot (%)','#097861',2),
           ('decode_tok_s','Decode (tokens/s)','#9c4d16',2)]
    for j,(key,title,color,prec) in enumerate(specs):
        offset=80+1240*j
        label(offset+10,288,title,56,bold=True)
        base=rows[0][key]
        vals=[r[key] for r in rows]
        label(offset+10,394,f'Original   {base:.{prec}f}',39,color=grey)
        label(offset+1110,394,f'G{last}   {vals[-1]:.{prec}f}',42,'rm',color,True)
        lo,hi=min(vals+[base]),max(vals+[base])
        span=max(hi-lo,abs(base)*0.08,0.001)
        lo=max(0,lo-0.18*span)
        hi=hi+0.22*span
        if key=='mmlu_pct':
            hi=min(100.,hi)
        left,right=offset+196,offset+1110
        top,bottom=528,1150
        def y(v): return bottom-(v-lo)/(hi-lo)*(bottom-top)
        def x(g): return left+g/max(last,1)*(right-left)
        for tick in range(5):
            v=lo+(hi-lo)*tick/4
            d.line((left,y(v),right,y(v)),guide,3)
            label(left-30,y(v),f'{v:.{4 if hi-lo<0.1 else 2}f}',36,'rm',grey)
        for a in range(left,right,34):
            d.line((a,y(base),a+18,y(base)),grey,5)
        for a,b in zip(series,series[1:]):
            if b['generation']==a['generation']+1:
                d.line((x(a['generation']),y(a[key]),x(b['generation']),y(b[key])),color,9)
        for r in series:
            g=r['generation']
            xx,yy=x(g),y(r[key])
            d.ellipse((xx-16,yy-16,xx+16,yy+16),fill=color,outline='white',width=3)
            if len(series)<=7 or g in (0,last) or (g%math.ceil(last/6)==0 and g<last-0.1*last):
                label(xx,bottom+63,'G'+str(g),40,'mm')
    d.line((90,1295,3750,1295),guide,4)
    note='G0 = uniform pruning'
    if 'reused_from' in series[0]:
        note+=f"  /  same config as G{series[0]['reused_from']}"
    if len(series)<last+1:
        note+='  /  missing generations omitted'
    label(90,1363,note,37)
    label(3750,1363,'WikiText-2   /   14,042 questions   /   BF16   /   batch 1   /   256 + 128 tokens',37,'rm')
    im.save(out/'curves.png')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--db',type=Path,default=ROOT/'outputs/qwen25_7b_kl_test_v3/db')
    parser.add_argument('--cards',default='0,1,2,3,4,5,6,7')
    parser.add_argument('--cpu-first', action='store_true', help='Stage HF weights on CPU before device placement, use report_cpu_first/')
    parser.add_argument('--probe-only', action='store_true', help='Only run two test questions on the first card')
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--test-file',type=Path,default=ROOT/'data/wikitext2_test.jsonl')
    report(parser.parse_args())
