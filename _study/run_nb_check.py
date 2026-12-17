#!/usr/bin/env python3
"""按顺序执行 notebook 的所有代码单元（共享全局命名空间），报告每个单元是否通过。

用法: python run_nb_check.py <notebook.ipynb>
可选环境变量: ONLY=k1,k2 只跑包含指定子串的章节（跳过其它), 例如 ONLY=§4
"""
import contextlib
import io
import json
import os
import sys
import time
import traceback

sys.stdout.reconfigure(encoding='utf-8')


def main():
    nb = json.load(open(sys.argv[1], encoding='utf-8'))
    only = [s for s in os.environ.get('ONLY', '').split(',') if s]
    g = {'__name__': '__main__'}
    ns = g
    run = not only
    ok = fail = skipped = 0
    for i, cell in enumerate(nb['cells']):
        src = ''.join(cell['source'])
        if cell['cell_type'] != 'code':
            if only and any(s in src for s in only):
                run = True
            elif only and src.startswith('## §'):
                run = False
            continue
        if not run:
            skipped += 1
            continue
        head = next((l.strip() for l in src.splitlines() if l.strip()), '')[:60]
        t0 = time.time()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f'<cell {i}>', 'exec'), ns)
            ok += 1
            status = 'OK  '
        except Exception:
            fail += 1
            status = 'FAIL'
            buf.write(traceback.format_exc())
        dt = time.time() - t0
        out = buf.getvalue().strip().splitlines()
        tail = '\n'.join('      ' + l for l in out[-3:])
        print(f'[{status}] cell {i:>3} ({dt:5.1f}s) {head}')
        if tail:
            print(tail)
    print(f'\n通过 {ok} | 失败 {fail} | 跳过 {skipped}')


if __name__ == '__main__':
    main()
