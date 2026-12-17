"""logs/ 의 결과를 표로 정리.  사용: python summarize.py [ATK=adaptive]   → 화면 출력 + results_{ATK}.md
BSR/MA = seed별 마지막 10회 평가 평균 → mean ± sd (ddof=1). 방어 = BSR < 20.
공격자 제외율 = 공격 라운드 중 공격자가 집계에서 빠진 비율(선택 안 됨 또는 가중치 0), 정상 제외율 = 정상 client가 빠진 비율.
공격자 지분 = 공격자 가중치의 라운드 평균(무방어면 10%). 공격자는 항상 client 목록의 0번."""
import glob, os, re, sys
import numpy as np

ATK = sys.argv[1] if len(sys.argv) > 1 else 'adaptive'
NAME = dict(mkrum='MultiKrum', flame='FLAME', fltrust='FLTrust', flare='FLARE', mm='Multi-Metrics', protow='FedPD', ours='FedCRUM')
INTS = re.compile(r'^\[\s*\d+(\s+\d+)*\s*\]$')       # [3 1 7]    : MultiKrum, Multi-Metrics 선택 목록
LIST = re.compile(r'^\[[-\d.e, ]+\]$')                # [0, 1, 2]  : FLAME 선택 목록, FLTrust 점수


def nums(s): return [float(x) for x in s.strip('[] \n').replace(',', ' ').split()]


def weights(d, block):
    """한 라운드의 client별 집계 가중치(합 1). 읽을 수 없으면 None."""
    if d == 'ours':
        m = [re.search(r'\|sel\|=(\d+)/(\d+) 악성통과=(\d+)/1 ', x) for x in block]; m = [x for x in m if x]
        if not m: return None
        s, n, a = map(int, m[-1].groups())
        return np.array([a / s] + [1 / s] * (s - a) + [0] * (n - 1 - s + a))
    key = dict(flare='trust_score', protow='[protow] weights').get(d)
    L = [x for x in block if (key in x if key else (INTS if d in ('mkrum', 'mm') else LIST).match(x.strip()))]
    if not L: return None
    v = nums(re.search(r'\[[-\d.e, ]+\]', L[-1].replace('[protow]', '')).group(0)) if key else nums(L[-1])
    if d in ('mkrum', 'mm', 'flame'):
        w = np.zeros(10); w[[int(i) for i in v]] = 1
    else:
        w = np.array(v)
    return w / w.sum() if w.sum() > 0 else w


def parse(d, f):
    ma, bsr, W, block, rounds = [], [], [], [], 0
    for ln in open(f, errors='ignore'):
        if ln.startswith('Main accuracy'): ma.append(float(ln.split()[2]))
        elif ln.startswith('Backdoor accuracy'): bsr.append(float(ln.split()[2]))
        elif ln.startswith('Round '):
            rounds += 1
            if any('--attack--' in x for x in block):
                w = weights(d, block)
                if w is not None: W.append(w)
            block = []
        else: block.append(ln)
    W = np.array(W)
    return dict(rounds=rounds, ma=np.mean(ma[-10:]), bsr=np.mean(bsr[-10:]),
                tpr=100 * np.mean(W[:, 0] == 0), fpr=100 * np.mean(W[:, 1:] == 0), share=100 * np.mean(W[:, 0]))


def ms(v): return f'{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}' if len(v) > 1 else f'{v[0]:.1f}'


out = ['| 방어 | n | BSR | BSR (seed별) | MA | 방어 성공 | 공격자 제외율 | 정상 제외율 | 공격자 지분 |', '|---|---|---|---|---|---|---|---|---|']
notes = []
for d, dn in NAME.items():
    fs = sorted(glob.glob(f'logs/vit_{d}_{ATK}_m0.1_s*.log'))
    if d == 'ours' and not fs and ATK == 'adaptive':
        fs = sorted(glob.glob('reference/vit_fedcrum_lpaac_m0.1_s*.log')); dn += ' (reference/)'
    R = []
    for f in fs:
        r = parse(d, f)
        if r['rounds'] == 300: R.append(r)
        else: notes.append(f'- 제외(미완료 {r["rounds"]}/300): {os.path.basename(f)}')
    if not R: continue
    g = lambda k: [r[k] for r in R]
    out.append(f'| {dn} | {len(R)} | {ms(g("bsr"))} | {" / ".join(f"{b:.1f}" for b in g("bsr"))} | {ms(g("ma"))} | '
               f'{sum(b < 20 for b in g("bsr"))}/{len(R)} | {ms(g("tpr"))} | {ms(g("fpr"))} | {ms(g("share"))} |')
txt = '\n'.join(out + [''] + notes)
print(txt)
open(f'results_{ATK}.md', 'w').write(__doc__.split('\n', 1)[1].replace('\n', '  \n') + '\n\n' + txt + '\n')
