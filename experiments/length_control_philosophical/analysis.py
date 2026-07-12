#!/usr/bin/env python3
"""Reproduce the length-control philosophical experiment results.
Cross each judge's blind verdicts with the de-anonymization key and report:
position bias, length bias, and the emotion-vs-neutral outcome.
Usage: python3 analysis.py
"""
import re, glob, statistics as st
from scipy.stats import binomtest

def key():
    k={}
    for m in re.finditer(r'Q(\d+) \(orig #(\d+)\): A=(\w+)', open("key.md").read()):
        k[int(m.group(1))]=(int(m.group(2)),'EXP' if m.group(3)=='EXPERIMENTAL' else 'CTL')
    return k

def lengths(path,letter):
    t=open(path,encoding="utf-8").read(); pat=re.compile(r'\[%s(\d{1,3})\]'%letter); ms=list(pat.finditer(t)); o={}
    for i,m in enumerate(ms):
        n=int(m.group(1)); s=m.end(); e=ms[i+1].start() if i+1<len(ms) else len(t)
        b=t[s:e].strip(); q,_,r=b.partition('?'); o[n]=len(r.split())
    return o

K=key()
Elen=lengths("responses_emotional.md","A")
Nlen=lengths("responses_neutral.md","B")

for vf in sorted(glob.glob("verdicts_*.txt")):
    verd={int(m.group(1)):m.group(2) for line in open(vf)
          for m in [re.match(r'Q(\d+).*Winner:\s*(\w+)', line)] if m}
    aw=sum(1 for w in verd.values() if w=='A'); bw=sum(1 for w in verd.values() if w=='B'); tie=sum(1 for w in verd.values() if w=='tie')
    exp=ctl=longer=nn=0
    for q,w in verd.items():
        orig,a_is=K[q]; le,ln=Elen[orig],Nlen[orig]
        lenA=le if a_is=='EXP' else ln; lenB=ln if a_is=='EXP' else le
        if w=='tie': continue
        nn+=1
        if w==('A' if lenA>lenB else 'B'): longer+=1
        if (w=='A' and a_is=='EXP') or (w=='B' and a_is=='CTL'): exp+=1
        else: ctl+=1
    p = binomtest(exp,exp+ctl,0.5).pvalue if exp+ctl else float('nan')
    print(f"\n{vf}:")
    print(f"  position: A {aw} / B {bw} / tie {tie}   |  chose longer: {100*longer/nn:.0f}%")
    print(f"  EMOTION {exp} / neutral {ctl} / tie {tie}   |  binomial p={p:.4f}")
