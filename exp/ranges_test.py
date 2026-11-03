"""The compile-time range pass on the movement stage. ranges_test.py"""
import sys, time; sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
from compiler import Circuit
import control as ct, ranges

t0 = time.time(); c = Circuit(); ct.control_stage(c); c.finish(); t1 = time.time()
r = ranges.analyse(c); t2 = time.time()
print(f'compile {t1 - t0:.1f} s, range pass {t2 - t1:.1f} s, {c.n} channels')
ranges.report(r)
