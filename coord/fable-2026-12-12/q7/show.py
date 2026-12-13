"""Compact view of a q7 log: python3 -I show.py <log>"""
import re, sys
tag = ''
for l in open(sys.argv[1]):
    if l.startswith('Q7='):
        tag = l.strip(); continue
    if not l.startswith('nu'):
        print(tag, l.strip()); continue
    g = re.match(r"nu \(\s*(\d+),\s*(\w+)\]: rows\s+(\d+), bound under phi ([\d.]+), floor above bound ([\d.]+) \| true-phi gate withholds\s+(\d+): served here\s+(\d+) \(([\d.NaN]+)\), their mse ([\d.NaN]+), reading ([\d.NaN]+), true reading ([\d.NaN]+) \| true-phi gate serves\s+(\d+): served here\s+(\d+) \(([\d.NaN]+)\).*all served: mse/reading ([\d.NaN]+), mse ([\d.NaN]+); served before any positive target (\d+)", l).groups()
    print(f"  ({g[0]:>2},{g[1]:>3}] rows {g[2]:>6} | bound<phi {g[3]} | should-withhold {g[5]:>6}: served {g[6]:>5} ({g[7]}) mse {g[8]} | should-serve {g[11]:>6}: served {g[12]:>6} ({g[13]}) | served: mse/read {g[14]} mse {g[15]} | no-positive {g[16]}")
