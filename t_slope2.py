import qp, exact, math, random, collections
import t_slope as S
rng = random.Random(7)
print('slope s = m * 10^e, 200 mantissas a decade; the share each code leaves short of the optimum, and of those the share through "lowest"')
for name, a in (('sum 1,-1,-1', [1.0, -1.0, -1.0]), ('sum 1,2,3', [1.0, 2.0, 3.0]), ('sum 0.3,0.7,1.9', [0.3, 0.7, 1.9])):
    print(name)
    for e in (-3, -8, -12, -16, -20, -25, -30, -32, -34, -40, -80, -150, -200, -300):
        t = collections.Counter()
        for _ in range(200):
            s = rng.uniform(1, 10) * 10.0 ** e
            o, n = S.run(s, a)
            t['old short'] += o[2] != 'opt'; t['new short'] += n[2] != 'opt'; t['lost'] += (o[2] == 'opt' and n[2] != 'opt'); t['lowest'] += (n[2] != 'opt' and bool(n[4]))
            t['wrong'] += (o[2] == 'NOT-OPT') + (n[2] == 'NOT-OPT')
        print('   1e%d' % e, dict(t))
