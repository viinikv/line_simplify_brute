import numpy as np
from matplotlib import pyplot as plt
from scipy.interpolate import interp1d

from simplification.cutil import simplify_coords, simplify_coords_vw
from line_simplify_brute import simplify_coords_brute

data=[]
with open("sample_data.txt") as f:
    for line in f:
        x,y = map(float, line.split())
        data.append([x, y-x+0.37+x*0.005])

def ungroup(vec):
    tmp = np.array(vec)
    return (tmp[:,0], tmp[:,1])

dp = simplify_coords(data, .00135)
vw = simplify_coords_vw(data, .00053)
brute = simplify_coords_brute(data, 41)
print(len(dp), len(vw), len(brute))

fig, ax = plt.subplots(figsize=(19.2, 10.8))
ax.plot(*ungroup(data), '.', *ungroup(dp), *ungroup(vw), *ungroup(brute))
ax.legend(['data', 'Douglas-Peucker', 'Visvalingam–Whyatt', 'Brute force'])
ax.set_axis_off()
plt.xlim([0, 30])
plt.tight_layout(pad=0.05)
plt.savefig("simplified.svg")

datax, datay = ungroup(data)

def geterror(vec):
    x, y = ungroup(vec)
    func = interp1d(x, y, kind='linear')
    interp = func(datax)
    values = np.sort(np.abs(datay-interp))
    return (np.linspace(0, 100, len(values)), values)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(*geterror(dp), *geterror(vw), *geterror(brute))
plt.xlim([0, 100])
plt.ylim([0, 0.00175])
ax.legend(['Douglas-Peucker', 'Visvalingam–Whyatt', 'Brute force'], loc='upper left')
ax.set_xlabel("Percentile")
ax.set_ylabel("Absolute error")
plt.subplots_adjust(left=0.1, right=0.95, top=0.95, bottom=0.1)
plt.savefig("percentile_error.svg")
