"""Animation: heat spreading through the module stack after the IGBT die is switched on at rated loss.

Cross-section through the die centre (the axisymmetric field mirrored about r = 0), log-spaced time.
Thin layers are drawn on a stretched vertical scale so each one is visible. Writes figures/heat_spreading.gif
and .mp4.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pmod import stack as S             # noqa: E402
from pmod.fv import AxiFV, log_steps    # noqa: E402
from pmod.losses import Inverter, average_losses   # noqa: E402

inv = Inverter()
P = float(average_losses(inv, inv.i_peak_die(inv.s_rated))[0])
model = AxiFV(S.base_module(), refine=1.5)
dts = log_steps(30.0, 1e-5, 1.02)
t_end = np.cumsum(dts)
targets = np.logspace(-4, np.log10(30.0), 90)
record = sorted({int(np.searchsorted(t_end, x)) for x in targets if np.searchsorted(t_end, x) < len(dts)})
res = model.transient(np.full(len(dts), P), dts, record=set(record))
frames = res['fields']
t_ss = P * model.rth()

# stretched vertical coordinate: every layer gets a height ~ sqrt(thickness)
layers = model.stack.layers
vis = np.sqrt([l.thickness for l in layers])
vis = vis / vis.sum()
edges = np.concatenate([[0], np.cumsum(vis)])
zb = np.concatenate([[0], np.cumsum([l.thickness for l in layers])])   # physical layer boundaries
zf = np.interp(model.zf, zb, edges)                                     # faces on the stretched scale
rf_mm = model.rf * 1e3
xf = np.concatenate([-rf_mm[::-1], rf_mm[1:]])

fig, (ax, axz) = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
F0 = frames[0][1]
full = np.hstack([F0[:, ::-1], F0])
mesh = ax.pcolormesh(xf, zf, full, cmap='inferno', vmin=0, vmax=t_ss, shading='flat')
ax.set_ylim(1, 0)
ax.set_yticks(0.5 * (edges[1:] + edges[:-1]))
ax.set_yticklabels([f'{l.name} ({l.thickness * 1e3:g} mm)' for l in layers], fontsize=7)
ax.set_xlabel('distance from die centre (mm)')
ax.set_facecolor('#e8e8e8')
cb = fig.colorbar(mesh, ax=ax, fraction=0.04)
cb.set_label('temperature above coolant (K)')
title = ax.set_title('')
tz = res['t'][1:]
axz.semilogx(tz, res['tj'][1:], color='C3')
dot, = axz.plot([], [], 'o', color='k')
axz.axhline(t_ss, color='grey', ls=':', lw=0.8)
axz.set(xlabel='time (s)', ylabel='junction rise (K)', title=f'{P:.0f} W step')
fig.tight_layout()


def update(k):
    t, F = frames[k]
    mesh.set_array(np.hstack([F[:, ::-1], F]).ravel())
    title.set_text(f't = {t * 1e3:.2f} ms' if t < 1 else f't = {t:.2f} s')
    i = np.searchsorted(tz, t)
    dot.set_data([tz[min(i, len(tz) - 1)]], [res['tj'][1:][min(i, len(tz) - 1)]])
    return mesh, title, dot


anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
anim.save(ROOT / 'figures' / 'heat_spreading.gif', writer=PillowWriter(fps=12))
try:
    import imageio_ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    anim.save(ROOT / 'figures' / 'heat_spreading.mp4', writer=FFMpegWriter(fps=12, bitrate=2400))
except Exception as e:  # mp4 is optional
    print('mp4 skipped:', e)
update(len(frames) - 1)
fig.savefig(ROOT / 'figures' / 'fig6_heat_spreading_final.png')
print(len(frames), 'frames')
