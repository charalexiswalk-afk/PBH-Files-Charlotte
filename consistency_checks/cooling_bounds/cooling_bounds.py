"""
Author: Charlotte Walker

Description:
Free-free cooling bounds at zero relative velocity.

This extends the cooling check in src/consistency_checks_vrel0.py and
Consistency Checks.pdf in PBH-Files-Charlotte. I use Roy Chowdhury's
pbh17 package and single_branch_luminosity.py to evaluate the near-horizon
cooling estimate from Eq. (A5) of Ali-Haimoud & Kamionkowski (2017).

The first plot maps Cff across mass and redshift for the single branch.
The second shows the maximum Cff over redshift for each mass. The third
compares the three ionization cases at fixed masses. The first and third
plots also show Ht_B. Gray points have no unique validated root. 
I use v_rel = 0 and the steady Bondi rate without radiation pressure.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from pbh17.constants import alpha, k, m_e, m_p, c
from pbh17.bondi import t_B, tau
from pbh17.history import Hubble, x_e_pbh
import pbh17.luminosity as old
import single_branch_luminosity as single

def cooling(TS, mdot):
    # near-horizon cooling estimate from YAH Eq. (A5)
    return alpha * mdot * old.J(k * TS / (m_e * c**2))

def residual(logX, Y_photo, rmin):
    # write Roy's temperature equation in terms of X
    X = np.exp(logX)
    R_ratio = 2e-4 * (old.J(X) * np.log(X * m_e*c**2 / single.E_ion))**1.16
    # keep R/r_ion within the two ionization limits
    Y = Y_photo * np.clip(R_ratio, rmin, 1.0)
    X_new = old.F(Y)
    return np.log(X_new) - logX

def solve_temperature(M, Z, Tc, Tp, v_rel=0, scan=48):
    # search each side of the small jump in J at X=1
    # a sign-change scan can miss roots that only touch zero
    xe = x_e_pbh(Z)
    ta = tau(M, Z, v_rel)
    Y_photo = (2/(1+xe)) * ta/4 * (1-2.5*ta)**(1/3) * m_p/m_e
    rmin = np.broadcast_to(((1+xe)/2)**8, Tc.shape)
    lo = np.log(k*Tc/(m_e*c**2)).ravel()
    hi = np.log(k*Tp/(m_e*c**2)).ravel()
    Y, rmin = Y_photo.ravel(), rmin.ravel()
    root = np.full(lo.size, np.nan)
    count = np.zeros(lo.size, dtype=int)

    def record(idx, candidate):
        # only keep roots that actually satisfy the equation
        good = np.isfinite(candidate) & (abs(residual(candidate, Y[idx], rmin[idx])) < 1e-8)
        idx, candidate = idx[good], candidate[good]
        distinct = ~np.isfinite(root[idx]) | (abs(root[idx] - candidate) > 1e-7)
        idx, candidate = idx[distinct], candidate[distinct]
        count[idx] += 1
        root[idx] = candidate

    # the two temperatures agree for a fully ionized background
    equal = np.flatnonzero(abs(hi-lo) < 1e-12)
    record(equal, lo[equal])

    for left, right in [(lo, np.minimum(hi, -1e-10)), (np.maximum(lo, 0.0), hi)]:
        idx = np.flatnonzero((right >= left) & (hi-lo >= 1e-12))
        a, b = left[idx], right[idx]
        prev, fprev = a, residual(a, Y[idx], rmin[idx])
        record(idx[abs(fprev)<1e-10], prev[abs(fprev)<1e-10])
        for fraction in np.linspace(0, 1, scan+1)[1:]:
            nxt = a + fraction*(b-a)
            fnxt = residual(nxt, Y[idx], rmin[idx])
            crossing = (fprev*fnxt < 0) & (abs(fprev)>=1e-10) & (abs(fnxt)>=1e-10)
            ids = idx[crossing]
            if ids.size:
                l, h, fl = prev[crossing].copy(), nxt[crossing].copy(), fprev[crossing].copy()
                # bisect the interval containing a sign change
                for _ in range(42):
                    mid = (l+h)/2
                    fm = residual(mid, Y[ids], rmin[ids])
                    same = fl*fm > 0
                    l = np.where(same, mid, l)
                    fl = np.where(same, fm, fl)
                    h = np.where(same, h, mid)
                record(ids, (l+h)/2)
            hit = abs(fnxt)<1e-10
            record(idx[hit], nxt[hit])
            prev, fprev = nxt, fnxt
    # leave points with zero or several detected roots blank
    root[count != 1] = np.nan
    return (m_e*c**2/k * np.exp(root)).reshape(Tc.shape), count.reshape(Tc.shape)

def calculate(masses, z, scan=48, v_rel=0):
    # mass and redshift grid
    M, Z = masses[:, None], z[None, :]
    # use the same accretion rate for all three ionization cases
    mdot = old.mdot(M, Z, v_rel)
    HtB = Hubble(Z)*t_B(M, Z, v_rel)
    Tc = old.T_S(M, Z, 'collisional', v_rel)
    Tp = old.T_S(M, Z, 'photoionization', v_rel)
    Ts, roots = solve_temperature(M, Z, Tc, Tp, v_rel, scan)
    return dict(z=z, masses=masses, collisional=cooling(Tc, mdot),
                single_branch=cooling(Ts, mdot), photoionization=cooling(Tp, mdot),
                HtB=HtB, TS=Ts, Tc=Tc, Tp=Tp, roots=roots, mdot=mdot)


def intervals(z, mask):
    # group consecutive redshift samples
    ids = np.flatnonzero(mask)
    groups = np.split(ids, np.flatnonzero(np.diff(ids)>1)+1)
    return ', '.join(f'{z[g[0]]:.1f}-{z[g[-1]]:.1f}' for g in groups if g.size) or 'none'


def summarize(d):
    masses, z, h = d['masses'], d['z'], d['HtB']
    print('Root count (0, 1, multiple):', np.sum(d['roots']==0),
          np.sum(d['roots']==1), np.sum(d['roots']>1))
    for mass in (1,100,1000,10000,100000):
        i = np.argmin(abs(np.log(masses/mass)))
        print(f'\nM = {masses[i]:g} solar masses')
        for label in ('collisional','single_branch','photoionization'):
            a = d[label][i]; j = np.nanargmax(a)
            print(f'  {label:16s} max {a[j]:.5g} at z={z[j]:.2f}; '
                  f'HtB={h[i,j]:.4g}; Cff>=1: {intervals(z,a>=1)}')
        print('  HtB >= 1:', intervals(z,h[i]>=1))
    for label in ('collisional','single_branch','photoionization'):
        a = d[label]
        for limit in (np.inf, 1, .1):
            mask = (a>=1) & (h<limit)
            print(label, 'HtB <', limit, 'lowest sampled mass with Cff>=1:',
                  f'{masses[np.where(mask)[0].min()]:.5g}' if mask.any() else 'none')
        mask = a>=1
        print(label, 'minimum HtB among Cff>=1 points:',
              np.min(h[mask]) if mask.any() else 'none')

def check_source(d):
    # check 80 of the accepted roots using Roy's original equation
    good = np.argwhere(d['roots']==1)
    indices = good[np.linspace(0,len(good)-1,80,dtype=int)]
    errors = []
    for i,j in indices:
        T = d['TS'][i,j]; M,z = d['masses'][i],d['z'][j]
        errors.append(abs(single.temperature_residual(np.log(T),M,z,0)))
    print('Largest original-equation residual (80 sampled valid roots):',max(errors))
    assert max(errors)<1e-7
    good = d['roots']==1
    assert np.all(d['TS'][good]>=d['Tc'][good]*(1-1e-8))
    assert np.all(d['TS'][good]<=d['Tp'][good]*(1+1e-8))


def redshift_ticks(ax):
    ticks = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'))
    ax.xaxis.set_minor_formatter(NullFormatter())

def first_cooling_point(d):
    # find the first sampled mass with Cff >= 1
    a = d['single_branch']
    rows = np.flatnonzero(np.any(a >= 1, axis=1))
    if not rows.size:
        return None
    i = rows[0]
    j = np.nanargmax(a[i])
    return i, j

def plot_bounds(d, out):
    z, masses, h = d['z'], d['masses'], d['HtB']
    a = d['single_branch']
    colors = ['#d6e9df', '#f9e0a0', '#d27065']
    blue = '#183d70'
    cmap = ListedColormap(colors)
    cmap.set_bad('#8e949b')
    category = np.ma.masked_invalid(
        np.where(np.isfinite(a), np.digitize(a, [0.1, 1]), np.nan))

    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    ax.pcolormesh(z, masses, category, cmap=cmap,
                  norm=BoundaryNorm([-.5, .5, 1.5, 2.5], 3), shading='auto')
    ax.set(xscale='log', yscale='log', xlabel='Redshift $z$',
           ylabel=r'PBH mass $M/M_\odot$', xlim=(z[0], z[-1]),
           ylim=(masses[0], masses[-1]))
    redshift_ticks(ax)
    ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(6)))
    ax.tick_params(axis='both', labelsize=11)
    for level, style in [(0.1, '--'), (1, '-')]:
        contour = ax.contour(z, masses, h, levels=[level], colors=blue,
                             linestyles=style, linewidths=2)
        j = np.argmin(abs(z - 2900))
        ax.clabel(contour, fmt={level: rf'$Ht_B={level:g}$'},
                  manual=[(z[j], level*masses[0]/h[0,j])], fontsize=11)

    # mark the lowest sampled mass that reaches unity
    point = first_cooling_point(d)
    if point is not None:
        i,j = point
        ax.hlines(masses[i], z[0], z[j], color='#333333', ls=':', lw=1.4)
        ax.vlines(z[j], masses[0], masses[i], color='#333333', ls=':', lw=1.1, alpha=.75)
        ax.scatter(z[j], masses[i], s=66, facecolor='white', edgecolor='#252525',
                   linewidth=1.8, zorder=6)
        ax.annotate(r'First sampled mass with $C_{\rm ff,S}\geq1$'+'\n'+
                    rf'$M={masses[i]:,.0f}\,M_\odot$, $z={z[j]:.0f}$',
                    xy=(z[j], masses[i]), xytext=(1450, 650),
                    arrowprops=dict(arrowstyle='->', color='#333333', lw=1.2),
                    fontsize=11, ha='left', va='center',
                    bbox=dict(boxstyle='round,pad=.35', fc='white', ec='#888888', alpha=.97))
    handles = [Patch(facecolor=colors[0], label=r'$C_{\rm ff,S}<0.1$'),
               Patch(facecolor=colors[1], label=r'$0.1\leq C_{\rm ff,S}<1$'),
               Patch(facecolor=colors[2], label=r'$C_{\rm ff,S}\geq1$'),
               Patch(facecolor='#8e949b', label='Unresolved temperature'),
               Line2D([0],[0],color=blue,ls='--',lw=2,label=r'$Ht_B=0.1$'),
               Line2D([0],[0],color=blue,lw=2,label=r'$Ht_B=1$')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,-.14),
              ncol=3, frameon=False, fontsize=10.5, columnspacing=1.5)
    ax.set_title(r'Near-horizon cooling bounds: single branch ($v_{\rm rel}=0$)',
                 fontsize=14, pad=12)
    fig.subplots_adjust(left=.12, right=.97, top=.91, bottom=.24)
    fig.savefig(out/'cooling_bounds.png', dpi=300, bbox_inches='tight', facecolor='white')

def plot_mass_maxima(d, out):
    masses = d['masses']
    styles = [('collisional', '#23668e', ':', 'Collisional'),
              ('single_branch', '#bd493e', '-', 'Single branch'),
              ('photoionization', '#268064', '--', 'Photoionization')]
    maxima = {key: np.nanmax(d[key], axis=1) for key, *_ in styles}
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11, 4.8),
                                   gridspec_kw={'width_ratios':[1.6,1]})
    for key, color, ls, label in styles:
        ax.loglog(masses, maxima[key], color=color, ls=ls, lw=2.2, label=label)
    ax.axhline(1, color='#555555', lw=1.1)
    ax.axhline(.1, color='#888888', lw=1, ls=':')
    ax.set(xlabel=r'PBH mass $M/M_\odot$', ylabel=r'Maximum $C_{\rm ff,S}$ over sampled $z$',
           xlim=(masses[0],masses[-1]), ylim=(1e-3,30), title='(a) All sampled masses')
    ax.grid(alpha=.15, which='major')
    ax.legend(loc='upper left', frameon=False, fontsize=10)
    ax.text(1.3, 1.08, r'$C_{\rm ff,S}^{\max}=1$', fontsize=10, va='bottom')
    ax.text(1.3, .108, '0.1', fontsize=10, va='bottom')
    p = first_cooling_point(d)
    if p is not None:
        i,j = p
        a = maxima['single_branch']
        ax.scatter(masses[i], a[i], s=45, color='#bd493e', edgecolor='black', zorder=5)
        ax.vlines(masses[i], 1e-3, a[i], color='#777777', ls=':', lw=1)
        ax.annotate(rf'$M={masses[i]:,.0f}\,M_\odot$', xy=(masses[i],a[i]),
                    xytext=(.52,.22), textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color='#555555'), fontsize=11)
        # show actual grid samples rather than an interpolated crossing
        lower=max(i-3,0); upper=min(i+4,len(masses))
        zoom.plot(masses[lower:upper], a[lower:upper], 'o-', color='#bd493e', lw=1.7, ms=5)
        zoom.axhline(1,color='#555555',lw=1.1)
        for n in [i-1,i]:
            if n>=0:
                zoom.scatter(masses[n],a[n],s=75,facecolor='white' if n<i else '#bd493e',
                             edgecolor='#bd493e',lw=1.8,zorder=5)
                zoom.annotate(f'{masses[n]:,.0f}\n{a[n]:.4f}', (masses[n],a[n]),
                              xytext=(-8,26) if n<i else (20,-28),textcoords='offset points',
                              ha='right' if n<i else 'left',va='bottom' if n<i else 'top',
                              arrowprops=dict(arrowstyle='-',color='#8b322a',lw=.8),
                              bbox=dict(fc='white',ec='none',alpha=.92,pad=1),
                              fontsize=10, color='#8b322a')
        zoom.set_xlim(masses[lower]*.98,masses[upper-1]*1.02)
        zoom.set_xticks([masses[i-1],masses[i],masses[min(i+2,len(masses)-1)]])
        zoom.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}'))
    zoom.set(xlabel=r'PBH mass $M/M_\odot$', ylabel=r'Maximum $C_{\rm ff,S}$',
             title='(b) Single branch near unity')
    zoom.grid(alpha=.15)
    fig.suptitle(r'Maximum cooling diagnostic over $50\leq z\leq10^4$ ($v_{\rm rel}=0$)', fontsize=14)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(out/'cooling_mass_threshold.png',dpi=300,bbox_inches='tight',facecolor='white')

def plot_comparison(d, out):
    z, masses = d['z'], d['masses']
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0), sharey=True)
    styles = [('collisional', '#23668e', ':', 'Collisional'),
              ('single_branch', '#bd493e', '-', 'Single branch'),
              ('photoionization', '#268064', '--', 'Photoionization')]
    for ax, mass in zip(axes, [1e3, 1e4, 1e5]):
        i = np.argmin(abs(np.log(masses/mass)))
        a, h = d['single_branch'][i], d['HtB'][i]
        # shade consecutive redshift samples with Cff >= 1
        ids = np.flatnonzero(a >= 1)
        groups = [g for g in np.split(ids, np.flatnonzero(np.diff(ids)>1)+1) if g.size]
        for group in groups:
            ax.axvspan(z[group[0]], z[group[-1]], color='#bd493e', alpha=.13, lw=0)
        for key, color, ls, label in styles:
            ax.loglog(z, d[key][i], color=color, ls=ls, lw=2.1, label=label)
        ax.loglog(z, h, color='#353b46', ls='-.', lw=1.7, label=r'$Ht_B$')
        ax.axhline(1, color='#777777', lw=1.1)
        ax.axhline(.1, color='#999999', lw=1, ls=':')
        ax.set(xlabel='Redshift $z$', title=rf'$10^{{{int(np.log10(mass))}}}\,M_\odot$',
               xlim=(z[0], z[-1]), ylim=(1e-3, 30))
        ax.xaxis.set_major_locator(FixedLocator([50, 100, 300, 1000, 3000, 10000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis='both', labelsize=10)
        ax.grid(axis='x', alpha=.12)

        # compare both ratios at the redshift of maximum single-branch cooling
        j = np.nanargmax(a)
        ax.vlines(z[j], min(h[j], a[j]), max(h[j], a[j]), color='#333333', ls=':', lw=1.2)
        ax.plot(z[j], a[j], 'o', ms=5, color='#bd493e', zorder=6)
        ax.plot(z[j], h[j], 'o', ms=5, color='#353b46', zorder=6)
        ranges = ', '.join(f'{z[g[0]]:.0f}–{z[g[-1]]:.0f}' for g in groups) or 'none'
        # use the empty part of each panel so the labels do not cover the curves
        x, y = (.04, .96) if mass < 1e5 else (.04, .24)
        text = '\n'.join([rf'Maximum $C_{{\rm ff,S}}={a[j]:.4g}$',
                          rf'$z={z[j]:.0f}$,  $Ht_B={h[j]:.4g}$',
                          r'$C_{\rm ff,S}\geq1$: '+(f'$z$ = {ranges}' if groups else ranges)])
        ax.text(x, y, text, transform=ax.transAxes, ha='left', va='top',
                fontsize=10, color='#a3352c', linespacing=1.3)

    axes[0].set_ylabel('Dimensionless timescale ratio')
    axes[0].yaxis.set_major_locator(FixedLocator([.001, .01, .1, 1, 10]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f'{y:g}'))
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor='#bd493e', alpha=.13))
    labels.append(r'Single branch $C_{\rm ff,S}\geq1$')
    fig.suptitle(r'Cooling and expansion versus redshift ($v_{\rm rel}=0$)', fontsize=15, y=.98)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .925),
               ncol=5, frameon=False, fontsize=10)
    fig.subplots_adjust(left=.085, right=.985, bottom=.13, top=.81, wspace=.12)
    fig.savefig(out/'cooling_branch_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')

def main():
    # save each run in a separate local folder
    out = Path.home() / 'PBH_cooling_results' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    # grid of PBH masses (solar masses) and redshifts
    masses = np.geomspace(1, 1e5, 201)
    z = np.geomspace(50, 1e4, 479)
    d = calculate(masses, z)
    check_source(d)
    summarize(d)
    np.savez_compressed(out/'cooling_bounds_data.npz',**d)
    plot_bounds(d, out)
    plot_mass_maxima(d, out)
    plot_comparison(d, out)
    print('\nSaved the figures and numerical data in', out.resolve())

if __name__ == '__main__':
    main()

