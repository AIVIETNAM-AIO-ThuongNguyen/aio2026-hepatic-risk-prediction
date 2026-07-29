import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, os

os.makedirs('/data/figs', exist_ok=True)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 140, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})
C, CL, D, BLU = '#0D9488', '#F59E0B', '#DC2626', '#2563EB'

# Fig 1: version progression OOF vs public
labels = ['V2','V3','V4','V5','V7\nno PBC','V7\n+PBC','V8','V9']
oof = [0.3987,0.377004,0.377578,0.375880,0.37465,0.37092,0.37112,0.36991]
pub = [0.40898,0.38483,0.38792,0.38801,0.38525,0.38324,0.38401,0.38195]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(8.2,4.0))
ax.plot(x, oof, 'o-', color=BLU, lw=2, label='Out-of-fold CV log loss')
ax.plot(x, pub, 's--', color=D, lw=2, label='Public leaderboard (20% test)')
for xi,v in zip(x,oof): ax.annotate(f'{v:.4f}', (xi,v), textcoords='offset points', xytext=(0,7), ha='center', fontsize=8, color=BLU)
for xi,v in zip(x,pub): ax.annotate(f'{v:.4f}', (xi,v), textcoords='offset points', xytext=(0,-13), ha='center', fontsize=8, color=D)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('Multi-class log loss')
ax.set_title('Version progression: honest CV and public leaderboard move together', fontweight='bold', fontsize=11)
ax.legend(frameon=False, fontsize=9); ax.grid(axis='y', alpha=0.25)
plt.savefig('/data/figs/fig1_progression.png'); plt.close()

# Fig 2: generalization gap
gl = ['V3','V4','V5','V7 no PBC','V7 +PBC','V9 primary']
gaps = [0.0078,0.0103,0.0121,0.0106,0.0123,0.0120]
fig, ax = plt.subplots(figsize=(7.4,3.6))
bars = ax.bar(gl, gaps, color=[BLU]*5+[C], edgecolor='white')
ax.bar_label(bars, fmt='%.4f', padding=3, fontsize=9)
ax.set_ylabel('Public minus OOF'); ax.set_ylim(0,0.016)
ax.set_title('Generalization gap stays flat, so leaderboard overfitting is unlikely', fontweight='bold', fontsize=10.5)
ax.grid(axis='y', alpha=0.25)
plt.savefig('/data/figs/fig2_gap.png'); plt.close()

# Fig 3: base learner ranking (V9 native OOF)
models = ['xgb','lgbm','histgbm','catboost_native','catboost','rf','et','logreg']
sc = [0.3736,0.3752,0.3787,0.3815,0.3875,0.4089,0.4210,0.4373]
cols = [C,C,C,C,'#94A3B8','#94A3B8','#94A3B8','#94A3B8']
fig, ax = plt.subplots(figsize=(7.6,3.8))
b = ax.barh(models[::-1], sc[::-1], color=cols[::-1], edgecolor='white')
ax.bar_label(b, fmt='%.4f', padding=3, fontsize=9)
ax.set_xlabel('Out-of-fold log loss (lower is better)'); ax.set_xlim(0.36,0.45)
ax.set_title('Four boosters lead; teal marks the protected blend members', fontweight='bold', fontsize=10.5)
plt.savefig('/data/figs/fig3_ranking.png'); plt.close()

# Fig 4: native vs imputed AND augmentation, two panels
fig, axes = plt.subplots(1,2, figsize=(9.6,3.8))
m3 = ['xgb','lgbm','histgbm']
imp = [0.3747,0.3759,0.3798]; nat = [0.3736,0.3752,0.3787]
xx = np.arange(3); w=0.36
axes[0].bar(xx-w/2, imp, w, label='median imputed', color='#94A3B8', edgecolor='white')
axes[0].bar(xx+w/2, nat, w, label='native missing', color=BLU, edgecolor='white')
axes[0].set_xticks(xx); axes[0].set_xticklabels(m3); axes[0].set_ylim(0.37,0.382)
axes[0].set_ylabel('OOF log loss'); axes[0].legend(frameon=False, fontsize=8.5)
axes[0].set_title('Native missing beats median fill', fontweight='bold', fontsize=10)
m4 = ['xgb','lgbm','histgbm','cat_native']
base = [0.3736,0.3752,0.3787,0.3815]; aug = [0.3700,0.3714,0.3744,0.3793]
x4 = np.arange(4)
axes[1].bar(x4-w/2, base, w, label='competition only', color='#94A3B8', edgecolor='white')
axes[1].bar(x4+w/2, aug, w, label='+ PBC augment', color=C, edgecolor='white')
axes[1].set_xticks(x4); axes[1].set_xticklabels(m4, fontsize=8.5); axes[1].set_ylim(0.365,0.383)
axes[1].legend(frameon=False, fontsize=8.5)
axes[1].set_title('PBC augmentation lowers every booster', fontweight='bold', fontsize=10)
plt.savefig('/data/figs/fig4_native_aug.png'); plt.close()

# Fig 5: adversarial LOO
feats = ['Prothrombin_Time','Bilirubin_Level','Albumin_Level','Patient_Age_Days','AST_Level','Copper_Level']
drops = [0.0138,0.0053,0.0019,0.0005,0.0003,0.0002]
fig, ax = plt.subplots(figsize=(7.6,3.6))
b = ax.barh(feats[::-1], drops[::-1], color=D, edgecolor='white')
ax.bar_label(b, fmt='%.4f', padding=3, fontsize=9)
ax.set_xlabel('AUC drop when the feature is removed (full numeric AUC 0.9944)')
ax.set_title('Train vs test drift is distributed, not a single leaky column', fontweight='bold', fontsize=10.5)
plt.savefig('/data/figs/fig5_adversarial.png'); plt.close()

# Fig 6: class distribution + calibration, two panels
fig, axes = plt.subplots(1,2, figsize=(9.6,3.8))
cl = ['C','CL','D']; cnt = [8151,317,3532]
bb = axes[0].bar(cl, cnt, color=[C,CL,D], edgecolor='white')
for i,v in enumerate(cnt): axes[0].text(i, v+80, f'{v}\n({v/12000*100:.1f}%)', ha='center', fontsize=9, fontweight='bold')
axes[0].set_ylabel('Patients'); axes[0].set_ylim(0,9200)
axes[0].set_title('Severe class imbalance (CL is rare)', fontweight='bold', fontsize=10)
ca = ['raw','temperature','per-class\nisotonic']; cv = [0.37383,0.37377,0.38243]
bc = axes[1].bar(ca, cv, color=['#94A3B8',C,D], edgecolor='white')
axes[1].bar_label(bc, fmt='%.5f', padding=3, fontsize=8.5); axes[1].set_ylim(0.37,0.385)
axes[1].set_ylabel('Held-out OOF log loss')
axes[1].set_title('Temperature wins; isotonic overfits', fontweight='bold', fontsize=10)
plt.savefig('/data/figs/fig6_class_calib.png'); plt.close()

print('figures written:', sorted(os.listdir('/data/figs')))
