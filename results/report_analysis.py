"""Recompute the local evidence used in the project report (no training)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from models.mlp import ChessMLP
from models.resnet import ChessResNet

OUT = ROOT / 'results' / 'report'
OUT.mkdir(exist_ok=True)
df = pd.read_csv(ROOT / 'data/raw/chess_positions.csv')
stats = {'rows': len(df), 'columns': list(df), 'missing': df.isna().sum().to_dict(),
         'duplicates': int(df.duplicated().sum()), 'turn': df.turn.value_counts().to_dict(),
         'cp_count': int(df.cp.notna().sum()), 'mate_count': int(df.mate.notna().sum()),
         'cp_summary': df.cp.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).to_dict(),
         'depth_summary': df.depth.describe().to_dict(),
         'knodes_summary': df.knodes.describe().to_dict(),
         'variations': df.num_variations.value_counts().sort_index().to_dict(),
         'top_moves': df.best_move.value_counts().head(10).to_dict()}
keys = df.fen.str.split().str[:4].str.join(' ')
stats['unique_position_keys'] = keys.nunique()
invalid_positions = invalid_moves = 0
pieces, legal, check = [], [], []
for row in df.itertuples(index=False):
    b = chess.Board(row.fen)
    invalid_positions += not b.is_valid()
    invalid_moves += chess.Move.from_uci(row.best_move) not in b.legal_moves
    pieces.append(len(b.piece_map()))
    legal.append(b.legal_moves.count())
    check.append(b.is_check())
stats.update(invalid_positions=int(invalid_positions), invalid_moves=int(invalid_moves),
             invalid_evaluations=int((df.cp.isna() == df.mate.isna()).sum()),
             pieces_summary=pd.Series(pieces).describe().to_dict(),
             legal_summary=pd.Series(legal).describe().to_dict(), check_count=int(sum(check)))
vocab = json.loads((ROOT/'data/processed/move_vocabulary.json').read_text())
splits, split_keys = {}, {}
for split in ['train','val','test']:
    frame = pd.read_csv(ROOT/f'data/processed/{split}_positions.csv')
    y = np.load(ROOT/f'data/processed/y_value_{split}.npy')
    yp = np.load(ROOT/f'data/processed/y_policy_{split}.npy')
    expected = np.tanh(np.where(frame.cp.notna(), frame.cp, np.sign(frame.mate)*20000)/400)
    assert np.allclose(y, expected, atol=1e-7)
    assert np.array_equal(yp, frame.best_move.map(vocab).to_numpy())
    split_keys[split] = set(frame.fen.str.split().str[:4].str.join(' '))
    splits[split] = dict(n=len(frame), white_pct=float((frame.turn=='w').mean()*100),
                        mate_pct=float(frame.mate.notna().mean()*100), value_mean=float(y.mean()),
                        value_std=float(y.std()), saturated_pct=float((np.abs(y)>.95).mean()*100),
                        classes=int(frame.best_move.nunique()),
                        unseen_from_train=int((~frame.best_move.isin(pd.read_csv(ROOT/'data/processed/train_positions.csv').best_move)).sum()))
stats['splits'] = splits
stats['overlaps'] = {f'{a}_{b}':len(split_keys[a]&split_keys[b]) for a,b in [('train','val'),('train','test'),('val','test')]}
assert sum(s['n'] for s in splits.values()) == len(df)
assert len(set.union(*split_keys.values())) == len(df)
stats['vocabulary_size'] = len(vocab)
stats['observed_classes'] = df.best_move.nunique()
stats['top10_pct'] = float(df.best_move.value_counts().head(10).sum()/len(df)*100)
train = pd.read_csv(ROOT/'data/processed/train_positions.csv')
freq = train.best_move.value_counts()
test = pd.read_csv(ROOT/'data/processed/test_positions.csv')
stats['frequency_baseline'] = {f'top{k}':float(test.best_move.isin(freq.head(k).index).mean()) for k in [1,5]}
ytrain = np.load(ROOT/'data/processed/y_value_train.npy')
ytest = np.load(ROOT/'data/processed/y_value_test.npy')
stats['value_baseline'] = {'mean_mse':float(np.mean((ytest-ytrain.mean())**2)),
                          'median_mae':float(np.mean(np.abs(ytest-np.median(ytrain))))}
stats['models'] = {}
for name, cls in [('mlp',ChessMLP),('resnet',ChessResNet)]:
    model = cls()
    ck = torch.load(ROOT/f'checkpoints/{name}_100000_best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(ck['model_state_dict'])
    h = pd.read_csv(ROOT/f'results/metrics/{name}_100000_history.csv')
    assert ck['epoch'] == int(h.loc[h.val_loss.idxmin(),'epoch'])
    stats['models'][name] = {'parameters':sum(p.numel() for p in model.parameters()),
                            'best_epoch':ck['epoch'], 'epochs':len(h),
                            'seconds':float(h.epoch_time.sum()), 'mean_epoch_seconds':float(h.epoch_time.mean()),
                            'checkpoint_val':ck['val_metrics'],
                            'parameter_groups':{key:sum(p.numel() for p in module.parameters()) for key,module in model.named_children()}}
(OUT/'analysis.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig, axes = plt.subplots(2,2,figsize=(11,7))
axes[0,0].hist(df.cp.dropna().clip(-2000,2000),bins=55,color='#285f8f')
axes[0,0].set(title='Оценки CP (края обрезаны на ±2000)',xlabel='Сантипешки',ylabel='Число позиций')
axes[0,1].hist(df.depth,bins=30,color='#285f8f')
axes[0,1].set(title='Глубина анализа',xlabel='Глубина',ylabel='Число позиций')
axes[1,0].hist(pieces,bins=np.arange(1.5,33.5),color='#285f8f')
axes[1,0].set(title='Материальная насыщенность',xlabel='Число фигур с пешками',ylabel='Число позиций')
axes[1,1].hist(np.concatenate([np.load(ROOT/f'data/processed/y_value_{s}.npy') for s in splits]),bins=40,color='#285f8f')
axes[1,1].set(title='Нормализованная целевая оценка',xlabel='tanh(evaluation / 400)',ylabel='Число позиций')
fig.tight_layout(); fig.savefig(OUT/'eda_distributions.png',dpi=160); plt.close(fig)
fig, axes = plt.subplots(1,2,figsize=(11,4))
df.best_move.value_counts().head(10).plot.bar(ax=axes[0],color='#285f8f')
axes[0].set(title='10 наиболее частых целевых ходов',ylabel='Число позиций',xlabel='UCI')
axes[1].hist(legal,bins=40,color='#b87333')
axes[1].set(title='Число допустимых ходов',xlabel='Допустимые ходы',ylabel='Число позиций')
fig.tight_layout(); fig.savefig(OUT/'eda_moves.png',dpi=160); plt.close(fig)
fig, axes = plt.subplots(2,2,figsize=(11,7))
for name,color in [('mlp','#285f8f'),('resnet','#b87333')]:
    h = pd.read_csv(ROOT/f'results/metrics/{name}_100000_history.csv')
    for ax,metric,title in zip(axes.flat,['loss','policy_loss','top1','mse'],['Общая функция потерь','Policy: CrossEntropy','Точность Top-1','Value: MSE']):
        ax.plot(h.epoch,h[f'train_{metric}'],color=color,linestyle='--',label=f'{name.upper()} train')
        ax.plot(h.epoch,h[f'val_{metric}'],color=color,label=f'{name.upper()} val')
        ax.set(title=title,xlabel='Эпоха'); ax.legend(fontsize=7); ax.grid(alpha=.15)
fig.tight_layout(); fig.savefig(OUT/'training_curves.png',dpi=160); plt.close(fig)
comparison = pd.read_csv(ROOT/'results/metrics/comparison_100000.csv')
fig, axes = plt.subplots(1,3,figsize=(11,3.5))
for ax,metric,title,mult in zip(axes,['top1','top5','mse'],['Top-1, % ↑','Top-5, % ↑','MSE ↓'],[100,100,1]):
    bars=ax.bar(comparison.model,comparison[metric]*mult,color=['#285f8f','#b87333'])
    ax.set(title=title); ax.bar_label(bars,fmt='%.3f',padding=3); ax.margins(y=.2)
fig.tight_layout(); fig.savefig(OUT/'test_comparison.png',dpi=160); plt.close(fig)
print(json.dumps(stats,ensure_ascii=False,indent=2))
