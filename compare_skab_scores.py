r"""Re-score a saved TranAD SKAB run. No training, no test-label tuning.

Place beside run_tranad_skab1.py (the folder containing vendor/).
Run: .\.venv\Scripts\python.exe .\compare_skab_scores.py --csv .\1.csv --results .\results_1csv

Gauss-S/D are adaptations to per-channel PHASE-2 SQUARED errors. Gauss-D uses
W=100, includes current observation, ddof=1, and sequential train/validation/test
history. Model reconstruction windows remain split-independent, length 10.
The normal validation set calibrates q=0.99 thresholds; tail-p uses fixed eps=.01
with consistent NATURAL logarithms. This is not a complete paper reproduction.
References:
https://arxiv.org/abs/2109.11428
https://github.com/astha-chem/mvts-ano-eval/tree/ad939855bd70f211a465b3fe939d085eaca64c5f
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score


def make_windows(x, width):
    padding = np.repeat(x[:1], width-1, axis=0)
    padded = np.concatenate([padding, x])
    return np.stack([padded[i:i+width] for i in range(len(x))])


def gaussian_scores(error, n_train, long_window=100):
    mu = error[:n_train].mean(axis=0)
    sigma = np.maximum(error[:n_train].std(axis=0, ddof=1), 1e-6)
    static = -norm.logsf((error-mu)/sigma)
    frame = pd.DataFrame(error)
    rolling_mean = frame.rolling(long_window, min_periods=long_window).mean().to_numpy()
    rolling_std = frame.rolling(long_window, min_periods=long_window).std(ddof=1).to_numpy()
    dynamic = -norm.logsf((error-rolling_mean)/np.maximum(rolling_std, 1e-6))
    # Initial dynamic rows are undefined, not silently filled with a normal score.
    return static, dynamic


def evaluate(y, pred, score, times):
    yp, yt = np.asarray(pred, bool), np.asarray(y, int)
    tp = int(((yt==1)&yp).sum());fp = int(((yt==0)&yp).sum())
    tn = int(((yt==0)&~yp).sum());fn = int(((yt==1)&~yp).sum())
    events=[]
    starts=np.flatnonzero((yt==1)&np.r_[True,yt[:-1]!=1])
    ends=np.flatnonzero((yt==1)&np.r_[yt[1:]!=1,True])
    for a,b in zip(starts,ends):
        hits=np.flatnonzero(yp[a:b+1]);first=a+int(hits[0]) if len(hits) else None
        events.append({'start':str(times.iloc[a]),'end':str(times.iloc[b]),'detected':first is not None,
                       'first_detection_delay_seconds':None if first is None else float((times.iloc[first]-times.iloc[a]).total_seconds())})
    precision=float(precision_score(yt,yp,zero_division=0))
    event_recall=float(sum(e['detected'] for e in events)/len(events)) if events else None
    composite=None if event_recall is None else (2*precision*event_recall/(precision+event_recall) if precision+event_recall else 0.)
    return {'tp':tp,'fp':fp,'tn':tn,'fn':fn,'precision':precision,
            'recall':float(recall_score(yt,yp,zero_division=0)),'f1':float(f1_score(yt,yp,zero_division=0)),
            'ap':float(average_precision_score(yt,score)) if (yt==1).any() else None,
            'normal_false_positive_rate':float(fp/(fp+tn)) if fp+tn else None,
            'event_recall':event_recall,'composite_f1':composite,'events':events}


def new_directory(base):
    destination=base;repeat=2
    while destination.exists():
        destination=base.with_name(base.name+f'_rerun{repeat}');repeat+=1
    return destination


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv',type=Path,default=Path('1.csv'))
    parser.add_argument('--results',type=Path,default=Path('results_1csv'))
    parser.add_argument('--out',type=Path,default=None)
    args=parser.parse_args()
    for file in [args.csv,args.results/'model.pt',args.results/'scaler.npz']:
        if not file.is_file():parser.error(f'File not found: {file.resolve()}')
    try:
        from vendor.tranad_core import TranAD
    except ModuleNotFoundError:
        parser.error('Place this script beside run_tranad_skab1.py, with vendor/ in the SAME directory.')
    torch.set_num_threads(2)
    # Strict weights-only load; the existing runner stored torch.__version__ as TorchVersion.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint=torch.load(args.results/'model.pt',map_location='cpu',weights_only=True)
    config=checkpoint['config'];features=config['features'];splits=config['split_rows']
    n_train=int(splits['train']);n_val=int(splits['validation']);cut=n_train+n_val
    width=int(config['window']);quantile=float(config['quantile'])
    with args.csv.open('r',encoding='utf-8-sig') as stream:firstline=stream.readline()
    df=pd.read_csv(args.csv,sep=';' if ';' in firstline else ',',encoding='utf-8-sig')
    df.columns=df.columns.str.strip()
    if 'RateRMS' in df and 'Volume Flow RateRMS' not in df:df=df.rename(columns={'RateRMS':'Volume Flow RateRMS'})
    required=['datetime','anomaly',*features]
    missing=[f for f in required if f not in df]
    if missing:parser.error(f'Missing CSV columns: {missing}')
    if len(df)!=sum(int(v) for v in splits.values()):parser.error('CSV length does not match saved model. Use the ORIGINAL CSV from that run.')
    times=pd.to_datetime(df.datetime,errors='raise')
    if times.isna().any() or not times.is_monotonic_increasing or times.duplicated().any():
        parser.error('Timestamps must be increasing, unique, and non-missing.')
    labels=pd.to_numeric(df.anomaly,errors='raise').to_numpy()
    if not np.isin(labels,[0,1]).all():parser.error('anomaly must be 0 or 1.')
    if labels[:cut].any():parser.error('The saved normal-only protocol requires normal training and validation segments.')
    raw=df[features].apply(pd.to_numeric,errors='raise').to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():parser.error('Non-finite sensor values.')
    scale=np.load(args.results/'scaler.npz',allow_pickle=False)
    if list(scale['feature_names'])!=features:parser.error('Scaler/model feature order mismatch.')
    expected_span=raw[:n_train].max(axis=0)-raw[:n_train].min(axis=0);expected_span[expected_span==0]=1.
    np.testing.assert_allclose(raw[:n_train].min(axis=0),scale['minimum'],rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(expected_span,scale['span'],rtol=1e-9,atol=1e-10)
    x=(raw-scale['minimum'])/scale['span']
    model=TranAD(len(features)).double();model.load_state_dict(checkpoint['state_dict']);model.eval()
    if width!=model.n_window:parser.error('Saved window does not match this model class.')
    if n_train<100 or n_val<2:parser.error('This W=100 comparison needs at least 100 training rows and 2 validation rows.')
    print('Loading saved model; NO retraining.',flush=True)
    print(f'Rows: {len(df)} | train/validation/test: {n_train}/{n_val}/{len(df)-cut}',flush=True)
    print(f'Model window: {width} rows | Gaussian error window: 100 rows',flush=True)
    recon=[]
    with torch.no_grad():
        for data in [x[:n_train],x[n_train:cut],x[cut:]]:
            windows=make_windows(data,width);outputs=[]
            for start in range(0,len(data),32):
                tensor=torch.tensor(windows[start:start+32],dtype=torch.float64).permute(1,0,2)
                _,phase2=model(tensor,tensor[-1:]);outputs.append(phase2[0].numpy())
            recon.append(np.concatenate(outputs))
    reconstruction=np.concatenate(recon);error=(x-reconstruction)**2
    baseline=error.mean(axis=1)
    if not np.isfinite(error).all():raise ValueError('Non-finite reconstruction errors.')
    reference=args.results/'point_scores.csv'
    if reference.is_file():
        old=pd.read_csv(reference)
        if len(old)!=len(df) or list(old.datetime)!=list(df.datetime):raise ValueError('Reference scores/CSV timestamp mismatch.')
        np.testing.assert_allclose(baseline,old.phase2_mse.to_numpy(),rtol=1e-6,atol=1e-9)
        print('PASS: reproduced original saved phase2_mse scores.',flush=True)
    static,dynamic=gaussian_scores(error,n_train,100)
    values={'baseline_mse':baseline,'gauss_s':static.sum(axis=1),'gauss_d_w100':dynamic.sum(axis=1)}
    if not all(np.isfinite(s[n_train:]).all() for s in values.values()):raise ValueError('Non-finite validation/test scores.')
    thresholds={name:float(np.quantile(s[n_train:cut],quantile)) for name,s in values.items()}
    methods=[('baseline_mse_val99','baseline_mse',thresholds['baseline_mse']),
             ('gauss_s_val99','gauss_s',thresholds['gauss_s']),
             ('gauss_d_w100_val99','gauss_d_w100',thresholds['gauss_d_w100']),
             ('gauss_d_w100_tailp_eps0.01','gauss_d_w100',float(-len(features)*np.log(.01)))]
    table=[];detailed={};export=pd.DataFrame({'datetime':df.datetime,'anomaly':labels,
        'split':['train']*n_train+['validation']*n_val+['test']*(len(df)-cut)})
    for key,score in values.items():export[key]=score
    for name,key,threshold in methods:
        score=values[key];pred=score[cut:]>threshold
        result=evaluate(labels[cut:],pred,score[cut:],times.iloc[cut:].reset_index(drop=True));result['threshold']=threshold
        detailed[name]=result
        row={k:v for k,v in result.items() if k!='events'};row['method']=name
        row['first_event_delay_seconds']=result['events'][0]['first_detection_delay_seconds'] if result['events'] else None
        table.append(row)
        export[name+'_pred']=pd.array([pd.NA]*cut+pred.astype(int).tolist(),dtype='Int64')
        export[name+'_threshold']=threshold
        print(f"{name}: TP={result['tp']} FP={result['fp']} TN={result['tn']} FN={result['fn']} | F1={result['f1']:.3f} recall={result['recall']:.3f} AP={result['ap'] if result['ap'] is not None else 'NA'}",flush=True)
    fp=(labels==0)&(np.arange(len(df))>=cut)&(baseline>thresholds['baseline_mse'])
    groups={'validation':np.arange(len(df))>=n_train,'normal_test':(np.arange(len(df))>=cut)&(labels==0),
            'baseline_false_positives':fp,'anomaly_test':(np.arange(len(df))>=cut)&(labels==1)}
    groups['validation']=(np.arange(len(df))>=n_train)&(np.arange(len(df))<cut)
    contribution_rows=[]
    for group,mask in groups.items():
        if not mask.any():continue
        average=error[mask].mean(axis=0);total=average.sum()
        for feature,channel,part in zip(features,average,average/total if total else np.zeros(len(features))):
            contribution_rows.append({'group':group,'feature':feature,'mean_squared_error':channel,'fraction_of_group_error_sum':part})
    channel_table=pd.DataFrame({'datetime':df.datetime,'split':export.split,'anomaly':labels})
    for j,feature in enumerate(features):
        channel_table[feature+'_squared_error']=error[:,j]
        channel_table[feature+'_reconstruction_raw']=reconstruction[:,j]*scale['span'][j]+scale['minimum'][j]
    destination=args.out or new_directory(Path(__file__).resolve().parent/'score_comparison_1csv')
    if destination.exists() and any(destination.iterdir()):parser.error(f'Output not empty: {destination}. Choose a NEW --out folder.')
    destination.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(table).set_index('method').to_csv(destination/'comparison.csv',encoding='utf-8-sig')
    export.to_csv(destination/'comparison_points.csv',index=False,encoding='utf-8-sig')
    channel_table.to_csv(destination/'per_channel_errors.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(contribution_rows).to_csv(destination/'channel_contributions.csv',index=False,encoding='utf-8-sig')
    protocol={'model_retrained':False,'scoring_input':'per-channel phase2 squared reconstruction errors',
              'source_model':str((args.results/'model.pt').resolve()),'model_sha256':hashlib.sha256((args.results/'model.pt').read_bytes()).hexdigest(),
              'csv_sha256':hashlib.sha256(args.csv.read_bytes()).hexdigest(),'feature_order':features,
              'split_rows':splits,'gauss_d_window':100,'gauss_d_includes_current':True,'gauss_d_short_window':1,
              'gauss_d_history':'sequential training -> validation -> test, without future data',
              'gauss_s_fit':'training errors mean/std ddof1','std_floor':1e-6,'validation_quantile':quantile,
              'tailp_epsilon':.01,'logarithm':'natural, consistently in score and threshold',
              'test_labels_used_for':'evaluation only, not selection','point_adjustment':False,
              'torch_version':str(torch.__version__),'metrics':detailed,
              'limitations':['single-file single-checkpoint pilot','adapted squared errors, not full paper reproduction',
                             'small normal validation set','dynamic score can adapt to genuine abnormal changes',
                             'composite F1 counts event hits; inspect pointwise recall and delay too']}
    (destination/'comparison.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    plot_scores(export,times,cut,n_train,destination/'comparison.png')
    print(f'Saved comparison to: {destination.resolve()}',flush=True)
    print('PASS: scoring-only comparison; settings were not selected using test labels.',flush=True)


def plot_scores(frame,times,cut,n_train,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=(times-times.iloc[0]).dt.total_seconds().to_numpy();mask=frame.anomaly.eq(1).to_numpy()
    keys=['baseline_mse','gauss_s','gauss_d_w100'];names=['baseline_mse_val99','gauss_s_val99','gauss_d_w100_val99']
    fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
    for ax,key,name in zip(axes,keys,names):
        ax.plot(t,frame[key],lw=.9,color='#1d798a')
        ax.axhline(frame[name+'_threshold'].iloc[0],color='#ba713c',ls='--',label='Validation 99th percentile')
        if key=='gauss_d_w100':ax.axhline(frame['gauss_d_w100_tailp_eps0.01_threshold'].iloc[0],color='#965f9b',ls=':',label='Fixed tail-p epsilon=0.01')
        ax.fill_between(t,0,1,where=mask,transform=ax.get_xaxis_transform(),color='tomato',alpha=.15)
        ax.axvline(t[n_train],color='gray',ls=':');ax.axvline(t[cut],color='gray',ls=':')
        ax.set_ylabel(key);ax.grid(alpha=.18);ax.legend(loc='upper left',fontsize=8)
    axes[0].set_title('Saved TranAD model | red = true anomalies | dotted gray = split boundaries')
    axes[-1].set_xlabel('Seconds since CSV start');fig.tight_layout();fig.savefig(destination,dpi=160);plt.close(fig)

if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,AssertionError) as exc:
        sys.exit(f'ERROR: {exc}')
