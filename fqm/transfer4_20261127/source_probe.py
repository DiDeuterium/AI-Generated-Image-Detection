"""Train-only source holdouts, followed by a preregistered normalization decision."""
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from experiment import (PixelTexture, PairedTraining, load_protocol, manifest, seed_int,
                        initial_parameter_hash, digest, loader, predict, metrics,
                        threshold_for_real, write_json, write_csv)


def source_rows(protocol,fold):
    config=load_protocol(protocol)
    spec=json.loads((protocol/'source_folds.json').read_text())[fold]
    byid={r['image_id']:r for r in manifest(protocol) if r['role']=='train'}
    fit=[byid[i] for i in spec['fit_ids']]
    held=[byid[i] for i in spec['heldout_ids']]
    assert not (set(spec['fit_ids'])&set(spec['heldout_ids']))
    assert set(spec['fit_ids'])|set(spec['heldout_ids'])==set(byid)
    assert all(r['source'] not in spec['held_sources'] for r in fit)
    assert all(r['source'] in spec['held_sources'] for r in held)
    return fit,held


class SourcePairs(PairedTraining):
    def __init__(self,rows,fold,epoch,config):
        self.groups=[[r for r in rows if r['label']==label] for label in (0,1)]
        self.count=config['source_probe']['pairs_per_epoch']
        rng=np.random.default_rng(seed_int('source-probe-order-v4',fold,config['seed'],epoch))
        self.orders=[]
        for group in self.groups:
            assert group and all(r['role']=='train' for r in group)
            cycles=[];count=0
            while count<self.count:
                cycle=rng.permutation(len(group))[:self.count-count]
                cycles.append(cycle);count+=len(cycle)
            self.orders.append(np.concatenate(cycles))
        self.arm,self.epoch,self.config='history_control',epoch,config

    def __len__(self):
        return self.count


def initialize(normalization,seed,device):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    return PixelTexture(normalization=normalization).to(device)


def run_probe(protocol,normalization,workers):
    config=load_protocol(protocol)
    assert normalization in config['source_probe']['normalizations']
    assert torch.cuda.is_available(),'source probes require Slurm GPU'
    torch.set_num_threads(4);device=torch.device('cuda')
    output=protocol/'probes'/normalization
    output.mkdir(parents=True,exist_ok=False)
    spec=config['source_probe'];folds=json.loads((protocol/'source_folds.json').read_text())
    reports={}
    for fold in folds:
        fit,held=source_rows(protocol,fold)
        model=initialize(normalization,config['seed'],device)
        param_hash=initial_parameter_hash(model)
        assert param_hash==config['initial_parameter_sha256']
        optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=spec['epochs_per_fold'],eta_min=config['min_lr'])
        run=output/fold;run.mkdir()
        logs=[]
        for epoch in range(1,spec['epochs_per_fold']+1):
            started=time.monotonic();model.train();loss_sum=0.;correct=0;count=0;updates=0
            data=SourcePairs(fit,fold,epoch,config)
            for inputs in loader(data,workers=workers,batch=config['batch_images']//2):
                inputs=inputs.flatten(0,1).to(device,non_blocking=True)
                labels=torch.tensor([0,1],device=device).repeat(len(inputs)//2)
                optimizer.zero_grad(set_to_none=True)
                logits=model(inputs);loss=F.cross_entropy(logits,labels)
                if not torch.isfinite(loss):raise ValueError('non-finite probe loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                optimizer.step()
                loss_sum+=float(loss.detach())*len(inputs)
                correct+=int((logits.detach().argmax(1)==labels).sum());count+=len(inputs);updates+=1
            assert count==2*spec['pairs_per_epoch'] and updates==spec['updates_per_epoch']
            schedule.step()
            checkpoint=run/f'epoch-{epoch:02d}.pt';temp=checkpoint.with_suffix('.tmp')
            torch.save({'weights':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':schedule.state_dict(),
                'normalization':normalization,'fold':fold,'epoch':epoch,'initial_parameter_sha256':param_hash,
                'protocol_sha256':digest(protocol/'protocol.json'),'source_folds_sha256':config['source_folds_sha256']},temp)
            temp.replace(checkpoint)
            entry={'epoch':epoch,'updates':updates,'train_n':count,'loss':loss_sum/count,
                   'accuracy':correct/count,'seconds':time.monotonic()-started}
            logs.append(entry);write_json(run/'epochs.json',logs)
            print(json.dumps({'normalization':normalization,'fold':fold,**entry}),flush=True)
        # Evaluate once at the fixed final epoch; there is no heldout epoch selection.
        scores=predict(model,held,'native',config,device,workers)
        truth=np.array([r['label'] for r in held])
        report=metrics(truth,scores,.5)
        report.update(balanced_accuracy=.5*(report['real_recall']+report['fake_recall']),
            normalization=normalization,fold=fold,fit_n=len(fit),heldout_n=len(held),
            initial_parameter_sha256=param_hash,protocol_sha256=digest(protocol/'protocol.json'),
            source_folds_sha256=config['source_folds_sha256'],
            updates=spec['epochs_per_fold']*spec['updates_per_epoch'])
        report['roc_diagnostics']={str(target):metrics(truth,scores,threshold_for_real(truth,scores,target))
                                   for target in (.8,.9)}
        write_csv(run/'heldout_scores.csv',[dict(image_id=r['image_id'],label=r['label'],source=r['source'],score=float(s))
                                           for r,s in zip(held,scores)])
        write_json(run/'report.json',report);reports[fold]=report
        print(json.dumps({'stage':'source_holdout_complete',**report}),flush=True)
    values=[r['auroc'] for r in reports.values()]
    write_json(output/'summary.json',{'normalization':normalization,'folds':reports,
        'mean_auroc':float(np.mean(values)),'worst_auroc':float(min(values)),
        'protocol_sha256':digest(protocol/'protocol.json'),'initial_parameter_sha256':config['initial_parameter_sha256']})


def source_gain_passes(base,trial,gate):
    base=np.asarray(base,dtype=float);trial=np.asarray(trial,dtype=float)
    gains=trial-base;mean_gain=float(trial.mean()-base.mean());worst_gain=float(trial.min()-base.min())
    passed=(gains.min()>=-gate['max_fold_auc_drop'] and (
        (mean_gain>=gate['mean_gain_option'] and worst_gain>=-gate['worst_drop_allowance']) or
        (worst_gain>=gate['worst_gain_option'] and mean_gain>=-gate['mean_drop_allowance'])))
    return bool(passed),{'mean_gain':mean_gain,'worst_gain':worst_gain,'fold_gains':gains.tolist()}


def choose(protocol):
    config=load_protocol(protocol);spec=config['source_probe']
    reports={};fold_names=list(json.loads((protocol/'source_folds.json').read_text()))
    for normalization in spec['normalizations']:
        report=json.loads((protocol/'probes'/normalization/'summary.json').read_text())
        assert report['protocol_sha256']==digest(protocol/'protocol.json')
        assert report['initial_parameter_sha256']==config['initial_parameter_sha256']
        assert set(report['folds'])==set(fold_names)
        for fold,value in report['folds'].items():
            assert value['updates']==spec['epochs_per_fold']*spec['updates_per_epoch']
            assert value['source_folds_sha256']==config['source_folds_sha256']
        reports[normalization]=report
    baseline=[reports['batch']['folds'][f]['auroc'] for f in fold_names]
    candidates={};eligible=[]
    for normalization in spec['candidates']:
        values=[reports[normalization]['folds'][f]['auroc'] for f in fold_names]
        passed,gains=source_gain_passes(baseline,values,spec['gate'])
        candidates[normalization]={'passed':passed,**gains,'mean_auroc':float(np.mean(values)),
                                   'worst_auroc':float(min(values))}
        if passed:eligible.append(normalization)
    winner=max(eligible,key=lambda kind:(candidates[kind]['worst_auroc'],candidates[kind]['mean_auroc'],kind=='group1')) if eligible else None
    decision={'status':'train_candidate' if winner else 'no_source_transfer_gain',
        'selected_normalization':winner,'candidates':candidates,'source_fold_order':fold_names,
        'baseline_aurocs':baseline,'protocol_sha256':digest(protocol/'protocol.json'),
        'selection_scope':'only source holdouts within original training_6400',
        'test_images_accessed':False,'test_reference_labels_used':False}
    with (protocol/'decision.json').open('x') as stream:json.dump(decision,stream,indent=2)
    print(json.dumps({'stage':'source_decision',**decision}),flush=True)
    return decision
