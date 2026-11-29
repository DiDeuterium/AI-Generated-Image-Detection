"""One real Slurm/CV GPU update and checkpoint round-trip for every normalization."""
import json
import torch
from torch.nn import functional as F
from experiment import HERE,load_protocol,loader,initial_parameter_hash
from source_probe import initialize,source_rows,SourcePairs

protocol=HERE/'protocol_retry1';config=load_protocol(protocol)
assert torch.cuda.is_available()
torch.set_num_threads(4);device=torch.device('cuda')
fit,held=source_rows(protocol,'w500_fake256')
data=SourcePairs(fit,'w500_fake256',1,config)
images=next(iter(loader(data,workers=6,batch=16))).flatten(0,1).to(device)
assert images.shape==(32,4,3,128,128)
labels=torch.tensor([0,1],device=device).repeat(16)
output=HERE/'gpu_smoke_retry1';output.mkdir(exist_ok=False)
reports=[]
for kind in ('batch','group1','group8'):
 model=initialize(kind,config['seed'],device)
 assert initial_parameter_hash(model)==config['initial_parameter_sha256']
 optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
 logits=model(images);loss=F.cross_entropy(logits,labels)
 assert torch.isfinite(loss)
 loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
 model.eval()
 with torch.inference_mode():expected=model(images[:2]).detach()
 path=output/(kind+'.pt');torch.save({'weights':model.state_dict(),'normalization':kind},path)
 restored=initialize(kind,config['seed'],device)
 restored.load_state_dict(torch.load(path,map_location=device,weights_only=True)['weights']);restored.eval()
 with torch.inference_mode():torch.testing.assert_close(restored(images[:2]),expected)
 reports.append({'normalization':kind,'loss':float(loss.detach()),'GPU_update_and_checkpoint':'PASS'})
 print(json.dumps(reports[-1]),flush=True)
report={'GPU_smoke':'PASS','device':torch.cuda.get_device_name(),'batch_shape':list(images.shape),'models':reports}
(output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
