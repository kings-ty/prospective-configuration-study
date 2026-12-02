"""Single-minibatch counterfactuals. Free predictions always use the actual forward head."""
import torch
from torch.nn.functional import one_hot


def gated(z, target, relu, rescue):
    if not relu:
        return z
    a = z.relu()
    if rescue:
        # Exactly zero forward contribution. Restore only the blocked target derivative.
        return a + (z - z.detach()) * ((z < 0) * target)
    return a


def correct(scores, target):
    tied = scores == scores.amax(1,keepdim=True)
    return ((tied.sum(1)==1) & (tied * target).sum(1).bool()).float()


@torch.no_grad()
def geometry(before, after, target):
    goal, shift = target-before, after-before
    mag = shift.norm(dim=1)
    denom = mag * goal.norm(dim=1)
    valid = denom > 0
    cosine = (goal*shift).sum(1)[valid]/denom[valid]
    gain = (goal.square()-(target-after).square()).sum(1)/2
    dc = correct(after,target)-correct(before,target)
    def corr(a,b):
        if len(a)<2 or a.std()==0 or b.std()==0:
            return None
        return float(torch.corrcoef(torch.stack([a,b]))[0,1])
    flat = goal.norm()*shift.norm()
    return dict(cos=float(cosine.mean()) if valid.any() else None,
                concat=float((goal*shift).sum()/flat) if flat else None,defined=int(valid.sum()),
                n=len(goal),near_zero=int((mag<=1e-6).sum()),shift=float(mag.mean()),
                gain=float(gain.mean()),accuracy_change=float(dc.mean()),
                corr_loss=corr(cosine,gain[valid]),corr_accuracy=corr(cosine,dc[valid]))


def inspect_batch(model,opt,x,y,rule,steps=16,rescue=False,last_only=False):
    target = one_hot(y,10).to(x.dtype)
    states, records = [], []
    eta, previous = .5,None
    with torch.no_grad():
        initial = model(x)
    free = initial
    for t in range(steps):
        model.zero_grad(set_to_none=True)
        h=x
        errors=[]
        for i,block in enumerate(model.blocks):
            pred = block(h)
            if rule=="pc":
                if t==0:
                    states.append(pred.detach().clone().requires_grad_())
                states[i].grad=None
                errors.append(states[i]-pred)
                h=states[i].relu()
            else:
                h=pred.relu()
        z=model.head(h)
        a=gated(z,target,model.output_relu,rescue)
        z.retain_grad()
        a.retain_grad()
        penalty=x.new_zeros(())
        for err in errors:
            penalty=penalty+err.square().sum()
        energy=(penalty+(a-target).square().sum())/2
        energy.backward()
        with torch.no_grad():
            def quant(v):
                return v.flatten().quantile(v.new_tensor([.05,.5,.95])).tolist()
            true=target.bool()
            record=dict(z_quantile=quant(z),a_quantile=quant(a),
                        neg=float((z<0).float().mean()),target_neg=float((z[true]<0).float().mean()),
                        zero=float((z.grad==0).float().mean()),target_zero=float((z.grad[true]==0).float().mean()),
                        target_upstream_zero=float((a.grad[true]==0).float().mean()),
                        norms=[float(torch.stack([p.grad.norm() for p in block.parameters()]).norm())
                               for block in [*model.blocks,model.head]],
                        errors=[float(err.square().mean().sqrt()) for err in errors],
                        activity=[float(s.grad.square().mean().sqrt()*eta) for s in states],
                        energy=float(energy))
            for s in states:
                s.add_(s.grad,alpha=-eta)
            if previous is not None and energy>=previous:
                eta*=.5
            previous=energy.detach()
            if not last_only or t==steps-1:
                opt.step()
            following=model(x)
            record["alignment"]=geometry(free,following,target)
            records.append(record)
            free=following
    return dict(steps=records,full=geometry(initial,free,target))
