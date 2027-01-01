import sys, importlib.util, random, numpy as np
from pathlib import Path
root=Path(r'E:\IICPC-Winter-Hackathon'); kit=root/'engine-guillotine'; bots=kit/'bots'; sys.path[:0]=[str(kit),str(bots)]
STACK=5000
def load_table(path):
    sp=importlib.util.spec_from_file_location('t_'+str(abs(hash(str(path)))),path); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    keys,probs=m.unpack(m.BLUEPRINT)
    return dict(zip(keys.tolist(), probs.astype(float).tolist()))
def key_of(street,is_bb,b,sac,pot,cost,raises,aggr):
    potc=(pot>45)+(pot>130)+(pot>380)+(pot>1100)+(pot>3000)
    if cost:
        q=cost/pot
        facing=1+(q>.36)+(q>.55)+(q>.75)+(q>.9)
    else: facing=0
    return street,is_bb,b,sac,potc,facing,min(raises,3),aggr
# use bot.state_key directly
sp=importlib.util.spec_from_file_location('botmod',bots/'my_bot.py'); bot=importlib.util.module_from_spec(sp); sp.loader.exec_module(bot)
def sk(street,is_bb,b,sac,pot,cost,raises,aggr): return int(bot.state_key(street,is_bb,b,sac,pot,cost,raises,aggr))
def pick(table,rng,key,legal):
    row=table.get(key)
    if row is None:
        weights={a:1.0 for a in legal}
    else:
        weights={a:float(row[a]) for a in legal if row[a]>0}
    if not weights: weights={a:1.0 for a in legal}
    tot=sum(weights.values()); x=rng.random()*tot
    for a,w in weights.items():
        x-=w
        if x<=0: return a
    return next(reversed(weights))

def play(deal,button,tables0,tables1,rng):
    # tables0 = strategy for seat0, tables1 seat1
    # deal tuple pre,flop,turn,guil,river,win arrays
    pre,flop,turn,guil,river,win=deal
    put=[0,0]; put[button]=10; put[1-button]=20
    wager=put.copy(); street=0; t=button; acted=0; raises=0; last_raiser=-1; last_agg=-1; outcome=0
    def showdown(out):
        w=win[out]
        if w==0: return 0.0
        if w>0: return float(put[1]) # utility for seat0
        return -float(put[0])
    def advance(last_aggr,last_raiser):
        nonlocal street,wager,acted,raises,last_agg,t
        if street==4: return ('terminal',)
        aggr=last_raiser if last_raiser!=-1 else last_aggr
        if put[0]==STACK or put[1]==STACK:
            return ('guillotine',aggr)
        if street==0: street=1
        elif street==1: street=2
        elif street==2: return ('guillotine',aggr)
        wager=[0,0]; acted=0; raises=0; last_agg=aggr; last_raiser=-1; t=1-button
        return ('bet',)
    def guillotine(aggr):
        nonlocal outcome,street,t,wager,acted,raises,last_raiser,last_agg
        pot=put[0]+put[1]
        acts=[]
        for p in (0,1):
            ag=0 if aggr<0 else (1 if aggr==p else 2)
            k=sk(3,1 if p!=button else 0,int(guil[p]),0,pot,0,0,ag)
            tab=tables0 if p==0 else tables1
            acts.append(pick(tab,rng,k,[0,1]))
        a0,a1=acts
        outcome=0 if a0==a1 else (1 if a0 else 2)
        if put[0]==STACK or put[1]==STACK:
            return showdown(outcome)
        street=4; t=1-button; wager=[0,0]; acted=0; raises=0; last_raiser=-1
        last_agg=aggr
        return None
    while True:
        if street==3:
            # shouldn't happen since call guillotine directly
            pass
        o=1-t; pot=put[0]+put[1]; bt=STACK-put[t]; bo=STACK-put[o]
        cost=max(0,min(wager[o]-wager[t],bt))
        if street==0: b=int(pre[t])
        elif street==1: b=int(flop[t])
        elif street==2: b=int(turn[t])
        else: b=int(river[outcome][t])
        sac=0
        if street==4:
            if outcome==1: sac=1 if t==0 else 2
            elif outcome==2: sac=2 if t==0 else 1
        ag=0 if last_agg<0 else (1 if last_agg==t else 2)
        k=sk(street,1 if t!=button else 0,b,sac,pot,cost,raises,ag)
        tab=tables0 if t==0 else tables1
        legal=[0,1] if cost else [1]
        sizes={}
        if bo>0 and bt>cost and raises<(4 if street==0 else 3):
            high=wager[t]+min(bt,bo+cost); low=min(high,wager[t]+cost+max(cost,20))
            ss=[]
            for fr in ((0.75,1.5) if street==0 else (0.45,1.0)):
                to=max(low,min(high,int(wager[t]+cost+fr*(pot+cost))))
                if to-wager[t]>0.6*bt: to=high
                ss.append(to)
            sizes[2]=ss[0]; legal.append(2)
            if ss[1]!=ss[0]: sizes[3]=ss[1]; legal.append(3)
            if high not in ss: sizes[4]=high; legal.append(4)
        a=pick(tab,rng,k,legal)
        if a==0:
            win_pay=-float(put[0]) if t==0 else float(put[1]) # utility for seat0 if t folds? if seat0 folds -> -put0; if seat1 folds -> +put1
            return win_pay
        if a==1:
            if cost:
                put[t]+=cost; wager[t]+=cost
            acted+=1
            closed=(acted>=2 and wager[0]==wager[1]) or (cost>0 and (put[0]==STACK or put[1]==STACK))
            if closed:
                res=advance(last_agg,last_raiser)
                if res[0]=='terminal': return showdown(outcome)
                if res[0]=='guillotine':
                    r=guillotine(res[1])
                    if r is not None: return r
            else: t=1-t
        else:
            to=sizes[a]
            put[t]+=to-wager[t]; wager[t]=to; acted+=1; raises+=1; last_raiser=t; t=1-t

def eval_match(path0,path1,deals,n=20000,seed=7):
    t0=load_table(path0); t1=load_table(path1)
    rng=random.Random(seed); s=0.0; s2=0.0
    for i in range(n):
        d=deals[i%len(deals)]
        button=i&1
        # seat0 uses t0, seat1 uses t1
        pay=play(d,button,t0,t1,rng)
        s+=pay; s2+=pay*pay
    mean=s/n; se=(s2/n-mean*mean)**0.5/(n**0.5)
    return mean,se,mean*5,se*5

def main():
    d=np.load(root/'training_cache'/'blueprint_pool.npz')
    deals=[(d['pre'][i],d['flop'][i],d['turn'][i],d['guil'][i],d['river'][i],d['winners'][i]) for i in range(len(d['pre']))]
    a=bots/'my_bot.py'; b=bots/'my_bot_v2.py'
    for label,p0,p1 in [('old-old',a,a),('new-old',b,a),('old-new',a,b),('new-new',b,b)]:
        m,se,bb,sbb=eval_match(p0,p1,deals,n=20000,seed=11)
        print(label,'chips/hand',round(m,3),'se',round(se,3),'BB/100',round(bb,1),'SE',round(sbb,1))
if __name__=='__main__': main()
