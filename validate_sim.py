import sys, random, numpy as np
from pathlib import Path
root=Path(r'E:\IICPC-Winter-Hackathon'); kit=root/'engine-guillotine'; bots=kit/'bots'; sys.path[:0]=[str(kit),str(bots)]
import pkbot.rules as rules
import eval_harness as eh
rt=eh._load_runtime(kit)
import importlib.util
sp=importlib.util.spec_from_file_location('bot',bots/'my_bot.py'); bot=importlib.util.module_from_spec(sp); sp.loader.exec_module(bot)
RANKS,SUITS='23456789TJQKA','cdhs'

def run_validation():
    rng=random.Random(123)
    bad=0
    for hn in range(1,301):
        deck=rules.shuffled_deck(999,hn)
        button=rules.button_for(hn)
        b_idx=0 if button=='a' else 1
        hand=rules.new_hand(rules.Game(),button,deck)
        cs=lambda c: RANKS.index(c[0])*4+SUITS.index(c[1])
        ha=[cs(c) for c in deck[0:2]]; hb=[cs(c) for c in deck[2:4]]; board5=[cs(c) for c in deck[4:9]]
        doomed=board5[int(np.argmax(bot.RANK[board5]))]
        full_m=bot.MASK[board5].sum(axis=0)
        sc4=bot.score_masks(np.array([bot.MASK[c] for c in ha+hb])+full_m)
        va=[(int(sc4[0]),ha[0]//4),(int(sc4[1]),ha[1]//4)]
        vb=[(int(sc4[2]),hb[0]//4),(int(sc4[3]),hb[1]//4)]
        sac_a=ha[0] if va[0]<va[1] else ha[1]; keep_a=ha[1] if sac_a==ha[0] else ha[0]
        sac_b=hb[0] if vb[0]<vb[1] else hb[1]; keep_b=hb[1] if sac_b==hb[0] else hb[0]
        rows=[bot.MASK[ha].sum(axis=0)+full_m-bot.MASK[doomed],bot.MASK[hb].sum(axis=0)+full_m-bot.MASK[doomed],
              bot.MASK[[keep_a]].sum(axis=0)+full_m,bot.MASK[hb].sum(axis=0)+full_m,
              bot.MASK[ha].sum(axis=0)+full_m,bot.MASK[[keep_b]].sum(axis=0)+full_m]
        sc=bot.score_masks(np.array(rows))
        wins_tbl=[1 if sc[0]>sc[1] else -1 if sc[0]<sc[1] else 0,
                  1 if sc[2]>sc[3] else -1 if sc[2]<sc[3] else 0,
                  1 if sc[4]>sc[5] else -1 if sc[4]<sc[5] else 0]
        street=0; t=b_idx
        put=[0,0]; put[b_idx]=10; put[1-b_idx]=20
        wager=put.copy(); acted=0; raises=0; last_raiser=-1; last_agg=-1; outcome=0

        def model_legal():
            o=1-t; pot=put[0]+put[1]; behind_t=5000-put[t]; behind_o=5000-put[o]
            cost=max(0,min(wager[o]-wager[t],behind_t))
            legal=[0,1] if cost>0 else [1]
            slots=[None,None,None,None,None]
            slots[1]=('call' if cost>0 else 'check',None)
            if cost>0: slots[0]=('fold',None)
            if behind_o>0 and behind_t>cost and raises<(4 if street==0 else 3):
                high=wager[t]+min(behind_t,behind_o+cost)
                low=min(high,wager[t]+cost+max(cost,20))
                sizes=[]
                for fr in ((0.75,1.5) if street==0 else (0.45,1.0)):
                    to=max(low,min(high,int(wager[t]+cost+fr*(pot+cost))))
                    if to-wager[t] > 0.6*behind_t: to=high
                    sizes.append(to)
                for sl,to in ((2,sizes[0]),(3,sizes[1]),(4,high)):
                    if sl==3 and sizes[1]==sizes[0]: continue
                    if sl==4 and high in sizes: continue
                    slots[sl]=('raise',to); legal.append(sl)
            return legal,slots,cost

        def model_context():
            aggr=0 if last_agg<0 else (1 if last_agg==t else 2)
            return raises,aggr

        def model_advance(last_aggr,last_raiser):
            nonlocal street,t,wager,acted,raises,last_agg
            if street==4: return 'terminal'
            aggr=last_raiser if last_raiser!=-1 else last_aggr
            allin=(put[0]==5000 or put[1]==5000)
            if allin:
                street=3
                return 'guillotine'
            if street==0: street=1
            elif street==1: street=2
            elif street==2: street=3
            wager=[0,0]; acted=0; raises=0; last_raiser=-1; last_agg=aggr; t=1-b_idx
            return 'bet'

        while hand.phase!='over':
            if hand.phase=='guillotine':
                if street!=3:
                    bad+=1; print('model not guillotine',hn,street,hand.phase); break
                a_act=rules.Action(rules.KEEP); b_act=rules.Action(rules.KEEP)
                if rng.random()<0.4:
                    if rng.random()<0.5: a_act=rules.Action(rules.SACRIFICE, card=deck[0] if sac_a==ha[0] else deck[1])
                    else: b_act=rules.Action(rules.SACRIFICE, card=deck[2] if sac_b==hb[0] else deck[3])
                a_sac=a_act.kind==rules.SACRIFICE
                b_sac=b_act.kind==rules.SACRIFICE
                outcome = 1 if (a_sac and not b_sac) else 2 if (b_sac and not a_sac) else 0
                try:
                    hand=rules.apply_guillotine(hand, {'a':a_act,'b':b_act})
                except Exception as e:
                    print('ERR hn',hn,'holes',hand.holes,'a_act',a_act,'b_act',b_act,'deck',deck[:4],'ha',ha,'hb',hb,'sac',sac_a,sac_b); raise
                if hand.phase=='over':
                    w=wins_tbl[outcome]
                    exp_a=put[1] if w>0 else (-put[0] if w<0 else 0)
                    if hand.net['a']!=exp_a:
                        bad+=1; print('gal allin net mismatch',hn,outcome,wins_tbl,put,exp_a,hand.net); break
                    break
                street=4; t=(1-b_idx); wager=[0,0]; acted=0; raises=0; last_raiser=-1
                continue
            if hand.phase!='bet':
                print('unexpected',hand.phase); bad+=1; break
            seat=0 if hand.to_act=='a' else 1
            if seat!=t:
                bad+=1; print('to_act mismatch',hn,seat,t,street); break
            view=rt.make_view(hand, hand.to_act, hn, 0, 30000, asking=True)
            ps=rt.PokerState(view)
            exp_street = {0:0,3:1,4:2,5:4}.get(ps.street_cards, 99)
            if exp_street!=street:
                bad+=1; print('street mismatch',hn,exp_street,street,ps.street); break
            o=1-t; mcost=max(0,min(wager[o]-wager[t],5000-put[t])); mpot=put[0]+put[1]
            if (ps.pot,ps.cost_to_call,ps.is_bb)!=(mpot,mcost,(t!=b_idx)):
                bad+=1; print('basic mismatch',hn,(ps.pot,ps.cost_to_call,ps.is_bb),(mpot,mcost,t!=b_idx)); break
            mraises,maggr=model_context()
            botobj=bot.MyBot.__new__(bot.MyBot)
            actual_raises,actual_aggr=bot.MyBot.context(ps)
            if (mraises,maggr)!=(actual_raises,actual_aggr):
                bad+=1; print('context mismatch',hn,(mraises,maggr),(actual_raises,actual_aggr),ps.history); break
            legal,slots,cost=model_legal()
            for sl in (2,3,4):
                if slots[sl] is not None:
                    to=slots[sl][1]
                    if not rules.is_legal(hand, hand.to_act, rules.Action(rules.RAISE,to=to)):
                        bad+=1; print('illegal model raise',hn,sl,to,ps.raise_bounds,ps.pot,ps.my_wager,ps.cost_to_call,ps.my_chips); break
            if bad: break
            sl=rng.choice(legal)
            if sl==0:
                hand=rules.play_bet(hand, rules.Action(rules.FOLD))
                exp_a=-put[0] if t==0 else put[1]
                if hand.net['a']!=exp_a:
                    bad+=1; print('fold net mismatch',hn,t,put,hand.net,exp_a); break
                break
            elif sl==1:
                act=rules.Action(rules.CHECK if cost==0 else rules.CALL)
                hand=rules.play_bet(hand, act)
                if cost>0:
                    put[t]+=cost; wager[t]+=cost
                acted+=1
                closed=(acted>=2 and wager[0]==wager[1]) or (cost>0 and (put[0]==5000 or put[1]==5000))
                if closed:
                    st=model_advance(last_agg,last_raiser)
                    if st=='terminal':
                        w=wins_tbl[outcome]
                        exp_a=put[1] if w>0 else (-put[0] if w<0 else 0)
                        if hand.phase!='over' or hand.net['a']!=exp_a:
                            bad+=1; print('showdown mismatch',hn,outcome,w,put,hand.phase,hand.net,exp_a); break
                        break
                else:
                    t=1-t
            else:
                to=slots[sl][1]
                hand=rules.play_bet(hand, rules.Action(rules.RAISE,to=to))
                put[t]+=to-wager[t]; wager[t]=to
                acted+=1; raises+=1; last_raiser=t; t=1-t
        if bad: break
    print('validation bad=',bad,'hands tested=',hn)

run_validation()
