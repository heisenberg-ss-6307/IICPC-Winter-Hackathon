'''
Guillotine Hold'em bot.

- Betting and keep/sacrifice follow a strategy trained offline by counterfactual
  regret minimisation (self-play, tens of millions of hands) on a compact
  description of each spot; it mixes its actions, so bet sizes don't give
  the hand away.
- It tracks the opponent. Against habits far from sensible play (never folds,
  folds too much, raises constantly, huge overbets, odd sacrificing) it switches
  to range-based logic that punishes them.
'''
import base64
import zlib
from itertools import combinations

import numpy as np
from eval52.batch import score_masks

from pkbot import (ActionCall, ActionCheck, ActionFold, ActionKeep, ActionRaise, ActionSacrifice,
                   BaseBot, parse_args, run_bot)

RANKS, SUITS = '23456789TJQKA', 'cdhs'
IDX = {r + s: 4 * i + j for i, r in enumerate(RANKS) for j, s in enumerate(SUITS)}
MASK = np.zeros((52, 4), dtype=np.int64)
for _c in range(52):
    MASK[_c, _c % 4] = 1 << (_c // 4)
RANK = np.arange(52) // 4
COMBOS = np.array(list(combinations(range(52), 2)))
EQ_T = [.2, .27, .33, .39, .45, .51, .57, .63, .69, .75, .81, .87, .93]
GE_T = [.2, .35, .45, .55, .65, .75, .85]
G1_T = [-.2, -.05, .05, .2]
G2_T = [-.1, .1]
RV_T = [.05, .1, .15, .2, .25, .3, .36, .42, .48, .54, .59, .64, .69, .73, .77, .81, .85, .88, .91, .935, .955, .975, .99]


def bucket(v, edges):
    return sum(v > e for e in edges)


def straight(r):
    return any((r >> i) & 31 == 31 for i in range(9)) or r & 0x100F == 0x100F


def draw_flag(mine, board):
    cards = mine + board
    for s in range(4):
        if sum(c % 4 == s for c in cards) == 4 and any(c % 4 == s for c in mine):
            return 1
    rm = rb = 0
    for c in mine:
        rm |= 1 << (c // 4)
    for c in board:
        rb |= 1 << (c // 4)
    if straight(rm | rb):
        return 0
    return int(any((rm | rb) & (15 << i) == 15 << i and (15 << i) & rm & ~rb for i in range(9)))


def doomed(board):
    return max(board, key=lambda c: c // 4)       # max keeps the first of equal ranks


def deal(rng, known, n, k):
    '''n rows of k different cards outside `known`, in random order.'''
    deck = np.ones(52, dtype=bool)
    deck[known] = False
    deck = np.flatnonzero(deck)
    pick = rng.integers(0, len(deck) - np.arange(k), size=(n, k))
    for i in range(1, k):          # step over the positions already taken
        for taken in np.sort(pick[:, :i], axis=1).T:
            pick[:, i] += pick[:, i] >= taken
    return deck[pick]


def flop_turn(rng, mine, board, n):
    cards = deal(rng, mine + board, n, 2 + 5 - len(board))
    run = cards[:, 2:]
    full = np.empty((n, 5), dtype=np.int64)
    full[:, :len(board)] = board
    full[:, len(board):] = run
    dm = full[np.arange(n), np.argmax(RANK[full], axis=1)]
    full_m = MASK[board].sum(axis=0) + MASK[run].sum(axis=1)
    cut_m = full_m - MASK[dm]
    my_m = MASK[mine].sum(axis=0)
    op_m = MASK[cards[:, 0]] | MASK[cards[:, 1]]
    ec = showdown(score_masks(my_m + cut_m), score_masks(op_m + cut_m)).mean()
    ef = showdown(score_masks(my_m + full_m), score_masks(op_m + full_m)).mean()
    d = ef - ec
    return bucket((ec + ef) / 2, EQ_T) * 6 + (0 if d < -0.06 else 2 if d > 0.06 else 1) * 2 + draw_flag(mine, board)


def guillotine(mine, board):
    combos = COMBOS[~np.isin(COMBOS, mine + board).any(axis=1)]
    full_m = MASK[board].sum(axis=0)
    cut_m = full_m - MASK[doomed(board)]
    my_m = MASK[mine].sum(axis=0)
    one = lambda c: score_masks(MASK[c] + full_m)
    my_cut = score_masks((my_m + cut_m)[None])[0]
    my_full = score_masks((my_m + full_m)[None])[0]
    my_one = one(np.array(mine)).max()
    op = MASK[combos].sum(axis=1)
    ec = showdown(my_cut, score_masks(op + cut_m)).mean()
    em = showdown(my_one, score_masks(op + full_m)).mean()
    eo = showdown(my_full, np.maximum(one(combos[:, 0]), one(combos[:, 1]))).mean()
    return bucket(ec, GE_T) * 15 + bucket(em - ec, G1_T) * 3 + bucket(eo - ec, G2_T)


def river(my_cards, board, dead, opp_n):
    out = my_cards + board + dead
    board_m = MASK[board].sum(axis=0)
    mine = score_masks((MASK[my_cards].sum(axis=0) + board_m)[None])[0]
    if opp_n == 2:
        theirs = MASK[COMBOS[~np.isin(COMBOS, out).any(axis=1)]].sum(axis=1)
    else:
        theirs = MASK[np.setdiff1d(np.arange(52), out)]
    return bucket(showdown(mine, score_masks(theirs + board_m)).mean(), RV_T)


# The trained strategy, compressed.
BLUEPRINT = (
    b'c%1BA1y~eM8=u{4Is^q&Y(ebq?(W16Y{kZIvE#$U#=t-kyA%I*q9~xEh;+y0?tC-5cY2(MBG!R>&$I09+|2Adzj=FR7ZU(LFLaooqmkBGf({-!'
    b'>Z{9ItItApIX))vxVDDcR``$HlWWVh<=S#>xwc$eO<T!dxaYstmc!VveJaiu<JuaEymP$BwapK0^P<h;><8D@P}*`l#kDo0wz=WQ+}eP@VLS4o'
    b'z53VM{!2PBulORI+;DBVwwxSrZSzmtyyUn2Yi&7<4ZrQb<fn3NxwhYHI~4sH`Ul$z|8Tp%HO}0&mHfm#|0K31d4R^eIRCjFYi{`_H}m+XdGu%Q'
    b'mzQMtZ^(XL;_<w|tN()T|6BZ)*LXZHw#^H^z@HvpUb8=WO|J7=+rPmNf715-Eq>>C&#>G6>G}DScI8jX7su=Qw{33t=ufrD3%P~7IOkkj!`6L&'
    b'O1|=9oWQj;{I+>1mgD@I{D~7sFV~i9`){@VS8}CXTdu94$WLA!E7z85o0GO}(3wDosrvVd>T5Ig8JCq;e>X=*ElJikJoUYF+vy&nY|5Q<+L3zd'
    b'2)^-KnQYpV*|a5pvRzKfdFt={Y{sm8xQl-bPf`z-<-Ri(p$>N0VXm*f=3HAn9*rKwd|``@$v;ScZuucQ{Bt{=8hYkSpjF>QeTdY*|EY22Wxm%w'
    b'=Y;nMBM>bF9Io1DV;%f->kr}O3@^S8MlR~Jxw^0RfaULpIqdIu$}c|3{$bpOdNAi?J$L0fmGzur$^+l#U5&oh==H{0bNHwD+0f^Xr&X4nPWhQR'
    b'`WftgRu|~A=VfznAB|nt;9&&5_JRK<zx-((_$}MR)2ge%2=`xC=UzCjD9bk-4F9Ig{Vjd@yJRspezmR~@<HB_zrW2p8ksXReQoI2<-~X9_$>EW'
    b'>B|dg+H2>AI6LrT<$1*p{B1mSd6u&q-<M~NEg?9pzQRg7_Scp{Qmai)^DO^5X8I0Y>~v!W%&QgD-?823h>q7B-ak}sNVX#<m>NoK`zLKjUb3m0'
    b'+$U!%vYx-C_c*-t$FI5=>eE%(*;#$I0-w1!<Hvc|kZi>FbYXtA56%XRhrV@hF2?#cR{HFL=68HHB%jMrF#8pH>03D{eCVzb8mZ5X0T)~RjJ?pN'
    b'|6j5d+3_x?AHQ!y`C8?M5^EWXf1#b9BmW>ihR#EO!<QxX;HcS4sj(y4G-<DQV!zHtXKponZI^I!`uRGiK7e+<`d_j$y6fYdec}9;pT!T4PqR;('
    b'<ENaLYwwx+)AlC2v1GS*-%?LK%{Vl62p=BYoM$;3N<P<6bjA1lRZegGTD|e3>&m}UXMC%^W-OTRG`fWcvdRsoPYh$7_Gfqk*UJlWi=pU0L(66S'
    b'Xq()|B-}pT-_IYqa_j=WO`En1f3KdlJ~snj;%iQ)=YGzA)VBY~ng#ydj$7CMe4X81cx_+nPxw;WG?CxHR98kd^nc5r`cwAyd$GpfoNImhRP&yW'
    b'+&t%+-JJ5&^|bXT_JgpDYMyOh{|DCnb0T|&>icldYU?l0Zcl(N-9NIXt-argRM*9Pn`EHzqqbiDk!LYAz6XAea2`MR_7nGCL&EWAPWe-pNAOu='
    b'Pyf@Ihq`KvHTdJb+ZO6}HPO-OERiGJak*H}{At@q+|G%c$M2SF{EOf5j+t-anVbD=q!t$X)>Xwi*SM~gP8p`x0kE;Cp}e2rd*jLpU-0y_;cHzR'
    b'tH;Q_n<97R+<Rz#4nHx-nXVzhkL58n{fl(UH2Ou?CKUR|W8>`JSED-zzf#xdMVt&FKd%o{eY~w}|M1a3edhM8>Mzf!KKhk&_bYJJ_7#2x!<_gF'
    b'+Gp;$uB_$SajG^i33cX5pFPukHc9htOlx$M`p4~)q3Ye=f$8`5hH7JJ4!)LIiJAsHCT?x*+ddBoevkk8FX5=M1=>1}!_9DGA8k9Y=?A~lnez#M'
    b'tUNE<m_LcBMlb04jGS)xzTe2%q@3aRr*!MTgketK$@3!^YUU)neM!3ei12;uX_a#}>c`4C8<jg9teXSH<y;)4zuZ{sckSOey!4mri{&{R^>bMM'
    b'j-0LTegb@->|!X5t@_v3kvRMGd)DT(dE5~9&65U%i$JT~Q1CG{dF0}wyra`J{pK{EC(ydab*umvKN-qg=66gD*+v-xKH6t(9jvLNdvN+UXK|-4'
    b'W*pCbyIech@uziMPWJfnwCZQ~P6}=L(cRO#ft!E5<vEF$wdpq$-Sao%3vK@5@_|3jW7=hT&5!!i&&WyC-%ZrloZn>lzItw-!PLw{Zl6^t2)Mmn'
    b'zrxNDT5SwT_xw#9HD_*r@2}@G&0**|C@0wI+jFY1Uz~2rUAdv~jy9e8;;`)OmcCfbi{k;k<=@Kv7*cHUC*B98Idi(>`{lat&d~g(P4l1D5!vy~'
    b'k37eqxyQHc%1n+Y^p@-TAlc=Tf0RG;?bXBg$?3WiK3i&)VV#HH1-Ox$N4@2`HbMLMUmc_Tj9ll$U&x7U>(=LFTz`IEdoAs6^MR)RkNAN2cP<~V'
    b'zg&9_OEc%`yszI?#NoxBe|K*ANB8_?XYVBHGtMLbE;-0;>`&%kUcTq2WjAMdE;R4a(e~k6>9ob~#H*D<9@m|d?>#S|+4F+m`L&;WU&S})_j~Jr'
    b'y7mUoqpoiH-v89po+pis(7YqgQaw)@XR^NIOPh||%-4^+cQZR#()Fix`>3JwyY5-@{!M-Fp8MJH<u`u(l{v9rfo*R5V|@JXbwh2x5c|uv;Okro'
    b'$6JQYTlp1RU0b4$?!STQ_hj~O;)(5WcJJH5hweM533Yv4jP$*?RGTJ=)^}aosB5=yojPjTbp2J1|8rK(>6TxIt>&zo^Zwg-8nRx|Ezd5u__s04'
    b't31ic`=80}<c3#`^k7M<kMI3I6n!z@kHnI7)Zck}e#hg}{htgR4{-8j2)?=@;cAF>Rd-*ewmsF(O>(h#?#d035A!m%ze2wC*-_p9hx0QwR8vpe'
    b'?$=hIwe6=6aJG|^EyKZ9pKOsJEB(J3&mUdS_!joR3p>sKgx0rzkK?Bw=O<m-IT_7axwh^2)%H&#=RYH#Imy3bx;5*ITrBzXGNygz?BTD&HoM&H'
    b'zh(<{*JXA8=Pk!SIp?434o)U>SN=P({aIUx&p*1?LUYdP|AFM}q~Y<+zlQC%^qisD%0GpnuFb^9IF6sbSuO-wc}g3@-@!lm4L?KDb>ug2H8lCu'
    b'>}TilJ9&@K@+-FbY^wHm4#%9A>*gS}pZot?cp8EZ%xQT}-Ves{U(U)6QAZjwFY0?%R17#C%q@n7$bWei*X;7c9G<_X+z@#+ujxu7^;zGu790=e'
    b'O&-jv*lNyVt=~Al%v!E*J)GmoUyJLv@{Alm=B}LM$zQK0MLNH8yvgzA-^Nx~Z*n+(yIj}qkbuia{wmw8{cH+8IQ^KrazoUQhRlz;<y@?tfB7)4'
    b'VXJFnxcKJh@cWZC+K~4%eaklEgIk;VHRXoB*ZgndsQo@fZm-U-<1+$$J&u2!*YuTt>;HcKZobP)IBAz>_pG+IJv9_w`_umyO%uOr?B{q+m*uED'
    b'yWIV^c<FDxH%BwaImLr}uH)x*%&+pDboqnG#oYhsGeAGWE8Mer`Im3Lh5PTqP2=PIN<Px3Q@=NEL*tuo`F^_Z2(SH(>+rwq>*V%%#GiR@hBhzh'
    b'dsn{ZTJwInL{5k0s@%|@g~jJT?PF{5c^I4A>a@S%1N`i`b>HcR<?!K8{2v0{wYJ=h>33ql(<)o4N8f0llQ{j7tMa_^{|bH<mtT>iB*B;G3N`XG'
    b'oa4JZ#drS#wwm%kiR+Kbv!UXtS^Lsl>(Wc=!OuhwX1X?8Q}(;<t9E^!p1RrDR8GD)-DL>aa=PpL_<T>UHD&tf<#>~mdqcricMaxOVXDveY7Rq+'
    b'Z?h}MxXj`BC|Bj2jOIUV^NW4f&KnR~bvS;^Tm1MhVEZR*GA_$2_85Pk&GAyM$~igByV(8;ANpr8`IWX<-~T}x#_`@ymH!UD`<HRejZACW<|o_B'
    b'?U(#>{KH{u7}(}_d&{kt|6KX+;JJSp*WV$}`s}Ud_?`R4e-(xry197QaCnNtHf#Bx#5FJ5U+rhO@%eYex_K=>|1;&ko7eD>-({FvNBTKTwbzok'
    b'|38zrc<^7qmWx&L53cz|XKJo>-=Rck{l@WS?#elP&he%p;b_RbnO|_#wME)v;CMBE@M>Pwqq^msF3q3(nU`_>-ro1W!Ke8}-VKF6^D3VD-i`Gq'
    b'aQqf;Y9DzGPwlgz>Cn8&qdBFW<J0`Xr}+ifKh3NEg4`Pdf96#@^}SR6Z}^_tM_$8F`)p`>Gq3SwcF)dne97^pp<!wWxuyJqqoMQV&tmc?Y&f?U'
    b'BzNU`MK>BE59)iaoqL|{*OYVo_hbC`r}ZCadw>74On>9~hwt$lwileO{Wax3!)uy8^74D0@OSPxo7|V{qdPaeq<!R7y`}wr@R=M>{Zx5&havc3'
    b'f6FF*>%CUL<NsXc2me&4{;vD%v+n=Q&^)JAJ{uaeW&2zIr$DGvrj4QY{B8Kho@v!rj>kPN7jweX!a@5tZG833gOwJBt2q6ftMa_?{slwP&-lIM'
    b'*~KZ@{qMZIj)A^%jT}>f#8<MO-T8nXz3?mQo)PD*es7!po_-BsY=%HXexA3yR+pRO{9l)w<NRNjo8$anmz(4KUzeNX{9iY(&9SXL7enSnxv0el'
    b'ptbt^w`t+#FaOu&<~aY?<>om5*X8Co|JUW_IRDq><~aY?&1-Y~$>>Wg$?XC7wR-^Y!D0J*ux$(2SQ;O}9L^jM{{z@+<DiRcZujG9muvr@l<ex@'
    b'eJmzghi0rCj~E7zaM&6yw%O6FIm-SaOttrplIpSQ*4H=Z96#nSe&n$Ieb|0a*8di+y8CmpD>Ec4IX>mE&5PI?ioMTH)`ftR{ePK1Iczy>Iczy>'
    b'Iczy>vn$v24>(*op5?IRu;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAj'
    b'u;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sAju;sA*x3JBQW)4@5XMZ=gq#j(!Z(y1ot@_@d$;+nhuf~s;O<mn_{pt61<_Edfl>chJ'
    b'%PpqbM_$JDcgQqf51#tolbfAf{!JPFUb*(TxcBe=KAy9DOLEx$CT#J+Vf%Zq<=&6a@$kQft)_3Wo__S%a_zd`viaW|Pj24hiRtG7{qNq^_!yjB'
    b'HyqyLu>HH({-|8$B}~5+Q<A>{OO8)}AD?pA{yuE;vku_+mBW_9Hs{#pXI;SMnDZB}a@hVpZ1b}o;P{opmcusZ*k-2-I9xfN<*?<j<*?<j<*?<j'
    b'<*?<j<*?<j<*?<j<*?<j<*?<j<*?<j<*?<j<*?<j<*?<j<*?<j<*?<j<*?<j{T0}9`;<6-<*?<j<*?<j<*?<j<*?<j&F|Q9zAeYI9JU;`9JU;`'
    b'9JU;`9JX9uF)v`s@$28gmg8AY4;T`r-{Mv6gTt2NS3|(`Tl|{ean;n}bU@zW*B{jZKa0!Xe1FgHc$X)qLpgaj6l^tp|H!*{^NXBo<I3^l@8L(l'
    b'CrHxFxJl!b^QvdN&szz2W>s7vTm>NwA%%YJcGF!<?NvoWR04z~x$N}e>F1=|l{7`;=_u^JZ~T#Dl>$;S3rky*Cy@hoNz-ZE8W;<CYggV4IrkEG'
    b'g)0;1YWsT)c<U3BK>?GpRso9-WHgQGf@_-+Mg>ZrUHSGgjDd0pfO*NjHq-7oL*`>FsA7JwSH~GHx1woC(}--NLN(3m{!a?u(Mov>a(KI-lc$pp'
    b'M_htZL@^$}6FGDEss0~SRo(z`!NT(oSMVE>kSUYPDBx1V)~GtUznUwpqS?xo+j*rteg8}fmC<4gvDJn?BVinSUmmb<K0Z6_Q>r4BrW6p^8<$?-'
    b'o&k%{_{Y0K!0-6f{pE}s@tJfcL^O+wPMFwWQTOdpnenkIGd{2J7W+8&aGz^(s8j&J>o9Fc=f&+0jaDj9SD=|-K;6CbZ;P+JIP*?XxlQSgF}LWa'
    b'=_=;Fq@;sn(dJw55yf0$B0*K)RC*Oy*eu{6(gY+?+<4I5QEFIAJGr?G&e$u9&tNJyBD^Ml+!VHv4yO|m&BQi^kL?*IZ$c|D)u5n*$*t)VZ?3z2'
    b'3C|F(C@4aDUAZp3m5~YMFRV@LcYi<MeZDdvlZHXi(v(*`?Bvc#smYj*4B+HIx?U>kKQVrDQX~yX9&bd2Nz+Gf9Y_lk;(<*MuytGDc~8}Cn30iS'
    b'0gQ>UuBV>S3T8wEAqKpK+d~p$@CCXQ@(?Q&?b@bK>#l<Ka27Cj1VrhT!EO`reXMx}jZI9=TGy36Nqzw%03k4HTW5vL`Ar(Fq|osA#i#YW_9g)F'
    b'8&pE8GUh_BgoklYsQ7r834u{{{@^-G&a_&-Xgj3kfFQ-isvX>UBl$oYOf|LP_w^pKX3p?1S_y-#1V+ZieLr>V;GLFqL=H{O-TKnEsSP(7$PuVR'
    b'U5B4hgdlE1mmdM>XwQ#(jBco8=7-<|Lfm%7hUk}UW%Tg{r^PN^H=UT%35z39Zp5-4lU5>#X<%+en0KmrK0fB`8f9h}!VQ!YjvUo}EAB}N2qUtg'
    b'_bll8aU=~>%q2W>-NrK;qPreQqmhV|uCwmWD9`OTST+y}rkb@|zWTpgG1ura;l%|eow~VCueUjAYeb_5uyn~$J>IQJUzNnNE~rzmiu~cSl*6jS'
    b'_)<jjOs~IR|7a0?<O8LkNf7~BcuevIyF=b4sWO-WIQzJR!|7;zw3Wcr%E`=Suv1k@0}tO`Xs!tU2&bzduM-lKR}@%l*z&7g8|!m9UUe%4U6SRt'
    b'E%8VVl~WlqbWwo6bNRM`%T8s;WSKx<<nZuF{e$qv<co4Bw-O8N9G#Dj9q8MHj!^=M*m921xH8>iCqI4kz^RH`=SKmXRge_{34a{#-Td%}NCn|b'
    b'A#gRld~DP89Z_$Pra`EgmG3$y{fYlacCbb~emC!s2lLaON8|ah6Y`4Kb)fe`rZuAtOM-^P0wgM68PaGx!3^FE?@1Yl6X01yv5BBjvq399%s5FW'
    b'P!fVKtXqa3<$L`h)^A2c0awow*S#VSrpPlNi+Fs8Zj;Blf<3VTALA%Oz$;R%%v$kw=zXzzOt(_i#&tQUq~Qh`(qL!=6^EIeXcd0?%uzf78Ch~v'
    b'v6yJ}a1c?&hY3zShtjCbgg7WwV&k58(_`z-)C|ONa%MuN)?H|IWbA*^L})G)^E+SLaDSyg*234YUgsGTra}NLN)mua@&!SMGe>6}I)nNp>_CNC'
    b'cCO7c4m_tQJUKNcTOVF9W>MzMYbn4?Shhz)qSUl8yX8l(i%7DBbMGE)>qS1kyfG{qR4FZaInU33@VVv52*g4n*KKdTLo<|T5w$8<w1|U^VpLf4'
    b'68X(%GI$1<wR7sQKoN2{6%B}nCOn(HG5c@FO^QXAag0E8@7(wDw)(r$F%d$dP21O7?)k~k(Bz12fyKz#^pqjz(p1s}W~gGoevo1(iAK#j1@`hT'
    b'@3-xt!h$C;YTTz|lSQLPuZvUxU~FPxHEiyxRiiUz?on7u2vK1%zr5?Efqkl-<bff}t{kPJqEZx$RuuLQJ$B<$W&(pYC2_Ftw*SgYSt!NmZtMCZ'
    b'MqY|Mb}Nawf`vqO)8YOT$rp|tL03s7tc$qaRJ4~RKx~;{QNm=b{n~MKx;%o0$;kQ`@%b$_zOjl(_k-^)2nYdiA3A4#m;XhhzCSX<-~r7?0C+^N'
    b'G4;z#^Ma}&;fy9X=9k!N43^8QsARyz7=RkU+G<C|xl@mj;{FhBeRy5La)@Oyw}+pk@Rj<~!MIBe_<)w3QEkMR1xgR=9k+K;x>7X;3k=c7p{8<G'
    b'L}o&)g1(iM4$Ot+!o%fIaax84gxmu%X6l5~i+VR-pAj5Fh{UBQyt;M0obMhfjG}?WL{QgtL;n#wnx?`uG<mk5T?JlJ^_^EzLe$1b>%*4-et}vI'
    b'E8Kp07yT##g5t<ysN!tf#L0#zHK^h8?#sHKic4c`jkqmw*J$H~=?@>n#6V~}Xvn~AFF!#Ra#+Nyw#~gnxRJhv=}#jaomwATb|dBOnam^@2~A6M'
    b'su0m~OGc_fDyP!`QMUKSz0<ZIdHzfeBQi*bG6N_3UR6$dkR)YX6jIP{nZwPVmk*w&X%%DtL2U_`7ML+negaJZ>0!hpR^3RJN<E>5&+sJi*$ZQI'
    b'C8{na&48qz>+un@lIQPBKY%3Go3ts^e!WZV&J?&U6=N(cBT=}2I=DI>$?&^dfM2<hVp#p>!&QwSl+!$Z|4tLCdXK)6wgyoR31Hg!Lf<C7^WOVC'
    b'Ns8J}mTA`gNSoW!hd%G0BHtMSc;<qui!+wY*qO9+>*07Sq@LX*t2Vn_n!T@V+bNhRI{;=22CX|@r2RPo*~qP_rKw$s3#;$%j=aDxZfa{@%Bp~%'
    b'rg5DzyXUL@yaKq9M1Xa*nPu^YEoWW7cIO5a1Zrn2?-jc!;oueQg8^RXSkJeEpRdPeD;{)R<KtJ`Wq0^Xj3NYr`nx}@ntN8hQbs?9aiH!>|0RRY'
    b'&p3SyDO@B^b!SbK-8yvdbU4Irlc?+d=Nr2{_>>$jPmciwy6#EqbD~qitW}9<+KmH;Tn=qJZ*@CJT?ICi*AJb$@zjXeus#nV;E#82I`iSU{)u<f'
    b'&qE;T)8*)(Vl$=(^n30t+Y1K%?^VhpdE`fx40%&;@ThuJ9oS<0`GLLR#796hapsEqH^PqHRYDcg%Z@gSk9tkJdn=i7c|6Pbk4uVpkKDE}P<v^8'
    b'kL6e1FPX=v*%tSk-10dWe<SmQluiM*wI{}|gg1^~p(!+e>k9D;c3fE=6)soF(;+Z1?=o{}SJ%M-fpS$!2C(udGpoyh7FQm0r(hB&)@Af?-@2b3'
    b'$#38xg4+EynNMg~eTMv@$`_2Ba|%AcNyV_N4f?!&j=o7D)HrWeh4`gChhBG>w(A10swb#9%CmdW$N@JLfG;kU_P-CCoB2JbsolV&cK0dMnm51r'
    b'qIoP828xfD%nYN_cdMW@9RV&Le(%%+xNq+qrcbii`$H>Khtm<?MIgVR&%QYq7X&@u7J`2h3_p^vq-)fxU^g21Y((Ss7aQ-Ymwx8thd3-70<%s9'
    b'=k)7$GIJ7wYVe>(TW&vJb>r>rbSy`MJOkj+XgcNvOSoYEsO4L3r63WcAf><()4;yOiEE=4Z{0G)2lX_%OUH3<W<R{02~#OhKw#pr+9&c2Y8Zva'
    b'Y_j}zo!(bJ`bc*`P}p|#v>wm;$0%tzRDm)phTK^GVT(J1)jc3=-!fqS>i8`yGaty1YTZ1fx#yHUaWm*B#I5|k{SsGrKX^MZBSI-f^pvUXRMoY2'
    b'56{WBd$dQ?u6uFg?BbV-^uDMo;5@PLvX#fTjX5NjBW5K%k32Z)CrhEzSh#9bU%hVO_R7e+fYf~~{{=1kwA?bZWQh~oileJ~=S@4ievl&D8W9f&'
    b'zES<c9^<-fNt3Na)~Q6ZmF0q`UJYR;7l5)QlSj2oT$18_i$?BQy)HW|A4qZvT1cG-k|VvmYMmc?<_+V83rg6Z9KP<w>{$wGbZ;7n3byN0v*X0j'
    b'OCKrKY~XfZ3EdYV#r%>XZ;*SxD+!6RXZsVG%ewP>w>Uj#<XQRxC0C#+s|&`9uAcG>j#WbHJyKVaau(Cp&PjNO3~weN&3MI&mUN%;UwyAKlj|et'
    b'uiCuQnhj^@j8Hl9B7|mrS06m{VZHB>qcaqMG@Ux+<<scH2bJe3U{uU=X?xe<n^zycj-n#o+|m~|c6-0zx;!o!@Y*!(T5e*?-Cg}seJ`R2&w7l-'
    b'+{=SzjaY%EuhE(~dEl#y0r8I*T8Bwr)6-UHm>sm5S7-c#b<&qI<a{eAU|xH{rL~bsN7uZ2%z)=qJ?zL{pKB>-@-wg}U$EB7+xPl0oFGM{6C`NX'
    b'r0WFGbLRgXPy{GhvaXP4l^q_**sC0KeRl2F{>8^BWI))m&6O4V=0pa(%|t^i(qw1F#l8&>MpIX5Ag(#;?)at$yDYdvHH<}qS8cP!=4mmvW8e$W'
    b'Z`%{<#!ckjrln(AdI!9M$AaKfNMnZ#^k0zlHs-U?0`pDruV?N*yG-TD%sSb0x5t*~wAQMFpRn_ZoSO%8Ha^<8b^RSY4k5qd)MfQT-ujL@j}@gD'
    b'7+2vnaO4%YbZS|`7<miL#`-k4u}b>1MG_5o{fvwB9=`eE++q8n{0;#2ef#%suyNa|U?uV#>bUfB>#=B_{3;a;fKk-}#pdqp?iFxu<ZECbxH)0-'
    b'o|G4B*@$n{>P;`-1=645Ly@~ofvyvt9^AS{njlYC(Nrcdn|Xaf=7%dus`oUG+U%=(JzbJCX+^{tT7@T}uTQ7pd(Q5>doEO!ng)Pl!+^tAcOHXt'
    b'UqR&W@`PIh<}LOsHx#?;+gbbA(ptzz5hpgQyw<jB9goc{a-Wt(py?}dZ{n(?9n0=}M65&F!F1n{Npq{Y#i@=`Dj+r*)vZ*8);$Ll8voxO(0b2{'
    b'3sd56{x6Y*w=$eZzfRwqkQ9a}Q~>9*v;KQ>E7&&;`XN^nSouh)z8AK~J;c~Yfntl6pI7)@K#t6NY+PzIKJ7W<<4wrQqu6Twp0L0HbPDbW4X*ln'
    b'uV!uT9tjFUni28Fmaugmo6|GXP_X!r8A~DNuNm{#%Cc<Z{~5X0-V-@*Il{YOzrj8W7nOhf^lcPUo4kUxOBJZ*MB0rjuysFhq0`Q&p0B^C*6=kS'
    b'ABEmeBQ+Y{?d%xpxhxdI80NCZrfvH|$DBRYF8~F<3Lv<-G<xatNX2nF9%5&B%a9q@U*BGm)PusQ46>W+)8KV)c4h=-$dO$G;~a<2o#$~az*80d'
    b'WCI|C{T`j}*1W;4`A-v-PXVwgGJ1B?xI-t`q)?yIHU5jnqajIQ`{LD_iEsGLnR@{h2rL{ND@fetG}%8E3=LVMj9POxIPt@KN)-<p%{i%j`M$^L'
    b'@DB(X6=-pOL*tCFaJNs`)u%!2boXm_dc_2+L!(uxfbq_e${YTBlde6cVdr!p{y6XI;TyM>$uFtkhX=s!!RYR9)^DEw;!R3Q>M_8dQg!p=SCMok'
    b'jKjkN7HjT5UUq(9@*+hLlWlQn-P*aK@yAOmWS=rH$rs%RmaH?S5&RH1i5Ug*W2^|oZKQx162B4vEoxd+Z4U-`Y&d%7>gYo|AN$ftDllk|=aQRq'
    b'7x?V?Pp(=W0vgU;yJUa=(_VWhIreiv^R<4%I(uH4;f;*)ZD1DA;9Y0`Yo|juQ}VEvz^I2q$5~I^`<@G5p0aiY;7_P`YuT{)Vr@>QC7(mWUfFu('
    b'sIjBH=TCW+k{SyLle#0@4_Rlo@`$X>ly`_Sepk!+6B=}Q9$ItkDCBZE)+uSypn{)SgQyOJ(E!R>7&(!|=ptTevOAw$O)($@I7J7J9t2>>-R=M&'
    b'h66j_AVQPiE-!|u4q@5Me3(E-;V^>bGr%$!qoO`vW&c5a4mjWkK$Bac6_sbCuY8e;EqYe@YQmHlSquO}`>tN}0CrE6y`<m3B)0yET~Yv~H>1v;'
    b'qpu;i>ntkUxGz@v1YTFYh)2^m>*#RbWSDX1t_mJis_wwMnVLI|LxBT0ifH@z`R=c-yn(5&R4^K5p*JFD)HAO6;M4N}sARm>?v1kHj5qKFDzvma'
    b'5-v>){BK&q2i1lY0G<T<g!t^-dn*|GtN=#IP_RualD_V&edBZhF3p9rg8Cy>;DYG|V|O4&W^KU!y(?ofRB*Yk41hxkb23%;0#%8D$dd(0f#<fS'
    b'NFkMmVqO3eu4O79&H6(ql9a1KzPl8FT9Z<*TnI-2;s0=%@4m-!<<@ixE3}x+h^zz}dLbYC^UzsO<QqdTUaB9G4jU0%vds;-83m8+uyDS*y*V~E'
    b'A9^CwX%^)ln(o;GUYdIiGnIX8%_IL!y%wN)E=AM4-h21yPaC^N%3vbuE9NSMFOeLm*ld-~jmSy8ka6YB>bdd$i@{sZBfkKYH7Rs!*25`xKV7*I'
    b'4?yEZ0~`9Q4pvBhNP#tt7B)Ht_exb7{&F6J80qNM%)9b?^ecE9l?6SH%6RiE;c^tE46X*i<R@oTvDD%?<T4_8e~_t6dk>Y-53%M~r#`TJB581O'
    b'L@^Gi1t%aIH0Alb;ZUZg@a%>NT6r%P=TzaTl+TRw=`)s!;O}5bRKXE1=xkP@txfq`g`6UgoRY#0DsQplEZ6JEqY;oKPtd!GQ(!n~XftGD#M+Qd'
    b'hMRz7W>sX#1c%Fwy-{t$#}_YNBUcv0Jh;E$%7GEcyG})QDlZT4qGFn_OZ|ZF^<Jt%P6Na7uk>JTW`eoeQxf<bIQs4wvzl3om^P=`!m9Q@w?FmR'
    b'0YEbgaInD9qLb!sUx+*l8;?O<7M(eB!h1_7O{XfU&wzpceKP?#&~x0%jZv|ePDMgwy7!OrSKRdQUyvRN6J@B*{NxYElAbnAQzGd`y!+~^Ql&&F'
    b'GP*=9A4&!u5*=oy=E#@C#&GRu0IIZ2Q?8Uz6q7FltGph^ga&0upCNX_N?aYYKV?Uyg6bR{)Wq^%4;&aV0V!c6CI}!Bv@Xm><p4A+ZnUp{(NSz}'
    b'gao9Uq^OaIO#xLl8ehhL(Y)C7u}uG{%yuF&aXfN#<MlPII;h_4x{Daswo4jVeQQTX+S}JL$Qv&2@8fxj&J0#5Q6L1WZj>vP6rIAT97>xYzJ#I2'
    b'zUpExqU6MS=jt$;nW#@T?7!9foKMNon7)?A&1RYpm~$-s8cqucfZNao<*r^+43x>BT!BYT$1_~QA5b2Rkk`Mp>_mklLu>dw1HhyA$iO!fLiQ-%'
    b'L72P|fP2VWxk?8|jbU!T-_OsJf-|l}$`e_!q_fb5u;5oj)G&FY#a(fzHP_ug_<zxN6R;L?+qC{&dQ6z?5+$dTE~Du{-i`{&gV^Q~$*}ud_=!@_'
    b'hYIR`@VJ?-5&n|Sj41R$MSQ}lj#1Ond`FiFMFFrztWdZ>rJ;PAfqjv-DO{l@S*TUFcXvy`_WdKF@)XVyi?&+gzFN2R8r-D8?c<N1BM^wqvqKIv'
    b'eW3dAFbZ|*<Tz|Hoz`a*B0CuX*R5xJy-#=@|A0<}((^Q}fQ$=33XSos+JU+PzQj&+U@b;~aO`61=qwrgap~+U$ZG&2#}%F+Sh#TWQzR7jha7~)'
    b'2R0|g4!BCE#b<#I^kNvR+MaF=c_?i0xrg&QbDKvmoihmR+bdHbv?_HT5q$VR-(4s)MKpD(RtU_U)w04T+2IUDFw&0)vH*oxv9O)FIqN7Aosm8R'
    b'!u7VU!~2V$z!#qo`+-j(9`_*iI^;QAjT)q-;D}cm&NdHy?YI3*{Ov<DO{dd}+xp}}<F1j@NMKXbtTFm3vUbJ{&}?v{?s$$Q4z>g+QnGR<S3GYh'
    b'0OdK3*d`v-WM`G<6qMogmTeh455fw=VBzJyqs#XOV4(Tn)JE&Ng!#YU{2u^){99KG2;4LE;#-KONHVGQ^Ih-f7Y-aQhch)~unAWlVUE77DmJSU'
    b'E05JH1NZvYyPeC<0idQMxxQBUVHI1yxP>BSvB-n;7}R~9^PWp{Z>)@ujF%~4oHwg85h?hODW7M`11_^0V4DT_4Uh6?w*-s(z7Fby*o3UHXqn5n'
    b'VfW?NkV3EIh{oB40F!IG!-zdSk`=*mUxYOgHLih%T@W;MLY&|@THw(hcj#}&2*<8YP1_3|LN6~YzpLC-LDCDm6r1DeGssR38+hQ%_}O>Dm3WLh'
    b'n;QvNTrUki23?d&6+XyxUyD==hmyrWlchDWz${diV6R9}+q4u(uo{Y}1%w2sI=DakQ@M&l;8MTg%VoQ^(06CyqH+asxpl9#0)bKcg^J<GdlgRF'
    b'(NsW|n(+2haO)%hI+yP_ew$}8#oe&oi1|&5l@N3qEh5Go>m>`21j(YX)x#Z)WNtqW)G#H?Evt}5j7*q-F;y(f&Yppkm6)&tk{T{11#g&OzE~*+'
    b'mNSO->-~P`6!Tlr=V>Lh3cx8E39}Ro7$+K3v@Twfy?TPpSh;<ZTMj^Ng#~()t30^>iBspJk#~iR0sk%ms;{2tS3~6H9RlZHf$$v?vTbT!k<_%o'
    b'3~O8om=&mkd=#FOiEE`2JGz1y18a`wx5M2RVX+%l5ec@(<>j9EqWYed1g}WPu5*@lDvPxZzvVR2(xu82Pc*@Nl2?!*B%sv!zJt2DSB|C63+Z?C'
    b'jQdc%m}Y_P5-7$7I6@<h&<K!FI)*wi-^-v|3M3O|uxcIH<81&18x-=d_Zrj8b7v@OzSPx*5R@r3cp1~i@=fbD6^RX%`u91C*tJ;sdYe0lYA$>p'
    b'_CP)JJRYz>66XvqIXoE^I}w?6<lDv2Fqq*IwvrI%i+H`evljwjE&zOoFl<Vky43|DtBP%n?j!%N5&;}6%emVx9nh`XOjUHu7s)qfjIJ1n)$G>_'
    b'>0XmsJ?prRWs<%|^-4GtX&F@J1tJ#>oUlbaR=%4h(i0V?(?h#PV6#TAl|z-^bv#Z7oblzAEGx1V7A=9g6-;Y0p+&2?T@jBsmY9gNzGKM__#c&n'
    b'&WzL>bwKrvhK+Ak9ZiCXv7ng|;nMcmq}rpAL)*N9{h;y%oRk(*C!(%hYnj(G+hYYv*;_1ds9ftnaj4o_<0!jeu7-;!K;j(~d?71Ecrk-0uVKFO'
    b'NGXt-4Gws&1Vmi`x&afS(LQF8gvoM)KDZAM<UO<xqcqA5;ME~P-FdDD*x<>y4wBL)lehK<x}QpAM9ce?*m$$5qG`41XKykaVT`d_1O=QBD_D}u'
    b'cm)J7;xjT}*M|@S5rH>efYJo81%TZ-g6JlYzl|KilD3RXU}Fi$LPcCR0WtEcO-!sBNF2;S<CAkos7DR3k-$SH8qZCgTw~ql756&K@eAu0;4}UT'
    b'u3&13RXQSu>{6l#GX|lFxkW)hHV1XB7~yngc(b<MW+9*0^^hEb`|8oboovBx;@lx)9hxA1M=Qbu&DpSshOCc<A+)!u3x<J(W0tI|I6-R~kfmZm'
    b'%t|bE1P}|21l1}at^x#7POU6SV_?VDB#=N=0s}f1Ij_FNke5WX3hI+iGw~IVpI!`=7b-9yt`74n!9xNeCM-H=?uN9IHG?v!-dbeMWQAGD;J;R*'
    b'gMAGX0vDPhz<E5JIjTeQfrG%6<$tD*5ZPFw7*E)YX)HFuJsSx?Emo6|JVXWg)ugi{oQ23TavosO(yX^5E@3yoh)6u&_^z#)Tem9O)KW+ku;E|A'
    b'&5D9%MyRbr!G2Cvn4t@d5oeJ^m(Lv&jIl+!rw-rRxR`zY&3(Sy)Qb6~wC1wlXH!8CXgEz7HZs!S&j8D~mla87yaa2<3H7Rz(3pp<yrw?E4AlWw'
    b'6_dy*`?7W@!3G+4XGQ`Zs$QvKS)<SMhPZ^m5meCv=W|;^tDgE}uLU7nhtxFU;}u$cVC(;ARplX$0c0_@C*hYGod8SRmruE`s1j$HU?B-y)L$*X'
    b'YOKEP5779%5AL4f<CN2T0XTDR)22{lH`<(AfvpD<`a^Z}4(VicMN_Yp+KyaSw@z;ql-2QD{0dpNJM??cRMiWpx{V@+v#)N)WGd;kY*uy(OvCXm'
    b'3gZ--I2aszgS@>!8s1J&Mp3XAE_)bqO!hbi!UWXnEdX)R%1n4v9kqR=X{bbgjzY;cAA`L!C5-}ch!fkdFrkS-5xE}*<EXSuUJt<4;i1=`!;C0M'
    b'UqOX?w*&>@<p4V65md$luq_4?)J)xkT7>ggsUg|*NGBox@_*|O*G*fJMDIhmMBx2jU?+VXfRkrFo{xse<)`HciX9(59H*mS!&FqDk^yiqRz>5j'
    b'F-m6m^f(&Z#*7#E<`k{MD9~6@4myE!>B;r+x6pj1L+Syl`ygXKJGtsr9UUC>hqYO#ZnPTtdIdW#C|WCR;HFK;r|HwK`jTa{t(HtfKepe#2t{qB'
    b'ukAg4Eb|IHh!fLC&M3yyQ2OM);x5y{*s$So5VlPZWv+a@ap0!Vx&@W>b^~@Jhjc~Ta|MG{bCyaEEkSXOv+>%4u&-*xO+R@i@_t9o2uv8iS9H-Q'
    b'1ZE--)3&dCG%ACx`FRJ~j06O;cZ7nDh0%0s9OjMmi;?h-5~|XlD-|l_s&34bBHlR}MM)t-J7t<rpi&V?(<)UGjW>BDe<26y-O9q=06F1cScW?Q'
    b'=iH%^euJYRy!dyVN~9Ipqx-!N>Xa<j9q)KEGcVJlWw-v#_Z>jyp+JdB3r&pA_MJKO<{o6M99)Wu`x7oVUtL8G(A*7epehBoEOZy?o~f+{Jlmnz'
    b'_y8ti=!;x~A0T~|z5_FvRLWTI2e)ZhQ^gYJ69HA9Fz+(-%D<)stf_~MQ=dh?=UdL$cj#ys(#)0qH~iJ)eUBcW&s3)FK^n{L==vxadp9)}_g|wI'
    b'D5-4pVW2WfLD7fbUdNljKKIt?G>WaJ1|8l?;kBAwxa^%@68$_A$`U@Xbv#)HP^W-tDU#jG$URmEFDf1K+Se$K-4}P8k3Np&kWDb{=umYmGXJ3F'
    b'9pq7Vc4O2S>MR7=>WBy7G|leogxB;<%(odIgJH#JXR;`-JOM`bEwu>%?DFjx018<(uGOEsjb^~ik}PUdqLKTE0a8}kju&q!JL*Q);FKrcntn<z'
    b'Lta^L-qV3&sJm03Oo5_8%Y7<HC(*ZK)wxEQY99jbeOw$&Kv(CEuSEX%`=?krQaY4kf>t%a)~I#U01KkuLc2cLrL!ZpQuf2z?Rx+6(Rsw(i)>0)'
    b'J^pCpHIL8;B(8R~kv!SlD^DM#BA&dXm$4mEFipXBXnO{k^_CXOQJd(X72#)aLT$(NN1K;x?iqmaq7Wh1KcnX#Jeful#daf4gYa{vg4rkQSdfQp'
    b'cJo1nOtF_DvOc+4Q0_R+k`YNLf^W=E+cxhKo-1sKj^4lj5luCP7qze~!Ym0RNbO2O#Z2P;i=6396e-4ln2{tw5`~P2zSt`@0k=eE#$t2(s~?ba'
    b'QP`HOQE)$L=A34U+{^-Y&d%mVW)`n7v*`eO(_5b-3VPKIrl+k4+Wy4F0b5mX?nfm{pQ5R{^Z3*HczJ+Nh9W)#$>y`GVN#lEL?^3oe$jh)#G`Qe'
    b'n^_4|2Cc;Vb#cl|ohs;QhGofxC}=8fTdY8L<W!49l1s&$ii{a>O4%_Uu~VT^Hsj+)kK9iyyFN#1yNZcTsbQrqehS|Y;o+OXG>p_5Clf64nGgsC'
    b'Li2j}o^|y+()d=69)mYVdCB`gI`K8)g!@TQK}80tAhWZ$Ud8IRKJZY~@`DJyFjg4g=j=Q(E1*V?nuvW&2UK#hL0m$Vsx{Q{9!As`1-r&P#jz7<'
    b'$`KI8p}vZC4^Mxd5f9U;P$^?=<xF>K4!*zIe1w9Il3~S}j&GEy{Cb{Phq1UR*_i;Q)g19WA(yceN%AXMm6%a85<9s3zQsk|O*gc*U4v7qq^SkZ'
    b'QgEl{<g@+HO2-9VXEs)oHrOX$FEKr~y7?2g&>&=??AFOD2KG5VSm}ELdk(X9%HA(1Os}J99{?KeHfyxwL#bC0zB208bxOUiiR~JbjCJN0983tu'
    b'*R>swSrxd91RZRL@;=OcJQ_L3M9mIcGp1KNb8*UCz$7oL_agQ+4DFH{e(`yfA_8w0!n-hO_yKptMhB(pgJKd;sAs=vtV$SM()@N@(u>}YyCVI1'
    b'Z0XTAzT2L&o0%OEAg?Eb3gI)OrIi0i#5}J)YC*=ZQNa$(Cfh=SR#ug4jTkriU2&^nz<5y$+_@VQ<*gf2Vf?bLPhc402+QipuT>`&rKw;D-g67O'
    b'+<q97GAvcSuI5_EgUonx(I3iRL3s*|D37Np-FceMc%L;H>Md-+7Iy0JDrH5&*@?Dey>9|6LZLwGJsLl=xwy0a<SG7wM(<uyw{f%tj2W-Dx9MVF'
    b'S8w^o$7p^9HH$>Hs8(jv-XJJ)Lm^wsei56ecf7q{^(X|X)7HpUb+s3QdLu_FJvPAbXMvd+c)8)Unl1?&#_>_G1suB-KtVPz=h>GK0>P6qc0HS+'
    b'z}~TUeNT%D4ThXKRtCwcQAL6v3$%5d(V}M3vQhQ^^FAl1=?u7*A<mp3+S(Ea?w#5-oyZQNKBC(G%$0eW+YtZ_?BA_fHEhWX6-;HB*BJS-HZxPt'
    b'AKKxT{`ktoG>tM+uQ2i~OW{zaEYGSe&$Lzp)R$zUr4eB_bc{6$LkpDcEh;+|`w@eIMjC*vF(@Me(HpO$2pn`Xo_z=ySE?Zkx-<Z3@yTOO&JTRr'
    b'bu0Z;9?n*8VoY?XaNKQJeb3PsDXQNhtd;4{+Cd$ausI|Lz=oTkO%KG@Vv8DhfLI$hGzG@Z`+pAbKvA9;v|qe-<1PPV85kHs#DrF5OX0sgN*8a='
    b'%r?KADJajc6zQ?DAJV4$@)o7~4FV^w!`EylJO)r?9?9iSU56T-w1xD?mvkC((p9%V-w6fRWCs$I1O+_NZAu%1!$<-|edaAh=BKQ!P0jK);^y^S'
    b'g*NIgNkLPGrFFXWzjH1n^$TF^=nC*fEQp{i042JQ-rS$8hyt%tpjwF%6=zY>n(NTrgiQQLnn^52cnPd_Em?m2*5jqo89@j%WdeMci6_)ffKznE'
    b'M8y%?733p3BDMx)s`G$kBv}>-n2i{*$@DrzQ8c$CKSJ!oa1KL=fQizUmggftObUX6&b5GX%@#vedhG<DLT%eg#i|!{*-*PJvUk?je11U-p|jon'
    b'lKTot3a>vocfHxl*UNWQh4HCh^g1&@yjn$ASJVK8*w@&mS7QQm6@k}~czlt_hW!D_3ZJY2n%8VW)Z=xWcmdb9`GOOu*r1Fn+Y9m_ZOHxYNB6d1'
    b'5hGC3+Q!a~K<DFVvbwZU=`$ZZ9@a>fc|gB+fKkY}!!ZJjrhL-4AOk7ixX2I`NjK``j&J5f)DnPJZ3#<;z3|fyjXfV}(ZS9as4HUGgpoIMflKEu'
    b'Si?xfK;R(kAHB#HFNClf)QmJXF9OQeE_T$tz@U2rceLr$By!V*qml8rqgE#P9!2>D3J}1YWOlO>JfbKvA?Ujqfj?v^Ai({QVkW2REGmcs_sLhP'
    b'HNgbbkk}L=#Dn381)GOpg)R^ZjVwW*Dx)_sbn?wXAt7nL9Z^bD=+dp{v1*5{eaEqxe@43((ToVI4-57Qtp#`+G1#Elaf4+~GkC(B-vd-*(q4>I'
    b'k)=eKYxq@c*?l>-B4a$O?I#ECRL?jXlQF^noG$p18X`pd784T5;p-odgU|ih3J7}=kjy|yT$4xem<B{49zpPVOeLZiUVUW8$NVLkgo{}}P>k)m'
    b'2)-5q!mgZ#?eJftuaZ)z3TR9e<B4r}h0UAJ@51nh4JK05lqYh+=`JBDknm8Exu6^)sRA}-I@lZ&Y+|k%l#oQsV!`LlP~Q>rzZf|1wC;t7z?UMD'
    b'96QNg<XE8fm){6Nm$Y)MZy{l?teMf``<sBznV&2lb!lxjrAB<oL@^nnEXfyjCWp`KX!*G%frcZ*%Ze<fJf<O&5X33Ps)#Mb#1|liJZ687?#+3&'
    b'S#F_qM<eY5O)iN1JPzVZ;SYWY0mDxMjj1qZ*2XZ~N;HHxFn2M^Le$sy`h0(qA&LCFKMP5DF`KU{vy|&ia{iJJspmo?7U<&x8xGhFz}^S+xOD1)'
    b'f5d$NUIy+HUzHx%g`N1lK5LFXIxst4-U{B9#n3dRS-!-p&TK@I@Wnl1cl>A)7`ch~?It>0LOP@Uzya3BpwF}m%}_)*vg5%$^x<byPL5Y1)3x1W'
    b')E(;4o`baVViW+cu40#+PExY_y}-0+MKIo*kg4q`s-3tDTAPs1v3O3%8nj^e9CYs&V<S>u&@hw^Qp5o8>6U6=xGa@Y$xslFY*p$TpQ8zBu`nt_'
    b'in~=st0FTo6bvmYCi<u8FI1r$Kf^Rj6)Nc^1<nqnqfRJkxI9@Y#qDsyQI!ItDO#yiDdTaUsVUf@`Z~;Oa&ja9Whxa}hp?MetwHDrys56Ff2ECm'
    b'd@o%@zfVw&rIIiZbo!T8FIikNq+fubzx<jLSV+^VFRhWli2m2AXobQB?k8@F#+wt{*E_ay{Mh2j)pp8Ih+TGI$t6<)_w1bh;KX|Xo^*^|)9K!G'
    b'Dm@WDEup8+{+=VD9{}q|Lli;8K7xv87zRp-b9x9k6~lG+am!f9ZuU(45@72iQas-6<rviOsE4;9ePK5IfafZ73S=HZ)Od*T(!Ft15W~2L$fSg?'
    b'I{K>Hm+%zM4^#5=H%uZTk^xPM!v?5GS9hBM=_s0p>Hvd|hi_rF*%j2MRhjb0zp<)WI;!wk6tD(JX17@-pN)c?TavnU_tjM`9X8|$3_Je@?{NX6'
    b'0!N-+fo{1Y@{MNG2jWol<t~&-nXG57B#<aBsD}JoQs7;+kAE>^=do`xv8^a<eRj;)o`m-Wde0G5tJA_Nb?R(gte__EM;9aMS>4_u7SDcU7Jcf|'
    b'sAi+yR7kSw{jBhey{Poi<=9W~UE)WDio&$k>-Oqard%E!Bv+x>?9SuV*!L=F6s?=-5|8V7U=#qwho8OVs~kG|4pVxxM#{7EFf1t^QYlgd{QtsY'
    b'_rN%%62;)@07Pc&d?U@2Gx_i2Y$zNL<wv#w@L%eM>tR?{Z(tc!L1n}fipiC!@SY2re#-2DqZzPicBe19Ay9v>PKE5dApt2g#JwkqVk-1%NoH;x'
    b'6^L##GH}H%`0}xzee}m|Z_!+XezK8@004HmCwVh_>Y3dMOvf_nog&M0YE}kvGM#|5FI*V=PJEZ%mL`3zsvNorKxJavyzP!o=S?opmHQ&Ptc)t}'
    b'7`SZoh#QGCLVkePLRYW5vh4dT*3f0t1OQyd?|-FyE>C`s@LpFZ@;yae4p!m~XuCc>xbYG1z*S+IpQq9gs~Y;tQ_PKeuI`7oPpwQiPK|I^orlON'
    b'uG%j#;n^9*<^RyY!{q?j$31_#_uiZ61X<b@0K$@~=+GC4!xU2W<_&FT!|DBI8)l9`;?QN>FyClDS^*iBdK~#_G8K{$ET``=0l%N}<;SNmfuiFB'
    b'(XWw-vP{`GlAWm6w#8ecV9KOO1-k|VYxhJEVFRxkPIQ|Q?UD1`{Z7y2w{OF?TSHv~7DO@fduSNW>(-rcZPpvyuQU}=_Lf2xKnWw$v&@<X4En3R'
    b'nR@1sFK)~Da7Dp<7hbK7yxVvgUsT`RXY!5-m5*2T?}l_cX<^%L^W&ql$3IWNPnnZ%|MRBlPkIN38rQDo*7q6!?bi2^_Vf<$Pe4-`b~!o{W(0=F'
    b'BG5&z2>*+5^vg79kP^+swI?z~rs|F=K8;oTL+jkdE~ksA<H7q2hply2p&+zL;n@M<Cnm;UTnp2gm5rsRQ~f%=yhbHsMVS61nqGm}0UI_wY61_g'
    b'Y|lwZta*)BuQ~)<JR0feeiDEw*Ou)`&4^Q}mMEFkxIp?|EPn6|QVP`R*?n|~LeKcLyA{?VOFH0Wn#8Vj^^w)aqX^xqYfawEcD1IoL3e9ecl(eT'
    b'RXa>M&^sA8%<6hm`e3OW^BnZNrdzC#t{Ln<b%<;m{f3do=ZN;u$Mi=$lc5xrPCSdD>RVCIVAk~-eKV<ELncY0T?IlQZ1o<e7y-W(0qi;p243x6'
    b'b`RpQLe67bEen`(Z?^0dl9idBM<)c(ia-Tx@v?lF2)PunMbRc%W<WXPVtr2BY6XDX&UF{#$0ui~j?;k&0L*=u`cZ|f=XFIUB4XLR{&5P5rq!!5'
    b'fT%`{#J;ZavN^Tp)NAPN8-U{F#)UhtcqHGoYV)&5mC_4<=ALPuamu~PNU+WV&~$4Y)`?UW@F~^;0Rdq&4e!@9>kdZGtJiyUN*L02CUt^ZhpzUx'
    b'ks*IO7H8pio`M-^FgB9S#a>@<n9bJU<fuNDMctZKB|G4RUKyc@XiHH+fw~bmw=Wb9t?O8K{eZV!&^Sw(%^7;)?f~lnHMhP&NVggsduZ6e6Ytg_'
    b'&7)$rN(d$EeULOY*}0+TmDAL$a4Hf_subRY=@jxsjzd<dv&gC^HSt^gr3R4H>=^(xd3Yypo6XErOP&MJ7YuJUt}?#4z`ZireL+9fj=1AEU_Dc&'
    b'@A54tG9RR8NL4+NipRISfR4w^l=6Tp)8jz?&QiQF|4lfAH`5Vg!dsQ{Zr^QS%${P%uWGn`iPzeIm+vN|-ACbnAATRtW}8ngzjpXuCd@dircSO!'
    b'rGTg*!cPJe*k)O*W%tQfY;ouf5-RksJ@fUWK3i{~8xx~L7R1G#cp7~V`$!W`9lu3Aj*dx1WTgkOn8dR}Me;;A<hKOHyAHH%;kD6mG5|e`U##_P'
    b'eMoQ$Jz3?2YAtTS>=2f*_n+6}E~B`yIoB(*Y+OPx+cJuYdQ}uS6s}Xu0|&d-MfmoWEPHiISn7n>Kw`hH&!pkPEkgqiAcJZ-&o)dsvdOMa@YAkm'
    b'A7Vet1aNtQ_xtdt4<6`hyMEu^(+KnyjW<qCdXWA|d0T!OuO*G#hpVFr&cJt{xEPDXSK3&qO&>62)G(hAo8W-ASj#rdwyT;aC6cPZ&B@>QH0H52'
    b'jaQcFQ)X9}9>^K4U1ABZ<dSvAGtZ^M3}rgfegAu<<}VsDDMbM0Gl8pX+g+o0;ORJjoGzDiaalLAC2v4LW`Iu`&M>ZfJMz$!7@Bbctijx)v}|Dz'
    b'o{v?`3TxOGmer722)Hm?J@~fmNQq!;ts3e0s$H3hl@FQLZGO`YMS|wl3SDpRrSyqUPGYw2wVpX4p{Lh}{_kLLCSI!744Nb{fhHD&m}eo{S8M~~'
    b'ZocVM;oE*4+H9ETK5+U648o^jD_&DCsUYULII#B(gvVRF{!EpQT4cKASu<c(0!;VCd#VFcQ@|5}%FdSdBLFZn9YxsJD@mScv{D8@3A1X}EjK!u'
    b'2VPilZ>R6{A^WIiMsZ4e6}!ABtWpB!wL~rEuPD5Hyl-Q~k>i$4nL1x}Z8C)ZuOV`C>QVQD6`2|mdiV1ALf<X)hgtglLMqVuOe~6biI@vYtie}p'
    b'>>CSh5p@>roSEcEtvMI__X0CE?jDKfb1Kir4TzRkObERnlJo)wKf^49r&`1VGnn4akt@a!AY#&)arkO@pVFe%Cgk(r%fXxQ=F*D~r!I6fhELc{'
    b'b~cu0HxVGk3&LZOaH&S3(=`*$P7r=(3J~qv;qCP;E0<;RWhP)ha5e*GCWW>+BU&Zpn->>bn2fHs6TwuqwHd!hD~l4Z3U$l~T|9Kohq!mQAl*Uw'
    b'?k&jjAuLHy*lExpRyN&mPH1+w6N}L>fp~QFR`1siQ9Rmvl&MK($edg3Or)@I-`ARI&3jZZE0WBnFHsp&RKI$WQtU05bR;N3HZbmjstAQ<gt3jO'
    b'RY?=%V76-P?BGzhVx3Msm6u*tu3aTYReS;hb3>TwE!!jL#3YvHPUus@xOsQ~uJ~zjvPlDhTd!?rXL#=Jhx)Lrve0c~P+GM7)Jqzt0P9BvC;Q?j'
    b'+TdO0?F4a115DG<i1R<}wxa?@KnO&|EO1tiaNwI60}&}+Jb5?%ad7d19ju)uZgV+>b9lV|i*8r8YcY&o*T||*nsWPINc*K7V96`Y4w1n5-BmUX'
    b'nf-T#*+k#ig4JEU@g3I=s?ZljJKI)9FyMfRh$*`8*3T|M>`lp_-*1OEAY2du+bUgkcoKm6m?=q~=8af9k}%_&6yoFO<$w)RQ-EiO%?J<hjYx^u'
    b'q)O$U=H&$qZ#axye=;F6%RJ+RAVG>N<K2UHY<^DIX`Ee2<mL5jTc=R1c9NEEUOO)15!GtnI-ymw3rk|?iu3)_XlgT~%{QbSKLnBV|HpRc$h>Jw'
    b'$Yhxap=SezL-=@!4wU0hpU7;*#GBegm}t@Gj4(3cINe{V%b?5kco!B`s6)?V%bBzpe_M@lO?bS54Hjd|Wwdk(5caq88nkBm>>#8+3d?sMn;e@F'
    b'<c}Y3Z)SDV@&VP_@z&i~de@Ecq*!<c&2aY_G@VF~V)>QfMUqd73IL)Z?w^MoF^Lsn*W0Kc;z?3e+RB40YrDAP$_*$C7+lVpEYqZH=h@?i^=>dJ'
    b'yz7HDj6ThpIu-FXa01Pbre7egN0@j0QkMi+{Z%rr{GYXC@5K9;%PnntKK{gFwl!V|Gh?`cAe`_sOeD74cn7A5J)T~n5ilc=st^og63JDK_`HH-'
    b'8$mU3ebd=v8@Ffgz^t2?_h2vTunAf=ZwxHTgVwDufhCOFbpd2}x$)`^kQEwZ0($%LfwN<k6Q!(YS4)Qtw$^R_D(v-mb`&M?G7Qfikw@T+DJ~LA'
    b'2p*bT0%z2PMj}M55uZ<(muFUHM1+Lo3;0H2R89!{yIQqjrV^B30IR^DZez!;UKTIUtA(`bs6#!N1+0NBo3$Xo{<UpRuxMI#!H)yD^#-8Fl5+3r'
    b'c7(@Ntq!!TBZD3c8N$M)7;fV=BF%u&N<3T>GaI~P)`4h%@stRRMJ355)r6%O76nMCLD2$cZHf~8Q$7O*BnW4m@iixTVwP0qV?h90Qa!mOE-hlC'
    b'zG5m6A`&StzNMsft>(?zzHKDX;sanpvfEuv)dd8Pu)u3%WJ7?n%_RAG4MHcMEXaD9mD>;lm}R}jz47oyQWCR{2{3X})2`tMO>gQfwDp&Ex@l~a'
    b'te5O?vL>kse%a68Ni5jIwSUE^2uLHL38+)FE>Wytv1Znz*k4SU9ji>+A}j-S#NTUFX0{x3VwMgF{Qe@mJr}>$2(PUWqy{_nN%N{d4dGfcCt%J('
    b'roCn!NMMiX=QYC53uJj<T6;huy~QL8yAUu-6=n=}67jFf*#A&B_$d=(mKb*IOlu*Ua-Mq46)AEvYhWe<B6Bo&z7}Yj8x>`q`l<9~tOTQ^tO$vk'
    b'z1Y3_d>+BP5eI+=&@K7^j)dqBnN*@Q1}Q$-^3aQNnDH^<1ps~-Rfi~&(^8f_WfE3T<76_Z%xbEbkRP?m;sNS<gxO!|{h)5gydL~wAo6MZq|-g%'
    b'v++{=&Z46`7Dt{752un9@C<Uawj{>glhJWON!L-#xo%{H%4@$$2I&k<Djq*Zwc`3^{H85Mmd^E1_k+3d)r;NV?*(Amq~!FF`|tsqzmq8$he)NM'
    b'*x)-ZJPBi!L?_{^gcua4hH7>5b)tVaJb*ow<hN4w4nX82rZUx3Ds>%N_8;<bsTjPK5rC9P9BL@_K6Z>Jx-D`eiaM7`O+A_nz_qob2f!-|=}G*!'
    b'?agz^&!~79fxZumNk~;HSRZK;jDi;cc&HV{0ie!<s`LSrGq^0QI<KpNvj%NCv?xEpMH;&g%}IN^8Ql)fi#+KKuc+XC09*@XdUl5LT@e0<L&^h3'
    b'LJ|`*v(43`Ui+m6V}#P@Q&GyDFa)NdLgodC3}jDm9VWonyp8QEQnSQ^sKen4N5riFVCcB3uaxri8EI^zs}MfZ9xtWcMyrEtpOXz+P2miMJV~C3'
    b'U(kqxWCV4JI#H%c70Q)r%$Y?vmExP*Gy#54fv7$fg}niTy#{3V9^VuNE^We>rNVR%?>hkeZ^pHyF*h#4^ti1kpxX-XsYdL=YciYbu)_6V5}bn='
    b'?MsjM+1yA*HcMwYTwQ2eZ)S01c}%z4^ILYaIy~=s9P-fx<!Z==&AHL+6`h2oq;8ckW%wtGN><^0c;ikbq<(Lxr}ro97zDtmVb}daVC*p!6^7rd'
    b'@F7D%KTAkYW2D6Y)RUL#na|(7iNd*!dpk2D6QxYIOh72t>a5%fx4kHG=skj_&c#jL2~}yx@lATjEFI9A+`IBE^F_r5Ve*L(!;*b27j-)|@+^!-'
    b'cTUtURezy1+DLt!p#C-f^T4x9<d&&rd>jSfB`XZ7l6bcza+j|y?XkVrp@0jUkpUgDdH?#yK~E!N5{@I7<Bv?6n(zv7*C$Qmb`K}g9{~u|S~>ed'
    b'Qtr2H<6H)|DWvDcI-&J@t-F759SSQ%TW?oi?9pI*aQYoO3VHffY1N}pIRZ_p1Yr727zUMDw%gIV-L_b``U2wT9xH1HD~{a3?{@-;X^>XPl}dIN'
    b'E-5nPnUq|Wq{LfoFP>M$Q(vW;P(Qq3Zb$lJ<uK=N&})AWsG?5;;4?!7H`4IAM%X@{3!|PP{Nq!k;Q)NNLs3+y7EwxgS*O>g2M>j9M*~4RJmhof'
    b'2`R&0u^Qd{IF(|7Wkgt=xA`WPcFp<qQRh87bo8%VVKRzDoEHrgz!ke!A)$R_a(4Ro;HR>;2U}J~eXo#ap5G_;qjm-2ooBUI9h&|Qfd2cFZmKgI'
    b'UuG{^=UUHIcJzQQMVaS(hz)hxtZ}hAyylZH0FL5*73bexRMqp*I+%e%z)yqWWIu@G>r^zii;!^0!@f>lE3~?8eB;ro>PTi!F7f{KA>svvBB1-{'
    b'(kLbTn4nbQoYJ+s>4_>BofgMf%Io`-naYgx42o7!P)f6jcs#XDI{t^Z@74eG+B@p3=cUYzsI<cPO>oQkHLp)1;C+xLh`Mo~6)+gC9yF~{0AHC&'
    b'W>bNK`>23hXvm#LZJEwIRf6|sUq^MHXk`a+UB#EHjL&a=%N9x}VR1X;h85rybbj3B-VQWmLAj}$T;CpT9uvC=38zPs!kzYya+|y4;3EKbSY50C'
    b'(EIw{q_pGn@!P<FvG<M%ILI0Q=;g~y#AD3cgk?x8rGM5#pOe`?GQWiSwMdRfZMq4Jx-1_y9ebGGqf4D`)3@~DRCpi)fNh0n_+*I+ufYWaaLP4S'
    b'r8t6(zfwDSuH9>c6-^p8M>O}@({GP5U^D&U6aXIk<KstORy~qMWCS8(2YoLi)f6N1ev29`dWK*7fyCsqwP81&n0F;lVD2;DIJ?^`m%48<mm)J)'
    b';Of#51KcAZn;lI#oeo#Rw0H>LVE`^c1(luQWm%?Ap$6EmHtFJX`BmRB&*}R(@76F;wNwSYH7uZc0SDWL8vT773)C+)fY~)&r=8gxN3zC{n#k|&'
    b'+te1^D{3+*uGx_HC<=R8MqcoZ*T*>e*kj~|4mx`x<hW|(Fql3)r4pJ?DvEtgM_>QBtNhWq{meOw;5>SlGWrbw=h0n)U;<9f!^61~WV}-ge*`XN'
    b'mZ1P^d2u!+M92n<39z*L)cGgzW#`9kpM2ZOrRVXEcyPqySlFCLvUsRs7EUoNlw9ri;T1U`s3K&Z`{#9Q-)Dkl-#x3k%|};tkI$)mzTT=!@lbgj'
    b'IpT!Z>8B6w#D~DdH%vM^`PAXPY4|O@P2kn97tm09eodZpLA>2$k-42sY0(Cc7U-h%%IcRdoLGw(MTzu7!x6zBN74J|%a|34)`QQ;(^B8xU>I@@'
    b'%)$V;ztVylc$b&$T)XB2?1xN94?+fsY_b2^xS{Wy&}c5<9Fj5%4G|Rl62D}#MAe>OuPzfZSqla2C16T>Hs2{IJA?!qYWw!v1wb`k;D8+q7xlZ4'
    b'hIcXZK)+Hxhb|I+Ct=H@J80-nJ=w%|&pgB=E@M3hKk{7Eed5F+ul{%I#V2Hn=8j5NJ`KO|2mzk@48N2`No&y{OVi3=GuyG^^vt|E@GFXfJOL@#'
    b'i1)$@#Qf2f1w8S{El*qf;dg)xmNkiS>>s-{3dw(`zMFTyO-aX(Fs)N8U=TnzJ)zYnVGP*Kl~tSA0+H$Rfpzht!sgwFl}C~_F80VsuStjvwo}L3'
    b'4m^SNB(q8o(i1A*vu{;;uOCtK;=-Ox*3{0TJ&!c9sfRPFLYJBi>pPS`(9H8vZ$x;F;sUGE>#M{@O=2D@=s5Yz@DUwCPWW}Brbi(<)A8eI%Fkox'
    b'2}|Sf-@>eBVJ9PTpA92dqpKp5-0!(h68YhQy#k;_b6lJC9q^XJ#9@$Ku+g`4&2(#mAAw~+<q_?W2PtAQoW>@1jnU0o7`46<iulXOwiuXYZc)~C'
    b'@JO5svKLjbUfV{I@%Tlz^e6~J?$H@9s8sw$7Yd`p?^3-kPC!-Y(5`!(p_|vNUX61Z>lVPHuMv6l8LS&Zl=w+I4He1Xwm6th5{SAp9BN;j=m>y|'
    b'peoA><q)T~sJFSwRYoCrbn5Ks@Z#7MCShX?o*kcX;eJ3|nqO#Kj8c|1m+g&C2w?yf0Cq3&gu(&|a!;BQ%!Af^5l%W0+wLr%Fc$A?TAm38);j{_'
    b'8<{rl&evgS3o0}LdL>|XWtTHFe5=mwvl*X;%y;4Ee`SDAR)vJ<(p~_{B2Z1wpKH__fMza}#CG+%I^J75J9*OBZFjHFI_bMT6aJsJw}7i+2^)uJ'
    b'_Y@pD1e695kS<X`LKH+rMM4ooKtUxe6uT8M5k<lv?CwM{K)ot<f{Fps(sj<^oSpy9?g26Hec$i>_WpiychBsz&&)hC^Yrr$v4C}5WKRR2l|n8f'
    b'apZObtk{l9W04FO8FLuje_K2GN=znv)o};iO(Rdb=-niHPP9Fsc!Xb$HWI1?rR|oav@Oy<DCsa6C44HvpM@!4Hi{b3Q`aIVb9tb_(X=lfnd%iV'
    b'G<@~Uj02BIIf8c$d5)E5APkuj>Xh<PQiX%dPnd8BDe@GPPFWsy`n;)N;OXrEaN|Dk4iP2fS&!TVjYh*_C=|SaLQ<wdWDNJwLkUkKgwftDjbjqJ'
    b'2qiTm3}=9TBT%LxpoJ@v>uaII6ptiiPjHm%YiD3HVv~?u1(FI2*$XF52+FVgG<(sUVmQB`g-9n4oXY*;(WFv4A!QP|#p?lkt?wfYCi(`rPeuFN'
    b'f_2y!z<hH*Er$MK!!B~F#u8(cKsvdWIvUZ68V}=ORV$TY3K=cLmpFlmmiU%(!sTXn1&5=UHf(oys5u5?xD2km)s%71{xJ(!n0Th+ZKPO1Ph+IO'
    b'Li3`)0W==8_RGng5lYgyf{ceBSYqw=sV=)5DbP-P->V#&UInkgYl$u7nwo(|vNIft(ji@0f!yFQDq9tYC4&PA7MFnnEhRY&z>*}#R?Ct)SQ!{#'
    b'$p9H8Oss9iY)MquGFWeh-@qvoSyPO&$CiXcm|=$y!&ua|gtN%~n8gU%+fSQ(L7u58>C6~;V9tR4`^hbNQMf4J{Iu5G_P3<?ZX)kI3<~U@wGeGW'
    b'I|A`Zt58HSJV0%AuZyS=lt$5ifT62KP8FMpcllkr18lvPC)(OrayZCisrv?GlhVDVroF74hozNciq2a1sEuWX4+CWbiKd?PEOt`wR$30B2h*C)'
    b'ztr`k)em~<-eha5UOqeqR%^cyatHP?dj1Gjy+bW&XLSr?BXu)|Bj0WY8zX04nj?XGGEmN0wgg~EaAoB#dQ#tK$jY&l6jfy<7!2v9vN?>=)^S?)'
    b'^mk~=p*=BJTslny?YxeWy$n)DF;Z^s$V3sLZ%=v5_r`Pvllz{IoeKa%UDiP3s}1}|Laog=N1mq)Sqz*(Q<yA<DIinEN~*V1SPVUw3et*F$W)-O'
    b'ph10J83RlfLsga|!^ET{b;4E5`iP^6=uO8+3Mpw7*phT>>X&GV-d>ct-N;;-6yqB6LdEe`7-iNSwvm+O?o^2S*>*y~mNCOZADdSlAmwR50%1~M'
    b'<P|Z7w2~fWYO=(v2Qx59<Y&&rdMW7ouvkGHcVF~VUuoH4mW;j@QiDTJ*h@GOy+%iMuO2jdQfzlN&Y_KeBxO@SC}7BVfi%lh;xJvH*Oj85nrO7+'
    b'DdD3uq_BA&N&0>Y=DiEcsF*jU9wt3HdqvNSOKuwUHrWTYU{Ej6=7~N(HC3dZP6L0t#5v8rUo4WV!GM|qn=(Is&xY|=xBc&zZa192e)fkif?gK7'
    b'-*0iCZqoB-goh+a98zGO!T=Q#zh2A`gUK`^<ESNo(*NKj!BJKVx<{DA2o%sKhb(t;Y>Z8jq6Aw?62amskjJisJ<D+7uifdo`6;f0#v`ETNYO2r'
    b'<iIG-`a{oDx<E311Me@R*wdc%ofLj|(IzzZAAbE0*Z<lQgMUYfiA!SNk!7OPkeH058kh3z>i&SZeiV*ON$6fi{C#Q47DF+>GPs=h2;)%DrKkY4'
    b'{+JRz+INW5k{yp?ZXJ$YusM(9&R_h%OSIQLT6X4cuj;DAwcXDU2RiQ%&kH*rQ@5Dcv4fOqiR;S|Ti*v51{g+9E6(qwG;3k7zunHlDyTd4RmID^'
    b'6204rP|$91GhA~}{DLYzDIf4lvnm_;KRNW)z#L+ZN8W|V?k9-3of7#q0WKBHi_d5=drL9+5AGJiRMrMkU>XUANh`#%fPvqDkgxT35VzSRY$Lfg'
    b'#nIn^LeciKqe7KVjvp=*JW78edXH=^-x*T@;>Fuhyu93-@3?$~aO%h{VWN+sCc8!TYlbKC_tOmF%--3yr;ME$4)wK3{U@N&XH2wn?|O|-vpC||'
    b'?S|pJuzOY?W(G@Z-zOnfH`l<{h{IiNg#!4t<_ndZx%IomL>`t~7N<)lv{l@gIy=JZxo&j|`SjVolCgJY-qIE90J1pt&k<JzEy?Zc&)!b?aRdq2'
    b'E`rUlb?3ZYt7bo2udSMP=l#yJjhEm9A#t4e-U>b?1jH)(?z(VMyO3n|MCm&s&(1bB3e>))$ubpH)DWjo>_8{a6AWf}O<M)><TYQfIk<02z($4q'
    b'w2fVz_>ud3FsG6yI(lP;nXmtc4gq{g4nzA7O@d%3aTii<SiB@2tp#i>kJTp64NHx;)4c*`73PZu#IH9UJ@tune;GHHo}`J^0EwkK)1}D;DP=G;'
    b'm7t_v5@!B=0m|D*-d6HzCp|R05;k8gfq`kdpvACJwc!9)rH6t~F*4Y1^q%KP^O7=eDz5{j+;~$m&Q`AvCWV^}P-FD9V+1LW)-aUgs;Km1v9#6X'
    b'y~*9~;Ol2cuWCG)JA3^2p4}9F&z#{!E;%iUenXloT8Sr=1qX_VPkBcgGQYNyWLBB}{1D9V%;85v=*F7Zn<>wD5(avh*Sjw%15A2py6H6Of&CuO'
    b'u+8<^P@CPB31Mnag>fM-#!EUb*hkZ;r$*(os8>RMjNa-A$8<lz$;g55%xfZ5lPPV-9l!gO>IPqv>3VxSp!rIekW3V{1SAZ55&ABbB*Y;p(N1AA'
    b')>V*l`To|j&Q8J4`rq13(YdWU&=`KcA*P(_nmum|7RA37-gv;6?K3}c=D8MB{Hh>)U8wvJHdo1<+;&vJc+PQ*pDyIlrVJ`WNN0WzWqN+qbM`v7'
    b'fw!QLzjyjO;XFYDkMeu`-lh8_c^X1M3<~b?bfslRk>t5xpdurECczpWfN#f_iJ+&>cKKyWlh~RnK~956>AtrsR?|3H{7NG%qoediP(Tv%ozq9Q'
    b'#?}!cQH4cY;VaR7wERU6#BEz3zxdsoB}k9uO%yfuQ2dNZG`^I2=d?<`na$P6f}NWxzLgi5ERDN%;N$yvFRr8v{?CUbu3n#&-qrA@i=ZqS0>UI~'
    b'<2TiklTyQ~PP|`nVW&MJ;<C0L4S8@GQbVARz7bW62voEq=Zu?A3c1C5+>!*0tm{w7;p7pd>^D%-Z(H=j2kck{`H=nNQn%0cX8CpgnqQT=>fTTC'
    b'n-V>Ky+z`b7Y(0@V$o4y<CWVzG8cS+hhbaO7kIb5<0-5qV6~_fwu*d4{4;<d%eJxM_Fqc0!L!+NBP3kYrt9jMC^#vvm7cgHbc~7&bpp#Q>+Y&i'
    b'<Q7URL39Y7<)uD%$~ZXbv5=G-j@tB@;bN*&@L8ApeO#d3w2h5psQ>T0Np3Z@=-KOBb}!9d(k7<f-1#HaIMP~Ry4`KiS3hEW43JmCLX>fkOdLOc'
    b'FYK0t;j2YGx;dllZrA_Ln@+M1GD8<AHrDT>cjQi@voo_H4Q;t(2Z^-BOFk!m+a;I<p|h1X$^0lYJ;C=VNtSqNk^<TcBu3TcQaSrq*Z0iZoA;y~'
    b'ogqY*2KMp}*yC4vKkwvq{!TkXHvuiRRIQ2DAD;f)s%Ie2f7POb_S^;(ny{^wRx;6+h|i)X^eJJNIjQn2TAPAq`i@VLBESAm0aFNa`L|A_(dYm0'
    b'^cRF%{`~9j!OE{Vkxa7Fn-7%K!cQd|N&&cuioGS?Lu!{hp}Zp{JW})_zQWE1@f*zrR5hq0jlv#q2odFY+&v*}&wGA_j@c6ZIT(Tj`@VuF=rX@U'
    b'C{FeKOaK1T``?4*^9YorN5n^|(a;f%o(h@;C_6k|R|N=Q4YCgK&~8K$26b#*75oxBNCHcIKqX~M=J)h<fV4WX+XzluQw8EX`Vi#*Hp;9E?Cpl~'
    b'nr@@Q?>qOu>H3=v%HyN;ezS<`Iv-gszECv;O5cl(x%^JyQ}UoGL)rKNxN;u7Dir=cD?JJF%Ef!=@60Cx#G`f4PxG2vDNR_{-0wQl^Bq3btxle('
    b'{a1+Hm^M{i`~P789u`r4M*Qv6Ty_OrQY+|^7<U@yH)7xEa*Aq2zYldI0Zu%8^Lz&Y3)=Ybj+pxbKuEOxkOPof(?7-Ji3sW(`UBYduaEDLe_siI'
    b'=Tk)dbpPMG-+rbZxe)Bgq#jTPNB}a)zGjf<broX}ouZKc1ph&Iap!t`^ABJh4%DE(GUq$s14xyBMfkM03&{QvU54$J9>{lLEBNdB$N$-RFM~V>'
    b'geag-M6`9k*wCXDiRb@t5bQILm6CsJ-=b15T@<@(ldzrKDzl2aTp9#uzG^z@Uu$3d4JHLuYTrFU75UeQs67D-{vlAgEl_%vKt4F4I&rHTC<i#~'
    b's*FJs1fO#F`jhj9g{s$ElyKGPbt!~L-q1$}q{|u*pSyaEHW;F7Xz7pr0I>OIuws8Zk{d%LEAC}yGZpB~Ya{3}Ao$eWi5*xfsVwrXf2IU<(jC}b'
    b'iE>hm74h@o@;YHN`pBn`A}WNkP26fl0{YwWmA<1HT){Ue>Rt`)zkt=yK7q8n0~6LY!~LDj-JOmnu|3~42t6#YKZa2L3EQ_<&!Iv(?a!%^q-t@J'
    b'lXADQz45((UrN6GuoE2<2u_uFh}K-C!2XqN!TSCeDV;R0JsUb-?&P67l8)<IkuMQ(LfmTSV#={7jlSbigTZU<;X3szSV<LRDg&b?jV&rY^QaZp'
    b'KLcRKM<HAUKk&OKp+)$;-#_l2@FDf@x1Yf-hi8flNeqs^7oMg(15o9P$Dcp&FW*TiscI!b+#o4qH*A7mC~-kVo_SQ2*{-1VKVU1P)fcHO`=nh>'
    b'g#$CMZ9sP1Q+H_t$v1JU6O_Ek=hJueyMN@+Xs}Ejb);`{^in(YJb-_CF0wG?MrPM8hIK@(xK(rK_pbi8E#c#{B1EYtJ`}CrL!$6{C3;#?u%h_T'
    b'v6{AT<qa(;+5CylkOmTWVJEd5_LZWqeELm7fgacbY$2sEy09z~Dn_3R$snIf_bn<U*Hl@yxD{h3!n>u6UUO8KA2|&oqAS|ycVK}R0;@4q<;<CN'
    b'j;#%-l*^v!S&vu2xuiTo1G<!sS`#nncZ5BY;Ze^-jX#6!SDIS-jXWHl-D$p80;yUh<U#Zi3gdULYNh0;_mtO)@H=Dkh30JjAn9~tOM8(A+w{4j'
    b'gzZRMiJq#|ZX&s@!7TV0qU;So8o}I=N#lN;^44m9g6=BzQh<J;ThOJ>SHcGtsH@yu`>hp#{)46u-}z)tZ7p@!lH4jek+Al`arzx1i+Y(_f&yfz'
    b'hQgMg!Fuk?N7Wm2-W}UgT2|50c^=Vi<BJ0Yi?dT}i{1)9!Ce466747DsyiY+sxt<%scoya;qR0nE~MbE=P*~va<1=Hh}_0&mcZrNHj4?OA(_1A'
    b'SRvm*#~1WFH|V4wygv?bPhEw+l+{EG_nj8-44s>!nR5=z4DzSyjsY;mMU)Ru%3q-0X{7-2D2-1!W&5xC1+3&I&9&s>Rn=O2DdP2of6m;vO+MYS'
    b'5$=`DoY_cn1()}cLsW&<K|75cm3$bYWW#?NgCDRpk~awK1q>adZ=<_|mYqSf^nDw5!M!LfO+~Z-LVN@4K;~=7322%cQ3eNCP2mh%{|FXvut=0;'
    b'&+0feB#aqOVMfeDiz);t9$EQgRLfxuqhl)9QwF;-Do3Y)n!Yx{&tSDy965Ct0PYx_xzR5(UsepBMLsRgZM=FTC6D*@BDqe>$sP95-TV(ic$7{o'
    b'{0W^7M04xEP(l~=sydT0?Lc=beYl%OTTGZTYpdh&#d&DQI2O5g116RG8NH(v09QcxPcEX4cKW!Z&iEgqIq78BD5{~i9Kh6~gOM&2n5Y6^8EAYb'
    b'_Ta8Ga!A<AN9p<HZ55Rw?~3%yZ{%Exio_!ATi6}jD*O(12HTp8%wpr$Oq=64A!7Rs@~Kk<JRG-VcH13DTzkEr<o3~u5<#&C)&)BI%-@elu`(a!'
    b'KSKY<Rzlebfvx+xF>Y#L^z^88RFv4Bc?V9jRbM3_!E>`I6qLehiu390c5?oC5R|D+f!$@8(L!Nm9Lg-AF4@~9VbVZy+!+#XAcQ?UI-%?nIY1i2'
    b'E1+=lETqWJXdzF1_^b)RErf#asV-eHy>Jq?xpjcjto5EJQhfISU>^C-d`jL1uUU;(8}2SA;fK|>eiJ6P(#%r8Csa=9)t>~MA1DFu+R3EFX5eiy'
    b'Y9#vpLF1|5Pi6nrD=^@=;0%hqR1i)~e|y~jYZDZ?y=-af;wOYc<P!oZuMjGx3Q%@3S)i&Y{s_GVn_)P+7p9I<8cJJ$;Xr9|)a+U097v9woL;3q'
    b'3UO%i%bQ5z%58W=4uwUHsIv4!7q((;jP+QDiHa=T**6T~9cO30V2+taTEN&X@hCOys>P>UE3-aNN2#TU<`pi4aK2F327h2{+I~L>V)$b7VFZfo'
    b'0V-2wP|jjl{4(++9kRSW8MPDS^LG1fhN4zN<}3m0M4Net7UDY35W+eEArddI?^l;us@s@DhxUOk!;n0%qsAX74Mhbxnj2+6|Ea<kEMV;Q2o4=o'
    b'zNKmwx$X1-2-NUCQ-%REMZ+nG)JA%0&5!D5m>5yJCIJ9V<?7RGcbkRt@1P!r2Q`z+Y4u<IzJIy85S9AzF&7}GA*mr$WZXF8HRME2mj95;z_w2K'
    b'oI6~uGn)8pUF>7|X?A?;ZSf1=p)gqVqU%bQD8uS80?7A>Hr?Z3fFmNF7v}&l25++g$eP{C8<v6@^A`v&SN(t`WiG{73|)HOn087mpuyG{?*c$C'
    b'=0H{RLDIN8S7{8n@n}r*?={TSrYOI9W{!G{!=V-D>^glLo=#|U*8b{V2y1`s{&#geg9=aUo;z}PQv{d{ZC<kiGra)VfWJQ{p#tMt9|gNN<O`wB'
    b'!3mmgV%EJ#`e87||KCH;FaM*#vFDvUa`*%z*Q1AfH<MlE?m)q7Y}I~G=bS<#OUD4xRMrofKBXzp92{jzj2bLCAqaqptl-gpff~|jVW&Ju#Fb8m'
    b'Zl0mcf_L&0eTQ^jhPhw9ieeup_`#&UPsi^N%me@Rq7d!Qw1;=CnK7f;<oAoW4wSI9PjJIHcDSA0vX#^S2;tu^+DpS75soBUhdAa=y{zQORR52-'
    b';*^n-iQHhiKa4T|_QrpND~2X^*!uBD39QSmPyNMzidFpWMbQ(3Dc*yb%D-*&AIGf=#~-47Q5_#HhFl#&ERb8o1_%1rwEqs2s&FI@6$LVK|K0oG'
    b'j~5H;a-X8c2$T3r+y8Rmzq$bY@oGL!pj=S=9^3)|pKCvgSur|9u&IP%N5nE>R}%A|i+J|jP05voQZ04-@bu?af4=+6Cf#%vqVzb3K@fKTKs0wL'
    b'ENFzq)g8rp{E|Pj0Ns#V&l5=0LVY5-pZ<SGxGX69=m7wnF9?!FM@}5P06=>miepDv=LS&1@@Xo!PCKPK`b8f6aGO9r#@$LX+ReS~$5zB|tAzZG'
    b'0j@eFLIp<9D2ZqN?Egh?1-W$0n-Ik|5F{Ihsu(mQ?M-u6_QEd>2>GUe=xi<@sILoah(9`OzsRg4#Pr!+!5I)gMEw143W7X4R`^v+pCX!!wsgms'
    b'pey%(HvpZY8kCQ&v6&EcQqf|hcvAcxsj3<~c<of1;*02eA~B=hRxEz`FD9ln@d7~u0H-?Mz%okmLYS9-q~pUX#bs`53ea6!8~sib)hGUM{k6Nm'
    b'9^HJr>Io_0l6OMdLc2`d$xg~E_5S~E2=1RNrJMdXR_zxs|EV0$tjIk@YXHb^e=e3ho9Jm4Tixg)5I+VF{1;R=CtYbE*WsEPC=}QDtfh^Mjlx6S'
    b't^Q}oBCr=~h3zc>>~2Dpep<*S{ghm3_YuVsAH}%VmQj=^PP!zbcdK6_uX+NFQLn7d2EYd1CI3SLM+H)?beF}UX{)DP{@-v_U`Z8?BTt}dANGBK'
    b'r3lg``bB>IK7?`kPk@O31~%dgRVXpipK^SEM!i?_l?rkYU4*pqj>o4|xJ|UMCVuyi1WO?cjyL-QpmFR1oB=0&LgF&X8H*hivMBWwInuYNTk+Q4'
    b'rBR^v8Jb*vaShi1ZW}j~e@AsBwV@bcYQlJA2TEUW>u%K(&VL&Nu^kE-V7pFCauGKWpE@Y?=wF-bzmcQN`$q2uP4s5`S5=;p%<QFcB$MEr`6LuN'
    b'=EB#=JezTe)`6Zzb4cDFdf$yKdG`<XeKCpC3QgY6U`eK79&!^N;63`%E3g2<;uqw0Mm84SU&lL+G}i)gw}q7D<3AEY6soWbz^gh@k7M;#Gn(gO'
    b'5>7omME6k)Vv|_s_T(x0TmI;8U;(hrLXwisfpd`%T!JtMJ$=YS9WAYcRa8jUYm_Yte)>Yc!+T1<-NRD<YmflO+=?O@EaSp+HY_3KW|T!Q_>Bm@'
    b'eKdzI#nai{?bq}>KY+OZ^A~8avyOd&bI7@_<iWbnNF9t^9PYQgCD%m>QTDd{18UXz8r3Wll+qRu0mT~pQsC$(Z1Et(fh)vMod7vojxP=(pR(fV'
    b'-wPqFcqHn2zVk<LJ;4ITG$i7(?B(<GM>t%6c=j0pCl^7Om%orcuDdo{;s0bgr0=)`?*g#2mIvSEqt`#Qk;i&7QHn(KGVv)!bY}CQI9D~fFN$&h'
    b'oBsuJ=%<pH_{`N7fT+E9CZVTle6+|$&!WO^0C<y(S~rP}qBQG3z&~<@G^0r;zLH>0o~*0Wc_g(IfI0TNiM))sPiUIIl9W(+k03-HG@PFX;pXqb'
    b'uAcYh)olQlpC#bej3;7#y1ta?fTdOB(xndvq6wu+Cd6Pnd17?`j;%5EuifOnRX}mbrXi@@1e0PXxp@R#wQNl~0%CE3ey5Hag^v^uvBw$xTetQ%'
    b'U};Ih);v-H1o4s&C6f}g`MjdJvtnQ8kZn+vs=8!ByRaOJYbuMGv^~_nCw`Bu>(1h*<PNL84ia;(#(g4>h;(w>ZmxYS5>}GDO~pIZs+GU&8bpyN'
    b')N&At*}Z>J>e4CTO|1I`0}1U(qbWs6#X3>5K*bt)Qjo1ys-vxM<p%nl1JuU&=j~PuR_tp}jmNkl!;lcp8fT{!5VK??kH|UsmR#W>EzfvwR?MV#'
    b'2v!0@*Nif;x=?)CPcDQc0M)>0sE{`p>~wraQ}mgA&sXvQ$lKaUG{8p{v5+n^C^|>=yH-55JrVt#(?U<VPP?CS5J|%$E%u_jC!xHPGco_h_prDf'
    b'0QbIV5JINVN05UQdbgU|EP1E?1*{gTl?fi1C(K9VGA&HoKAdFn&lV-l1z^hH{7W^bF)7Fwk#zAS1>v4Y*||>sVQf_*4qG^pM^D_A`<I`m=N4|g'
    b'55V;URb{@n1S?_v1!^(8eMOR%U?*()g^{E~>V7@Rx-L}!P*7KIZ~)!81<jsD;(C4Efd|Xb1j6^C2EeYkhTg%{2$GzKIU_c>>L`L!CHx~;`m)jq'
    b'qTI@v!^v)#Dd%1_92E*coN~&imj{|YiiDl@<ic*-_7_Vk4VE>;(-~2gp6&#%MY_iqADKyxtja>zco@E1aRWAIqgMBm&{!7b((n8i`KJ3KX&32L'
    b'S#&KVS?!1^5#%;BZsT<n^(^(N>02&X(ol#j$~!At$=%=+<tsw7qBXU@f~7;Uy7ZR-)9JBIC`>l*XGtEIvfyIuGGJQ9&$&o8H3XG>(XB^Bx5l7@'
    b'_5-B$O+pM7Ge9SqvGdeH5tGes92-SG)r>#+9!B!_w}@(}q|l->C|$acN3%-*mhkmAQ%2XdK-U#la&uS1=EQ`eJH5312_*H-ZAYbXB;$hHp|dht'
    b'4bO^xh1yl62pu_e3c{{X7&%%S#$idJ9~dlP$MOW$qmo@vvN$Pl{B^zj+)j}|c(<8=Ji!@sv<U`QN05KAA)Sa8NK?bg)|d7m{~a#lh%k2R6=pL-'
    b'Pwh>*X#v@46kbL4UfrMG6-)CVBGz(hJTFoB^&nf~2|WfltH+dmzXo!ds8mL90A-^xh#J2UfWX9uyU|@%IIoSpkQ{d6LM!qH*hhU~zVIytUr4>*'
    b'U55pHSCRj$QpCES`-umMWP|ihw6$QQq|7VFfk`_gtTEQZ)5QLqdeDQEoZYw~<ed21Q#lDI2Ag<Jl?&Jwygq{5XS^)tR`cM5c@2jUCt|k?xkMEH'
    b'aZNP;0XO<HKOu^~j)ATU%xjU;k5p?J$rbOdeZT@G{C^&wbdsEWD<6v1QEy38=+bsHB{7JufmZ$w5?z{DSJc#eq;r(1C8@2cto1zx+DS>vBAu~V'
    b'__77=5Wm!2%me^&PBm$aNv^%#<`_c;#Xd=Lb@a$hO({kX1;D)@zbjH+{##0OvQVE$dh((31SG0%4u^0PgtilxhzFpjO20eG%7*^X_gFwQ1PVZh'
    b'zCpXi$*H`DL;6-#G~G73QrRXdQ`kP;`r7q2BK^mq1HTC&`)PE$>`L^A1)zZT$fyNm1L@Q(>bZ5pp($eI6n+N)6<O}b(4p#r1%(?-2jJ$MTq>d6'
    b'w;9W3q4VM6nT{xt@XZxr3Tz`%3|fb|wS{hJo%>t7{)#H9nkr69M?Q?8C}m18RU9pu#-(I&YR^~yqICUEdp`~k3ci+-HKTqQLAP}5ssQxgum71o'
    b'{9i8i58aSrP+9tZMybo731<E`pe%7*`2SV;obIwXbo4d4qqZO^6vZh!lq!ZEF_vzEVch=;R)!<RLK7@Qk*9(z$~?)Gm6rOq_x^H;7w`Xtv4y_m'
    b'sOj!ntuoRG@LwqJNvEK*V$G#7*D()<*<_D1eBsBV_5jSKt#G+bq9ZmN3-F0J+M2MlJdq$?*&n!YrZ7pw&kMi4{jy=m0zX-j3UE&DxAGPX&K@s@'
    b'6lL*AJk-%Sd)@#8Ph*M?=%|Ag{VrNf&(;i9;o_&B@7_2f-iwi|atgJ6FKmt(Hqcqh9H@{>UsTk%IN_fu;0=x9iS~Pk1C~#k_uN4hRdqkpDQc<Q'
    b'nqW4a19UJZ`@C@1`TkC(48K0^s0R5P*eMe2d#JF}Yo8|LiQeG0sxON@9uM5BD9K@S@VU3|KmK|{H2R<Y$i#!67QQ7Ou9zTcu4yI#n5tjvTe4%9'
    b'CU$Mq5BLqQM=#Kmm0`(X<QaLl{LRt1lL7clP1u0j{O0vWPBIG|6(!M%yj%V5-YA20gO7!&Nh<YXWWEqwaa$!nO)JQS<ONu5&7Y?(w{ulHHFhVH'
    b'#RB^uTzIh~zPGVWyGwsB9ah|hcV|@w0C_2To{HMfwk@@H1V;3_on1%>-bSC(cozqkUH6`_c^^^F8~HLbIF%aKR-(9IP1asUAX^EM@uSxB?K5V8'
    b'(Yn(yZA?+&N_Ejhcc)}<gU<2#sHm*QaedsN*g@`ShEiWteB_6kJ8&Gil7QWRcTGX6mj2ec3~xycm;nDzf@h48UYlenqaZi=?z7Xw>_570Rhll}'
    b'2RjqdS~(%YQ9mUz8{;b~J*zwhBgbNr^YB4{%T+wv-b(D4;?-YFc`2m$DjYKaC~~N}@mYm}FHcq+>2vVxNx^xrHsb3iNEFO7N>4)H+4k`3$2U*2'
    b'Cft><kn0aLs)f~i_MHh}zSNaQ7328%{0GJxboEBEsCr!4XBtX;6s(mjFeN2&S*~q3_j$=hvtd`_mrel~yZueY)4+>kg9gb2N&}gXl^xqgFCT7|'
    b'u1~Htqxig>?dg7MBhF2gmiJ?Ws)n>3m@$|(h+d3W;hvql95DlW>r_8Soc-9TY(ajITBUn=Ed)_~VR)<xlBqG1M>SO~=H&z0U!9yWdi9yi&Zc@n'
    b';k*$?HqS#R!?yCb9rfPVY!!PApTm^Y?-$)nobFh-^B8p|F(22omYRpG0sGa`$P@NJ%dVT@ZgK%C#{#7>{7}i$d)~UM4Z;UfWN`Lj+{i{Xy=em-'
    b'R9vuP?L~r;^b=7lk4~45)VO5>PTfsCrZY!MR=m<5->!PVwpu9b2dKQkU)$Rot@?!bUkv;-aTa!{t+VxVw7)wMY@jR8;O=Z|?yNp#GD+ZzvYcRB'
    b'kDOm)c5$!7iwEub3FD8<%<CisTi&`F^ix!1y0J12zeucjc0zl5@DL@2qpU|M?^1qf=y;jFY@Ey4dGW=Sx9+;S+4DzoIULC`PmX=H8k08x4BkAH'
    b'4cNIwO;fVWjRs_nzk#VRzwU26G$@JXdRTe0xs}bC$LXgrgArXDRb%INp^i%*YcV@g2lqESJ5DtTSJoqU8s=r;$7dUtNtunI`K3<{Lcwu6MU|zJ'
    b'rm6`43y*}Q?@j|0QBA(>H!UFk?6JX$oeLp+2Nx#1tgERsX;?gUGuK}c49~k#+tPeAIV-Zy`car7zI5G<hV%C}OOGF9P3~_eAMlRuGhU`XO>KfK'
    b'Themh)yutY^(U!`LV9_tE8|gvZ_RwPC@^aZm^!pj<;0l>$@@_@f>;j4yp%uAXc=~bD?fY`>H(+vL+U4$?qYc0a>;JKS3gw2P*E93F!O}%P{DlV'
    b'q{%W|lCxni7d<T#Mvu}f_t`N}LIE6l*-?GmHpY6MH-qf3i^p`=$=rBFtg#g~d?1WNH|%YZaATx!1H1q*J5$tAFg~>3HEy6Oj&FaKm2txLzSW`~'
    b'OC{I2$j(mPl)NOOT{B_%WVWyK?(?6Lk|xc!$?t7BBuZbk>d~8*hOR~yd)(sX$U(gSAty{HTwjtgoH{;s7nRm9rm86~W;>a2fY;7P``(^YX36-='
    b'pcrb9-tl_8lrBeZvpjjLjQzv^{9#GPVvDKyp;9=0zqq;l(n^(3+i@JSYwTr}<wa#t%fY6-p3)2nMHhV?c3PH^IlqpQ^{%~pX|Xj(FK6nbaS_(6'
    b'a{iUJOB38LFWtIxRv*UBn!_1iqGt4(J9{U0T?k7)>`>_PV~y+__v}NDMimS8&UGCJR8?isMu%0_?bh=#R$<T?lkvO7<*O$4Hsa{fOzn$;)UED)'
    b'G{kwcz}2?0>A=lKZkP`eLgW)GPNzDt&SLU(-rTLP>XtqloQz4aG%z5CWt{)K`9tIo)jD;laX@F-!`f81b^M9}M`KjUgIwJT6=Su=0graM-EsVV'
    b't8Y+p(1s|$*sBfFE*v;od}064=FWKb69$L1H7H@p^5ZUb;m=oX^n2Y-vddal46$^u=W3ccTLN^YW`5Or>LJOAV_q1Q>|y(*^lar|TP~B4f|kt2'
    b'%b)Kv=U^O#UM$Q}Uh44I_Sf3lY`_|UgmL-J#kY#2CXZ2EeDK;#u93n12k(*$^bIv02ZTtFGHyj}lOTWH^qh>aJQ-4km|Jt@$@zyonTH{6vgH03'
    b'Owug243p`kO$9-j$?(~^`##SG8V>+qg=@x@bra(!KX_Dq<84jDwJj%nc3F9QDM+JndtY<0*7Tac;#zG>px^-BXYR=i18QBo=)(GcO06+qhB;6*'
    b'DJovRI-xLOFs3_PQXWY`Ion=nT$u)BSQ2bZ`ti4W89|Qmwj)i<*g%83HuvG2SbbM)i;X<V-Qk%ftw(|apF18MGQk7G7}GYD+!lS9w}wb`;3lz0'
    b'r*3)EG4w%!Aa1angv0_c1SvTpn7YCiAu?X=+!V&u963y;<y?oT34Y$6F*HMlDL)njk}Gy<O-*IW%qhJFNr4EY$T`?j)W#g6<~2)!oMRowyw^`}'
    b'vgU5+w}WvD<<$$T&N{Pv)l_RY?i{WR3l#AiW9(B_x-3^4XCbdPar5)s6+T-G9d;Y-lVyi#EN;!`57xm=*80mYiu6}naX7PW?dd4&mD`%2qKlhi'
    b'u3t=kcCvF4KY7;J((|6lJBE&o8&(wh#&xdk<UYe9PJ4zLPc!r96|~+fp1fiS;<OWFrla-KE`aAm{3E5qv-?LdT<izqCYARjqnwn-vB$b09;~gi'
    b'@78JZdvv1^bEs5tC?a@dupuUacw`*xt-tESabWA<aU9GNDD&?`=)^~2eZ71TL1N8!{Z=#jYHJTe%N^&ppYS%+4eX^Vsm+#B>8#xD#T{xjOnyxq'
    b'DU!hk8((F`6qo5a0Cy#7*4PI0(J;>FrGLm8G&aqgZRBERu}*S;lm~cS9hmMgO2c8T*8$V1oJmAxq!g;4q>6D!Zc1-AY<_)k#afeXw%Lb4l2s#b'
    b'>zV)=S+1K2lawKg>ps^6Do@n2bwn%pxp4NA5iwkjI=SuYpT4!IV5y!&ulSXS%7|Q>tJb=M8MX{f2~4)S>h@NSI#Bg?!*HPV{@Zie8ETSoioMtj'
    b'wiNhKS-xFqT(HjW5e{sIEH|Sz;aPy!%;|${j^jZ7@Ws6eDePPs3)Wz=i%m6WZM|2Hbj)4Fwq}ec(pEVEQ?sr>Sa?X+xCeXv>UsJ3>+fHw?9%zV'
    b'A#_;5*PGGf!}|5_pOQ0}wW<6@A<IG1{-T2^hEJ|<S)Vjv#&|<_rE9%#{mUgw8du8zDN>x2kOFvRTZWagInZ{d#Hmu@Cyt*Lu;P+*rvXGQ`^}<U'
    b'7@8(wNVfUXmSL-?Kayi;l#T&zQR~@R=Id<LxgMi5l`+PZ2d!y-_U7I>BPF*0eVDn?FqmOH!bzPZaexz93%tP`Rg{qgT>}1!)cF$!U~HBI4sh1G'
    b';(Ed21@Bo7OP54W+Z%lDy&z>r+%Szbs)I;r2tR(lqkj0*2@<44OfK<f@2kcbMXS5^;Yx&q?Dwg21|5;q<uEZeV7$IKXAZ8X=D3CWhFwMDx)hdO'
    b'G?+S1(uRXw`Qk8co5ehiq9dk;fw}zUyW|Jy;_}&C4W<MruYR!LmG*{t2PSSFbnHA1vu5^}P*>GqNgO1H9lqI=5@`m8ruebh0Q<;aFwVxnhb>Ec'
    b'OC4y+&7Gq=+v!Ods^V%Zy(RPM*R3P4Nh?2;jE?wtr{mmq_X`_(E3n9IM?-1T@h@M_#(G+vnkLPer?|KAb^Mqtc}Z6TYI47}UOz11w^SiscB&(`'
    b'|M{~-?|`I{Qcp~l;U4$PWfCLDIJ<c1Aujyv?dSW=<YL&X*0AuMhq23VA7#fHdYS6#s^g3`@6v6UAbcq)sZoSdo3-_Tn<5)%n^FTWI<aj2R6BFv'
    b'0fymh79*qKZu|UWrt04PdNBd6b*8Pn{zcXTl|`~T<Vuuuz7w7n6%ipb-=-kCcyqy)6VKdpgFP4nFm7KqJLAOZ+#rV$5-Kyt`}wYC)!djhc9Xoe'
    b's=p1>1HZm~);LeiiJ1Rve`gN<j2D}P`ySU?Zp&7dd;EU&sck_k496cHCo_KNk=uu~-S(}}OIw>UA25WsqPcAQ-rC-hRurx8mgt9ROzRRa;gy9q'
    b'x0>m&jaVe}&B9^L6}x^USLicG$CCW@sp$MZWw$ZFS!ydPQ*yVWy)?tc5X+`sm2ix)-g@o)bbQYmcywLN*E6e@pBUPAW7y-c1UXLf<&ufcQCUjE'
    b'UT<e{&TjYFCgtT~FFjmWlD)JzV@YrhgL`SbD(;FM{u*tkHN;2y;39kccCX`kiSZV*CeOreR6u`tAi@ZDLSjE9tiwaz5<p84nA5co;J)SZy0Tc8'
    b'@~N^iT*+Xiy-FOu0L^+v?e&2s<hs9vP3TQ-P^Yq*H|h*B)rzp0X;1cJPwvy18)whw^d6t;fy8*ZVTM-za~3yVtABg7q;-4Uk%fw85uDk$d9FOR'
    b'xiI;{hZ%D<Etl_}2-x=b4y=l@HMC-k8EM2+k4#N<vY)U!WI4+fH&Q)!a-2udblGE3-kxdwh;l1GmSYfZ97IWc6+7ps_f@t7ii&+1fPuFh-DWJO'
    b'HGwV7mSSMIBy3veyj()2pBzIARS{?_c`#Uhfy|&dbuZ*-dA)jp?+&&8y(d|E_GQROUwroRmX$igzz3`{1UUA!`m>#<^kVG%F2t^rB9uN8i&n<I'
    b'RZ`g)_MEw~=ti$A)^Sg5F^<NoPicON_HNAZ1-1zqvl7zMrViY>fnAuU%<#n-zK3tg?u~K4a}q0)2Zpp=3enQGl;A|uJIlAnU=hZZvSUf=W5~?%'
    b'X1JG~g{{GOX)umtH5<PLbMW9{{b~K9T3gYQ;g&2a3zHTAZFTt*MkuaVb)p5cL%BtszFb>Hsvrjo2n!bu?YnrDl8=E2xijwl^vbq(-vwMrjx;GO'
    b'T2rdc-WaH;q#PVFAFVby7v{fmOF>AVmGLpx(~o9ExcD!<YH6;k#*LV5<JI5yq3^54itV+L6FXjE(q0Tx{h{;@&wF6$3&xmtG4n0y!*}3)IXdDL'
    b'OC5RBf_#)xterExSq#8xZFJI79c3WT9D^wV94Ca+rZ}qWTQ8J9h7uALRHiBFa@3VVxDH%41KWRL@CjGf03WB33mB>vv6r8BY_`(e=ae71!d!uA'
    b'eztJgU1zg{xW}kDvUqP==VS$XH@>4d=N&0mFZrytc5ibSw|dpE(fdM1*)2E}TDxQQjfp$%?a__`tOyN#TvH2YC{^bz9)ZhXOh*|_a%31V*CS@7'
    b'q`p=PQff0WVXovDxjxHe`+K8gQH;{_8et6F9$@_}F>qR{v5C3DcqCV5A@0rqnl^V{>WyE)HV%yIt0yZf<CEGk``joq!`>uQp-gr!>&caH8?$(e'
    b'U9wAACIG+m@x$@W{#Sil)ZEGS!o60wF2j0p`oyyvZvjn*EtDS20cVzeLs8cPlUPiKyF_YI^QH$4kI(b76JkfJ8rqGUWH}y_XTXe*_{COEo<V^F'
    b'*^Idc4M!Kp1X@kBpFRmk1vNSvuNe1s+NtP1Z>kEw233`K-_%giQT5Q9j<fZRD|}O41W8JRBrWZD+1c|yJ{V*@5cgI5cyW}poF_<sGAo=Ruhe^L'
    b'z$QaknO>*M%huUDMRUt%`*AL9(iwB?<gD<(c-h=trhOmmNZpn;Im6Z7NAa$6Q@+}{%=wEfGOdQX_wGn6jh5!vOCWObQFd;6011HrF3o#v(>HM2'
    b'JUh_)3!}Oah5;~%%9Kb=B+2v05x9~RriNqUbW|75(ga4Qt;+ZU{^iQ;A2*r9h#P5ctf|f<J8pU+DMs4`7;bZ7vQ(}a#|G<$*?=X0V~puhU&yI='
    b'YR!~*<-?L^+c;yo<ah1C;u9K@Y?cME1%0Kk>->OW(gAXSqo>3Gy>W&;`Ix#+#1q>Arc{B0@3mxDLRMcAt|3FLm%lC)|3KBw`mMF?$1DERD!V;k'
    b'?$BVT^ht}PnVM8F86_tp-(D;U1qbPwid;sltoAfLBU{DbFoum0$+M=d1}YpRZ2#h7y*e*>GedHWfuR$S(&P?Z5v-twJwN<@L~m^V`ElMHrk4sS'
    b'8O`a-3E#zHso)Gd7DL)jO6AxwnL(BjvJ%KYngKS?W#c68gY}~zD$+KI4+~57fcPn&MsLPg@`&9*j{AA?Zdz<6$-gS2V3_Fv5VejL8+<5>Aof?^'
    b'_JXZhN9Ou_csguR0U9oz8@71J`-HRmxlSQZ#79R#sQ;+rIf@KDDZ>~b;pU>G$(WG{9{3F$Xlja^N{sKT89c?)vv-uE43ixD`3KOH7_+-88uh$('
    b')uswumb%`0-PSi=*VbrHgn<NWVanJK-o|UKfiaE^R+>FCY@qI~F%0KymNjnUXS?i{511f99q@vWDbrU*Zhx&e)`Tfb<+qanlg5ynD^t%*(VXn7'
    b'(W8$7FLOt%7tT>6Sw_6-ogSMhO>W!DlzBi*DHvF!I%V)C!!?`V+^D<)l7iYdCIFqlE)=sFBQyZht`~I}kCfHzA{@%%)=U-PH2T|E@@M_irgJOi'
    b'(DfvTD%*=wE^?fPYuG00Z13NjF?H3=;oF>7^|Nkwau5pEsSJ0}26K*VOj4O?AW33Z=sxQ1i1V7MJ99@*a~!-}3iQ|O2M+q(mDRFc?$#&S0HukW'
    b'Fid~4hZnA5A1kd1z=eaF7%DDB8S)H&LgezT_Ucs)uNo@(W8cV`zQ|(x4wxHVx%Wkj$Lj0L{2r=H_C6NAyvcBPg-flk=1gh(Wz2pd28NjjmU;~v'
    b'<>%QK!(^CU!5H;$e~POlB)k&`vJKRfDTz5pWMZuZoD#+uO39&osQW)f%4s^vn@dY0t5HF-qM9?4!4yZCi7Q8u1hIPQ^2^Mj*Zh->vUJksU;g~+'
    b'F}Aa)dC^f8a~_Abzw{zBhV_;2Yr@6)lH`P8v!Qs4LY108`#12LNUa~PvQ2d-hnIL9+<r=Xkr}b$>Ezi)WfNwNJ)Joi!jp%6bqc<u)@?uiaQ-V1'
    b'RNU11qK)S?YV_`^j;C$wpBv9w*-L5%1^?OcL8s$t51+cXFDO^{!7)EvGjxDXSgglME}ZLVCLzu4r=lg}J8ZN?_(+T;378sSkKbr3Hj^AQ%H+|*'
    b'l$3I`wR1zu>^Iw5GEa?)u6VvSNB-Wy%Dko-#|uQa*Ew?f27lO@adh67h@$K3;#b5BlydQpTHw&gPu~;!SV4!C&EWtxi%LPOgo950*_x0vD7+@{'
    b'b7zgdtUr<KV^;7mG<|`k-Zle_Np1;pQO&z-fI4u+4AqeBG<+HuH!c<jYg}c}fHK5(R{FZ1v^?8qP3ksRhyJgGZ{f{S*Q2ntxK(Ams?j((1CoO<'
    b'gf2tFa48jirasQb<cC~?sAL=ogxZ#FWt06pu1n=+?any)<5hU!dP8EJb^3{~ZocZLZx^f2wK&9mSzR1;?_OKp$pZVVZC~CMUU>TKbXjfU?$E{A'
    b'2ZwCYKK|q%QRU$*rbG!izpoEqj^v)ccdc!}1>)L{Ll*)EXU4BFag{K2+t~N?m}rB*P5p6AYqdjTCawIuVHGBgGsxXfZc?<JrN?0{#ePbLWUnPW'
    b'Fq94!KX|&JzNRtzey#B414qHfFRv1eW+yxv(0cXIsp`*Xb_Gc;TI2S$ec^|BQ_HqJnK{kLoVokf{1MN1t$`8bhU|(-D}5ijHuw?-wZqOfQM`r0'
    b'?fMH!7TR`C>T6q6#;Pt_y&9@na#%yY)Gs-;6!;I+pF|!*a;}3+E#DKX)?R$hV*7JhMkJjCejlijCQmFUhiM0n9cs8Uu)Qg}bKFfr@VP$bO~kIa'
    b'd<$|1nj)H9tlBrh4q#dareH331Epk9kRK)Xf{RT6jGN-6G{A>kG*TFA(9aX`@YK|I*S?&neeg8ptk;IpcJ54_n^R+VUO2G|!l?H$3b&4*S$QRO'
    b'vwt<=mNI$anf-2BiaG+KMEGX&z^1GlVNXnPz+rqN=D%4`#!uVYknIi1JWWgo4ZgB)K!uXbty%U;ZtBwqrf)Ox&iTjNVf08fHDKzc%1AtA8mcv~'
    b'Oko!rAeRKNqd@R_*2!mE-`vf5XaT<#O(~9l7I$?@;l25VPvNk%f<AAGRu?}?+MDNi|E1TXGyNTHLv%(jTgXqyIvBrgg!`(&^OX81ahO1PDoJ|f'
    b'1=;O2)t`mWMAOsLn(K%`8kW}}Tmp}T`*yCm3d0imnVeZJ`XU+>zwlMyT1}>ltg)LE-av>>wN$J>v=wNC9Ft=iDSuzA3I~pE+|;>x!q}CQ_PYl6'
    b'pE2A%@O<67@&buB5b{gS{rvK_f3OB_(e2MhibB*GCK66A%mGT6*SYri-7bD!$<ck$K~emTW8T^^-}xzDL1U<d1S^<4u3Y+brAY<gURwQ)l(&nI'
    b'f7utCW8QG@<er8wqW6OFd)1>waM`61UPNl%@#&X#%)1Z!A6|4XbKjnDxo@q_ub;OxFDbZfyfAbcHel`k>i2a^E8~uJw)ahQ5j3{Vm<x7IDR;Y~'
    b'?VTqO`9<lf8C{kiTi}^A%`;+wG_b@b<4WmZz+>K-o!{!Wj5xyaZa3kmA#bUtiO=tZXP(LZz?)rV(_HfT+F_fv*caiaI`+Vn=;}Q&>+cocUzMY`'
    b'y8U6lx*<+2`+fVHjQj@c*Kf;Qs2;Yd(NWa{V}d$w*16XepOV^-+<#a4IopM3Z<}%4`ommU4{ft8Abd{5j@o=R=VqITzc%IdQ|EOCBRy1u6#Gl^'
    b'`JDsWD>EaL#y#YvPc;B5+yKx){tRfS@`s-|Xf?tA;pyyPFZk-{&=_s|Z7S0HpIy*D&RU=SAi48G)?woEO_89A_vX2`K`XCgzJlz65aGa63zg>)'
    b'!m)=Y7%n<fG-j$ZFE(w1XmiBYISUkK&s5g>`hg&7Yff1m%sRRCX)nx!kLh6R5p#)+y0q$SM&Ty^*Ll+pO2C(Qw!4mi{&AD1aECyF)XmN7`@Stt'
    b'iYxJaN<gW(RsGku@1J0+#)IXsn#ixpuN-ryA6Q;gUo(%lt-PUQq}lMAm;A^=y@j)bLd%5v^e$g=UmtsO-yz?LAsGjfE>1tU$TZGa-zE&#A6ecc'
    b'5`L?G_K|>Zp!-*g)LuydsK$`o90rWG#}{3l!CNc%{LiT7(J=4zt}Rh8<no{k3r4}l^{W@1(kIRngH~;of;^Qtn<Crk3Q_%JUzgRtUiW^{;uDY7'
    b'F;rD<F8gqHQd3yU7tw^PT2KUM73vFjzuhXjzVix%S<M$y?(N?(^n4n;*><NS;QAGl;{JgGD^rxtu%-S|;)(j35WYyn_MFt9a@Njf1I9S#MTy~W'
    b'CKZpK8TDjT1aHT_$)0urc6&U0w&hM#<m?}`!^%I2*akm;ICpvV_Isx$w<Kj2x9<<00XrKcT?`6GogJ{>v-Wx$vF)r`*grcL1z)pR>zMVj)&PXh'
    b'NOHD(qz67+Z3?MqzInf4`PZlS13v;r<U?P8=Pe!gsQALVJ&U#s8aF`n`ti`3bA02>=t?tJ*fKPAhZTe#`^H{1m3j%~I>&~>rupaWrG+&RRyCpU'
    b'qZ6=&xD}*6YsIyqnbq^ZR@cP5TuO?r8m^XyB+Z-_d`QX>-b-4wG<JWWy)7GfhRwbQHOEezAGz-U$wyW-L)cJ%gARv!R?Le(P!i?zn3eY^ak$f)'
    b'%}0%L&n#O%Pd9CXb^G)be}50I<C0Aq2^dsn2{BL1#@>|=t%%}uLIm$r!0NRd&b(h*xnO7ZtF(O@kT1yp98=x@en@%B>3S$iza2FLc8s55d@e5T'
    b'O8ZyKlYPuqWlRpW!Cp6sU~Bu+CMrG7%~dj+AI_RS-|pP%ary_mgOlBcJB%1$73X(2V`$>i)@h6S2WvR`4j2;K(m2>ZL39n?trP4$oYs_DG2`Qc'
    b'hS`hz@#{r$)`Rwrl9^gz8oO1LJ7dS2LEKrke#5+1gcAuGNfU-^+&)pKKdnJTz!u(<k9Xm2xGZJytmoVC=ndm{$K1ds#%?{j2oNJr9PqM*3suyI'
    b't7*ax&Xh@eUigHDBrB>zs60e>39QJ83gDCq30NY!2XjuBdMp{Aer!w0!u1<g?Vh_8R-85$j#wu{%75XCQlFre{<C>G%J&ATXmLj;2?<}h@EHx~'
    b'HW>ACK`Hc`n=3D(@vnu2mwDe<yDSF9nT8CJy#3Bh6An+4(i(bL-#ZMpsQb=2oW0ocF(Di!B2qw}s1rUB>~|kD+BB>raMjAEF=r>h3AOL;F24?d'
    b'w%Pn0Ef9_i$>@Oh36Pm|<6MgnI<Co#f-t2~O16spY=^M?2{rE`NUVjOMBAI3hO147KRZm_Vj9w0S3$}qonxq{$QiT$;FIldV-w65Ei4&b|LyUG'
    b'YyR$RLx%3P$m?w|`aoLZfwxZ#Exl(vHE4xC+Udhj!BOYTB<q{VF9_<WP^pG{o!?qNl^0Au6gYYC`cQX;e9l}~CbWrR3;?*g(gZgM^#}HaZgZ7w'
    b'q9+qX-;*%Uv|I!mKEwFvoS9?YHw1GQ^mfPLifh>H0LYcHaa-yS3B{}a{YgTP(90ZYr!9nODzo=M=<F_^@~J}zYXrpw$hy`cB0347<J$NLO}BB5'
    b'y~e`zeTH6jw;UTV9(uX#_Iq~wZrhAWYXV{n&1NaA=pz*fRR;!gD7jKcmV8}Sd&D#dr4wa6jPuAN*m1>t2=5tB3;tXSVV&^lr!IF#@>9$?)8o!='
    b'9?~z~f7bc~)}85VJDP@2a#n{v*}!CKvm^OO&G}qFKp=#(+{dLsSX4Szwt<|cj<&Lo-JX*|6c#7?B!XKO8yZP2vb7!N*$d#BOklroLGpH`Ne+6W'
    b'R0s5h^DX5jTgtPI<Rc(-Q}ThF;8>$DZ751mf$;v`IaTEFmvq8cUedk$gzD%<%^qx_&q&i|0C~x2V;3im+om5rJIEs4itt{SASXfLdEAx!ItI3('
    b'eAT$}gUJ2+AS|8Pln>#TcOlMI2+#K7&%e5QIt|@&&}8q#oTP1PD_vD4Pk$|`s<XOGjoBZtz;<__Hy^+(^noAM6(v6@FTU3FydysS!gBv~9m%K}'
    b'fn!^0QJ6iO!2k>n=HjHm!jWGZ#m{c<GYOz{@FX`dN32juswYT3@`^|w08M#u`Pa4Q7^)JOr3x*0>0Z0clpy6hx)$|k0eZ?rIaQGK({>Cd;~?h;'
    b'#E<;cjW0jk6GHHB*W}%&TK53!S$-<XY{M=gT%ONVMS4j3Vk%kA45Z{6+9U9q7w(UGB=LL4zR2i(Kw8t&Q!&QZOPa;POt(8Jsj$J^qv^ddt7+@a'
    b'y?~=whru}i00pgMs<bwS!MXR^O$LC$VnCPff`OFuipipXag0Hy6sX<Wl00J0iX&je_m8rE8iy8s&%64ze|47}YB6vZcaiO=Y4Z(~Mo5SE(ZijU'
    b'LqiJ}%SzWR-cXzUaI5@+&@$aIWJ@2K<;2d)tI+xq`ZBg##X<GA<)|-hi#K=rS#aw)T;5Todu)ATH05&4uBtOeSOQ7z5SN)!>&ea^Wc1^5FiEdb'
    b'JB%l)aFZwbNXuhD(qNV+cfvfYRb1==4QI)EQ4r94`O!^-1r)`ufx+K^9uDm3;bk%8-`&+@Bi@)INXDTmJRr!L$+AabfAT1Kepks5aDJJElEwIb'
    b'*VI|TRo~!Fu%T0Ew~_3fo_M0D(fzKFYyXkTh<_Pd0JfT5zc6EuoMPg!h-K@J?Mh42^9r<|etIpZ|FV|W0S@XiP9f`hZHQVtwPT-r(jY@uRVQIg'
    b'>?OdE1vVvudF;6pJrtAD^`%+fniRN|9E3RLO4Sj;z^uge8psQI4E3XzaX%@*=-pk};OF86zAHK^l?%qLd<}O@)9_fE(BG|>zSq8x0di{%HwWpd'
    b';eaU<vL}3so2#B0P*Rj2;STaOG9+FxZ^>q1sCb3HuJiW{$zR{Jof+!c-ZHDdTL{LW=Xj!sWd?w$WS2X0W~+RU@4xcL&`?s<S;S?jdZOoToVwF#'
    b'>9EmHGG@A~+iK3cG=1_x&oz$~UQ||pxo)=p`h%3Mbg36)9?@+><-)siakzk*A0|e$9Q>P~@WVSrUw4!xxNkrBB6a@DrxoLZlV?aR-SXUcdUy`p'
    b'uzQ-zKGC3Kv&SZQG<>PKlf&+lBLOsKeCVu6?g)M!s&&#x)?z9Jr|9+B>kDs`eavby+!curNCa#k>yfb*l`)d<D)J#p$H4>?cB7<BQmnBd7sQhM'
    b'IK8TSRFI;s;sZ@>W3OE4EF{9iO&hLd<0H({mz-Mo+}R2*-yLPnkhk)XcRO!0Ts~y1m0F(xYz+lW(LaU|%&)P12&`}o3mt4B4G^aTECkzO)v)t|'
    b'H)m?Fb)lHre0499a2u^$*<tbBBY&4q;UNwWh#|2v+Kd4QF&I<_r(08jV>aPi7MTt;(hoXendPuede~A~g`uNdB7(-&wv@mokktgU>ZL=Lxzi-E'
    b'=7Tkz<%C|mj7uFoXJJb|z(Ns?P^n$I!)$t9gmX#LiN-}63WVnIw~6bWH?(&gT-dxVRC>H4ugU+*z>Th&?Q@gNR;C72O?+4oAyI!@!O~me^|Qv('
    b'StaM!<mF&9bc6j^SlnRn_3<5%!>#QuX#%IcQy6{Z6=Z<9-P}k;279IwTiZ|)C~*U?4U{vJCb!y====eW1C;F4EwtG(3%EF!ssK;doWVi+!&*4K'
    b'KBKTywBd11bNhu)dI}j?C*p4oQ2z9`)Nr>a<E+vQwbJr+iCdI+E*%NLNmJ$`_w7w3?{~j-mFqJR0DmVV?1#ECnBe+3xJvN4_@m(I$HJ9+Gbb7w'
    b'<DIblL->{`wP@Bsa!vJ1_o%c+{w;m<8AyTOTepv4VRbO@mxxCt=k&#?hPt)$oF!A7BDEZxq9P-E-M_4@(szqu@S;5)HZ?6Zf`C&HmI+v6yrcn@'
    b'vM8eS<-*>$DOU;52i$JRV1LhCRHBAyHe|3cRq9@fIud`<$9Fz#B`ygplxKCW-Dh>WrE#o%?7<c59u%5>IU^E9rTE`o|Dcb8Pu#*)(I0tp516m2'
    b'o?~Wm)0SV?ApF*Dd3N*geZwWTn>b_nC*F6|Ju4CIfsw86e1;!016n3=Gsk}%$9nE?Xv7}Se>7N@BELqFqqY1XMqa^gl9P=Zu7zv9*Jt^2a7SmH'
    b'CZO8NMt&;qZ1f$%C+Sn>JKh2<`{WggtFLSz`M-0ENqJ(G<<7C=MmDVokK~TH?ryzl)j;V1S+J?_h^Ws2l~Xd>Lrv9K8pvHpl?u?%tY~TOENeLQ'
    b'UetL+WBsR%9jCPVZxFnyyAhj|`Jr*3GA4c4@+8YY$}4oN-uN(TLan$Sj|oA)%`JJFYg8rhG3q4o81~Fzgo6a#{X<5M+GwWUp|JIe<0O~$i>>>O'
    b'U#^qysvy5`X>Q%eCve?A_uoUotnH_g=jNyY7M^e=@j6$ZF?uPNfhL-{s!(r$G%mZF4pful;LZs`u7!;^`6<AbMd`AXupii!;@I=;lk<09scrWz'
    b'jfQvH?!0_BZCuo-(1g7LNZem_^Xyx!V(%2Ep;_SsjJ5Soxf~*;u&x<-%w4EYf46zl7{M(aV|)-RXG-(!^RHi>ZERWgHU^g6@eDTalhXgnn#;X&'
    b'9~FDpa{({CD%v_|kZO41S$#=hX)tJ|{MxZ1(f;!Gj?2ku%!F7{SaOi$qNG=dpAjave=}%`|Gbz8$U6cHdE5P*?!KF|@zCNMC46|()N07l>x;ZR'
    b'XUDHFYIreptDQn|AaiiQJW;2p_SoG;=N`x}OuaL3swW%8Kg?!5c~i>Y33s*B@sGwDz(&5$vH?lY6E1&=A3_T5%_SZ>D<!Ak4rBMm=*)>5=R|Vn'
    b'GP>ADAK2PzR{HA88X1p(@N_9lw<PJV%?NE#A&E!sY)hRJk^g?Rx>-@_ouMA**3S3VUw@FOnCZFDW5R@9L5F!E8>2Ugh|IiwpLjgcZc?x=y!o)W'
    b'ty6KV?)WwPAMJhY7yw(-GFiRcbL2I)YK6(WI+!bH0!g;^XltAPP;jGFkd{9>eRsivokMZ_z*4*`M;)fM;`2WD_@i6PtLC{Ez&RZUFJHPow9s?@'
    b'>SdRX!H|02FAtME`%X<beG=YI+i$77@13ejFJlx;&3{o=2haaM&YlDws_*;z-pm-rE<0rnr9xyY6_r*?6iG-*B1wyq7O7BCLUt`EX;E5Gsc(xY'
    b'?Lv!eWzW8w<=y{#Z&apl-*4aF|9(Er^qx28oqO-O=bm%!S%NluPq$ghpq+ov+;XPtWZyf^VUsBM0dqgJ?e3EJGuy8Xm-oO`fv@C3w`Bx5iz!|~'
    b'D>G(~wWa|L6gW@BhS;z_@7@4W%O&9bm6ZM^EdWuNfC%ACl45eTpsMnH&yK41Z!Bt;T<@zrq+YON&YmTvcit|CwN4REo_p@C4%d9EKI2`hhOOS_'
    b';Z~sOe-~r3IrUebtuM+>Gny|V9Dbp>ry-BXyINYFM$|Gcy?n|Y*N$%tet>XIX86K1&Rf1rwKMP1s;cY^0RJ;T3kKaD8|1*@vhv1`L?34R>Rkc0'
    b'({%%77}`X3LkXZPuu-tU-!I)rZSVVeS1vZ}I2kT_R#78k-pqZ^*>GHxkjR}QQu4lQA=FX9>U>!>9G2qXs^rDhCeNPUoz()9>l<(_*Ezl`gQ}!<'
    b'^-y!gQ@AI0Z}K)DcZ&t4?w*@#o-d9-^loJ?7$doDc%Zqn`_{d&pPicqzHVBwe^d81jes>T!5CqHEVsU&v8iz9>)>~qm$z`v_JybCy*1AoSNJvw'
    b'Cl6(>ZPpk5!hB_gboC`6hoZ!HbEs8t%Xn)x8^f4A?P>7tvpZNJJLmYkyKXnj?Ab?dR}8%@?S#YFtA_>Yv?`&$*u#e)oIZQm`IDKQQK-<E1>-PG'
    b'3*-w{)GE+61`_E8zI9fRfz`FWTR!!FS~xazYKbU46xb=R3Wz^^MQu-M*tMWE-FtJoVn29D+aKI9*X>Ix+r&X@(=nSBN)!39r*d|)<**JXWDCTx'
    b'`UwBpp||JCvv;3*&VKBK2ltf2eykCT8d@IV#~S?F0b%Bcr_8de*=}_46#>PNxh?<&yIZ2i3RZHkUf5S!+}hXm1%4>5u|M|h^t3Z;a<AQ&-!RW!'
    b'evFH~SB$^O0ZUZZ*je$LxnqFM=J9j*6_f<9I@Dnt=DgcsizkK!aVkZ6dulFyY;V32P}JXi^Y|Wi-;lq;llzRFN{>o<Tbr;++8}1HSL!4e$>i(T'
    b'hWp33sK}k%FhhG`Gpn}?R@J}$;6Y>*F3rB2we-dEHpghNB6Oq9y2G;5Eb|PL1>n{cD^-`SX;jl4euX^{j*)Yi+v1@%VcaYy2q}_#9AW($=Vy!A'
    b'L^%U?QPV~EA~h@WS@qq@16dEt-lQLbpGvQspVNKKlTTsqrJ+7Z4}ZBgLd%_|FbCbTkVq9Nin2Hwd=nNBxz4+X>qipdU_;J9*ucQ@nF_Wiz3wiS'
    b'6_(i{bKFZyuVMX6{|O30=E#J3>ma<pEB8FyI)xG7%EqMh;@A-NP^v0{oMsNRiVmywT(c`mcByaUyMZr*ms9F$d=k+)-9=v@)JFnRvBvU%5-Mf0'
    b'1BO}9#~1f=5{zb<68Z4^dmx!EWEdy-zpxtiU@QA;*S&q&VW#FNsxi%+YA<t7Qewdv)lIj>W0*D;`iGp7nB{XmyX?u+&oi(O&~kNJbqBkeyrlC5'
    b'bliiAUacGEK<ea>uk5gLJ(<bUQ$v~1jG^FA&rV&b=QY?zxcGeOCrbjsAr2=dvSFz9Ti({mlbjM1_UnrQ2167wrs*wJo-2ipJ8A(TSPsmg@kud3'
    b'K4%CK=}^d_?uco@Ae_Pe1YzUu+L$Q^8d@!8%$`0Cs>Q`I7I7R5`OpjQ#Sqej513&X`^;@cdCB<@>W$H)KupE{-XW}q$nX2Im<*-GAd8*T!I&|3'
    b'w-#!4TEudtz3_0<nDMh_S;q=aSUw&?QAA2?@ob=N4Y9>9p;v1=c0bWsb*8L*2td`0{IFI0a^wA>-5L~^kjaQ`M1tJ{Cs(VQ(Ig<IGusE?^41Qp'
    b'mdGQ^Y-$^o{0M^>xRjmXu*lS3%yOTpEdy#stXi0YE!d6#1uAJ8Izd>njP{_wn-2$#2JOZB{Cv&?GLQaX&nVLn#>7UF+7Ck$`Q=tR%2v_HxFe!g'
    b'z{h(km~;fA(6pkAXF%Kj!OBl?|J;l%zH8Jk10&HXC`5vD5C(dIkS}pS(^2tY2p25Ul}E%O6q<*l|4i~VO4Q`2c?020_p#MtC)9lNmun*`TE?3+'
    b'Caa6gQLu{{bIb%Xv>M!DZuHH=ZlNAw{yTTh6@-U_W1UUmp349<=-_CIfpdhhYsPW}dA1zFt#jV3hcI;Mg-gtCyhp>`e=B`~_h}iQnTflvo14<M'
    b'8C$P9%AA;P7Ns;tT-}0IQ`av6QpUKwED%)!^8qTMOl54^DuzpLv-uT7slcXsn$Qw^JuQEJG#}{Eq{;pC%)*T~ZgrC75N&zFT1{km#aadL(N_b1'
    b'_WUXFXv$n>I!XQFg_Hhqst8a~q#KD`J|MSSa5l1BK}}Pd>K8D}bgqIjs<(0p0CQz$J1TQyq7Xp%xkURXh7pR}&J!ca2S`Ej>MzoE{iKnfkj<y)'
    b'k7#|q%Sv%bbXt@ZtPv%O;G(D^E*eVbr1F^}HcE710u%*7BoJXazL^q21QGB9_w_^#Sb5U;MSf67?f-i$H41vM_qe(bz`G(E5kX1lZwMWUO2Z#R'
    b'MY)w-MS)EOuICG&2!(Jt0JA2LB?!fSRr3y=S{f=dk6CH&FYmKC#ldl#o{$$hVQ2P1n>Uk^rYO(7ky#N1Vt|-)`siN?|KcGastradkY#Ou92R(*'
    b'-81!>dP8G;Pt}HPOH04L*Fs%oE>$<Yc8FcN?L=59a@(CQ?jKbgYQO5Jsp|}WS?h7(TNST~dS9ES1_Z>3Xo+882Dl$`of8hs5BPcPBSK-NbP0RT'
    b'3nhS3N316lK$$X<TY~VaqJf1{Ke7J1-2y8tZ?cF-j)%vm#ZA=%$h-r@B$SGd3j<^bBKKz<5e$9-K2)0=l5uP6g#Q!>Tvk}B3Z^1pI0xk$$*YS?'
    b'PV03?V!%hV@lPKaMAq7oXlCDCIL0c!#gYp%yd})<pwIO)ej9^j&(E0bd|R)>GIuLQUMj0~da=QE=O@Ve710ZTnkBvtzhtz;s>Ort4`RU@xgRr`'
    b'LgH;WLj4HXZ$A13?VLaK3V<({`=5t46@S=ww~J|$?ru}leJoN&An$Q>%jfb1u`$72ZYqfDvetU+lF8blBBxzcBx2?L_-ir9!OJTDY&Ejmw{)^g'
    b'0-!lM9ScL~{1k>CmF5Ec4H0Psmo<qYBYX}8H0(sR@mUZRMk&-QUivyH|2PW&7=(vThmxv#x1O~+nU<H5pg&ojnnFg{2X8if#7DCPge?__@FUsV'
    b'JSa3#AW1GdLCfb-0`AiI1d~zVqQAos9({EbpEU&b84Js)NRQB3&IQ6%SO+C-WfVH)?ga$Vpi@SsaH;<HVygetYM{$8>Cdj|=exX97n&<v*l4j('
    b'k|Ut+rLr+X+tPIVYQR8k>SYwxNhQ>UG{jTmfz{P}3yy)=-xCHqa>3KTyMI}5{Xs{_YiG$HCKG_}V%Sx7`D<li53A>`mPto%M*CQY8Bbp%w@nZB'
    b'sC{o-D?6Ld(J{ERt$*{%Gdp7vmFNg{f8J5=pmZO@e~Q58WUUKx+9*DK@0Z2y@_;f4Ac7!*VGK}d6qO+q=H)Uthn%iJM&2V}-*qK?{3iT_#yR%o'
    b')utHjjP#3rXDKKj8ha2i0eaTf?r{u>$qQ*SC*r+V;+uVTyRf*7%QR(iI#tNL>aCOzGDe;71*h@<ta1CJp+v->_rZj1kd++mF`au9f`CH8&t)$<'
    b'p22;TnkY+0_^DHf3U!Dnu#rZ@>HKu?&n-2-c&foH!>pw9x3e3Mh3F`R7`X;WGu|WmbhnxnZu^X~#u@T~2oLpit35brVz6m`!h#SE%!!gF%TWV<'
    b'VYGBEiOP>XsFH`A>xO@yZDdq~Wi{;L`hA=aox|9RBSvNHqD-dA)tBl0-_Ac=6|p9wz_!rlvRL4U4;OC+c<I^)N2*HDj>I=VQ88YNAacJ2SsS-M'
    b'XYTB&GhLo+vR^|TyLP(1IIuSmoghL33|tTZi1S2khK#Tz!bg-W=M$0AQb$n%$~0t*5CFqh2m9w=LE=-&E8n%Gsv7K0aGin(?{^L@-)E&{eOySL'
    b'Mr2r+@WD?)U%)O$VJ6{;{UsIEkw&&tMhfo!ol)S@Gy6#9;Xnx4_YLiJ!5u|+1YJ`7HFOrgt}sKAYX$|F<y6E#iu6uIX~+^4OJ`*Kza~{4tSb9#'
    b'mNp^qUTpCBhtof8cGES?dF#4!(mwWtjeDG(hW8#{V6`YUY_FSzL8j=c%B>j_`1N-tFgUOaTbpa!&SbtxG8c-auOqFEkDn3&aO%2T=Ae!y3vz9I'
    b'+_Qppz6g<><KOaD;OYWaUb-Jvv0pVrY9^Hq^!v_~e1=t4VC`Em*qGI?qH^hjD|{3DYDQH4POET12m0cTu_q7iu#d9Br7QgHQon*kHXpxNAOFqX'
    b'<`y<kCaF!Uk+c?<O}pZyF3UIO1Ro($m`a@M71kDzp%DItQ~`jb&Gn0vq@g4Bf2_F@)4b#}2(ecm-KVV$Da_FoV9Yzz;8H$yg&yB(0}p^RW1nji'
    b'PWTILm880e;=E^p=>7cFV-Oyy24vR}GVRt-Q^!IU3wz(;y?a9N!xOfEVOo30@f?s+-x5kgXbLfwVsN#qB@hq-BC^Er`Oh`jv;0TCae?1$Baepq'
    b'lHL9Hoho}%e$CNSdwtOgOKrtom#7<KRa2hayfIT;C0n9V*SAB>%GxmK@d`Ol)zGZ_=VL`2lEcl%5=W^Nboc_NXUZ#02R3ZJJwZFbd?A9OK)#k('
    b'o{~V2c)bq(kM;fa<X2%dBK{j}MmG$D-+Wu&bNX8^!`x64_AvWEiLn<3U$7(6CqWpF&2@`@jYg!F4!W%6TyoutER(b~o_g=g!jI<ymM<327i92L'
    b'vbZcBnTP+=Mb0KX%-L75?vvNe2I%xqr?PtuCBpJ<ace`fJ}tj;t$)fY;94Vop!9&0>*CE;%KWl4gE3;W58jG&Ebv;qZN~Cx0)Vk#1iSC&SRY%y'
    b'T-;e+&^dHv_~rwx^)(01giW(eEx!G!M<_I{c#|@pl&2Zex4eF(kiVpqp@Q&u1WCKK&dAyX)fJZ_BwWD}=@6H>&Uf?-4zlhMX;V91tW`MEoM+<d'
    b'8v*;1o?66C-ZUN+1U?j8WqY~v5rtT^B!j(N9GqduJp!ftLmBqYD?_Ja-yHFNoO5~5NYUo)$LrUHK&VL9u^JZ}Rzvbu^~n-}@AqzZNDxHMNABM('
    b'xZTQ0MCEFlW1$)~`uggtKyLNqvE=$d>KbaxkKCR3p3~OQ6cQGiUbaD2f@0fwA#sa@mzcgFzPr;FNdUN0%b9qbO4eQ2FfP=UIHC9(H~w*h39*v%'
    b'Uj}hCk=fsOYgR`aJIdiwZf*I;wzr#>3=CWz@{YD~T*Tbj-8J#pwyLeKh1Oh@@e@6i8_4>+YxN?5`NDuf6~uYpM$HlW!qGT%Jg(tX;pU26xn;fE'
    b'oo(Yf`oJRk*em-#w;jm#i@#mF)e5y*C4>bHm;0*3JB%Ua62%R<ANJcJ^uUS4d~78(2eqFhOSCs@uiThj9DM3x#S<*TM~n0P>9n}Lf_WhW7vg6g'
    b'e?7Hr$($JpoY>vo&if|a^+9d<1jKIAMXM^V?T?a(_mE3c23i6rw-)-#b{4$TUpUC>fV~@oL)jgj3X{aWU~f^Gs+UT}^|aNf!kO@~xEjuqP1>%3'
    b'jz_ft_0@U~$3+zYt2-J$u=<59#_s6L2q-x5_Fi1kkoj0cHml23#RFm+gPUg^?t$!cW$tr38WNu-)fOyOY$%NARGGGoo+Ox2^f>vp_tP&%7Tc$}'
    b'JBFt^qXqqv)CLOwqo!JR;J26Mr?XiD-3Mg1@7k_qCle8R(`0Ahk$sd|xTrr)132E^o{t!)(nc~A^=?l+yXq%?)4}&tIX_S>ZtfgveLtAkUHY7*'
    b's<Q;X>`Sv$^?!J|sZVy?U&Ac}O+q#|E7*JT4mZs;oSU|7(0;00{7iwD4-ULtmB4D*S|XutFkWmT(3(sp9bLEW-t!&z4<7P4`D{pc$L83+e#J=3'
    b'XxGX|?BlyX4ds0tn51Q)wV@(}Q)W2z$ez`GI5$G)PySrdTD@Qchb`iR%bW5b@cW7u{669FQJLNQN;dWFTvVH3ue$>F3}hK=xTiIy4?Rm=2`g?4'
    b'L^?LDtJvmz=TYFL>cOu)y2stCH0S3>zUjS~-&U#Kl*3RDN(mV&sXQGZ*ZGxIPP}gIc+3gnyeffkL(+~8Hn#KJmeX(#t1A0;0xX98!IQ0n;+t-9'
    b'2Isisk8@6;O>wa|r?Gl44uf8L$6XvH7PrBuspk5lCvOkPxN>Z5`i!xS1F^2vFqe7!hBaIgn?EE)<dLj?AL#t3FB_)io|v%|>vP+?EV?%;*zj!b'
    b'?XvnOuO41FPn|R2b@3}{N_7-In7(Qh6(lvinSJzy%Bj=W9(LF)7p`i&et2P=>gU%F`fP7A6E3W<kX+@K5q0fTOrd{*w>G~F-~0(kW_d?-fxMQe'
    b'gC8;JhGcdENnB4qOyYQQ=lxY{Uf+uw^a}44Q@jKVie}5mcAdMH(Kgk;yKiV<@{6Ddw`%9d&DQ6euYV}@SX8!ngV~o}R_bn(;>w(4#P31-c_FHY'
    b'3qb6IoK9z6Eh#(y{G0KMznF=y_Q7Yv2A91X^RF^{_k@tvrajM|r?1_LwA@^Fs`MP>7_Hr=C?W8$xSM@Ey1zS{wdp_=<|4vC#(5B~EqfKgEh?eC'
    b'CoMR1&pD~!%ns>*bHSI?+g|j0+KA+ioqE7-$Q81gH|p2-HnBV$c1<qHf>_q2>d<s-{QMVpYFjx2oh^@EW_7(|J~XS3*|bDLz!y!(jOs}*2T#+6'
    b'qF+VBf!>|<mT!i>u&dV-857@ixM(+i&Kv4Dck4;h)0;K76MWWKOgAshd3qyH;>PW{fzrs^eRe_!>P2#MUm;rufUkaI1xCi@fYpZ&Nm9&wR)su*'
    b'S~bx=T93S>b<Umf>Bng*fBcs4<DbQh)@}5RhH%+|MSHQK`HMe3so_A_H-LR4jC^mhPg@kS=j|>nLW0BY_P%c(PI{lz+|nVx#_;|Nrr*UysWl~7'
    b'&%!V`oc7uK)THnO+DusemFB)QLWrSlgHSrRUTdGxp^xTNPdAi8R+}k_Nr8p<3||UE5OE}Kv+i?$x5aO=bZ4z`SSK<6+s2`7kGhVmEj;Z62P)c2'
    b'!}>FN!xE+(&Poa8<VKnA-sZc=BVpU~R?f%VimO4<$(fHLm9FUL3P$B8MC{GTj6WH2q5JaE5cr98(A^#GG{Y(*w-OG7oWy+)_K1OFk*qcd2P(I{'
    b'?7A|Q@#IA>QRJX)h}DMSJ?(mJ+&18H+`ytd@RsEm>!6I7<PC>ESmc~pzUaBEw-kI<vtr(6)7%#h4UqMrDL1;efn{Xoubp(h8;htp!A$PobM*7W'
    b'%pw;1Q$ue5i^0b|2V(xZA-`A$7=?LxNldU>wlilPY_C3kqysLQUyzh{g$-fTi)~RbFCX=ZZLaFQnH|8AIB_D|S*0ie>ni=Luah~HX~%*UwXduz'
    b'+YY=C1dlwQ+|^XmI3bd~9!MN84O5s$l@2^C0q3v#QmsW1Sp2no086cio{X{Caw5kxES_>W9(uF&yWVL{%PQ*miVbx4bu;@1had+VPD^jk4HLVj'
    b'Wzikfhy>;Cb3C&SHhuAW*pIozw8PR6_S50vY%Pb2r-Z=CqLY^j?$lhFvoY6twQTX3>Yk45uKuR}giHu8?kZP)k^`1f@||uM(Lt#B>ZMQY)}@&8'
    b'iv+B@<_tK&y@9S$8=Pe0(^_GAwf{`)k%!~tl_zuhh87MaJshrFaqU?_X-9V-YpAZdJGTx?6AAT9v{O%UD-SX<Rmn`$g)5TRF%$+pfVC079wc&|'
    b'j>~~992qH}EuZrsC#QeUn=h@pGKCpUeUR1ig)@K+aUg4$)iIFw^lrf|l?O~G|1(pzW$OT6#M-!5*q4C_h9ACw!6efuD5Ab>ZyjV#i3wW|6Am^F'
    b'^gP3dh6O3oG$6olr2$;2W5ev{!ii2^Q>hpN#5MDG<0u3$4ies&1WVoN0HI}|OFO4~272e(>lO&RTl=~BV~5!o8xm<QhhQ)4e=jVuMBXV;3rvwx'
    b'v<kO^O76}KR80^V>O#mj&v+w1CD1ev2xlyu^BS&*zFydeOLc98S97mqJXorcvTh%kK+oI0z673m72m!A0yJRJ(OCTNZ3SPvSwvwF$$gEdAj~{}'
    b'dVP74q41siWz7(FbqukHQ!^%~f4CPG)jh##nrjN$;-*JMTWHO5vq2W_ixbd;L8%)~jGsc`Up)^(v$zS4LkKFzmzIaI{1pZBvBo`T|0?W#3)#Ir'
    b'O}!Y#!IDD^)xg9F@(A6_+Ma(LoN<y6*jFpcL1?@HD3fD@xcTpZOvTXU-f(!Y)7`xCR}eP#_6<S~Y`}+w{oo@OF(<=G)z?~7#>rbl-R=}Fq8?JV'
    b'<pYvbUj<`+31~KR0gxA&KoJpua4dR22_RC!8@E9itfMRlvDxUOt5tP)_rFvV2QbDnoHb@5%WzpqfVy+4)3)F!2`zp;w@vzU09+v<3Is`;w+x{b'
    b'5xF?I(+4(~K}hpRJqDq$Le`<@FCc7b82G3B?P9X)<X5*(()QlJZVNa7Mb=M5DRKhiDB~g2nWoKv6XdO@FFOL+vmQI2gIK`YdvD&9!tVC&u1?5g'
    b'vas0M(T2j;<0jgk*E~&ef*U6~O_(}f;Shoh!Ffqw5u$k7J#S+V%o!|99$@dbsjBYk>xQfj7G$w8qP%P|>*hpYfvB=dfe@KY5v5YE5}997Zn&-Q'
    b'WPq5DrHSG<a82o5Bat_ZYf_m#Q&q{T$NejF#D|vGl@?y*l?Z?N>z~gGo`kFlP^X|WAy2}SDToT7?86m{`qOd(I$*w%G+|>{XyZXqq#)DigmHGJ'
    b'*zIELUHpj8N|dbYG-8FIRKqZt>9`~gU-G=a`xopA|3~bY7yB)Pb_2;y80-uL=?2`GNy6kmx-}f)D$QJHzM=s{8vn2Qs0V&gg+D{gg-GAd=?5y`'
    b'Q)HsuEj-V}MI+Q7&V69VGhrgr5<>mep^<DGt^|CgONDH$buwk32<`n>P0cC0fH|PZfTx>*lz_lwe8xp6y*mQ<goR0S-b2_B2_%3%{K7LJQM_<r'
    b'2G7->T|E<m(h?6vF^t9!4qlKOyYAhw2!2TkzNZSIiObDa1k0<UgxY9u%6_>5qQWH{V{of|>9l2I#l;2wQA5v%k9~zz0Xn2EI2~7$2+txR(8R6V'
    b'Mh*|oKODA>)=zr>R(*{}AMAq<V;!9M4Ip#%ky%P8pI{i-zd<k?fXP4m8#ekkWjUiRes3X<%fnO_At(YNRhUXA5;WqyMP3c^K0gR)qqL~OVamT+'
    b'zJPmtjW*<%E#7>7vxd?fBSc3-z*zLcS%$1Iph!w7*M-d7BPA+rHW$|@JiY7+-SKxNt|pETyo!jTKv=B)9uUGq=>|lR$nQl8$&T_&?0;Alx6eIc'
    b'-7K8-;&wvyErAc=x6i&dT}YF>x@~vNTn~D32yh^4{PoU0n@gc6$&qV={>>wLzJ&0<dZb32ydWlmx+nTCKIAE9i;tQmK$Nnl0vVj95jsjNbkqi='
    b'@CgYD3W)JhDF||TxuU3mm^hi3fqOjnV|~1Dt$e=R7#zxe5|;>2OUc8I`0BK%K1gI8`FV73+6@_HI35lML{*r7!}0Z77${GUlD_cIyY;+FgTgz8'
    b'jTQJ{e+T+o;JeQ+m_GTSjY8%+`;+ti#l}pqcz8{Ar@F-j2P;z*^@|Tzu2Hto)t(}c^4m&=otLoM8X`ehAGm2v2f8^|r|v*xFenMoAK*V<;e7>s'
    b'#&h-ON&a{$w`j)|l^uuDI-VQPO;>-MX~_@#q(n;ETuhz^g$A!yq!=NxtGwRc0u()UJ_Jztsc~C&>j1T1OyRseE|I%zJaq}WE$Mu^vml^YPs9KG'
    b'<t1UErj5+qwr5ldA5{RQA~Xt$#KAcNxODTkMUrLQ%1(?|%kcE8%h;<Ts<Aj2pWj8Nq~&qG;Qiy3yJV#(63Ao{2Y#hX%`&1WKu2?CD%ThLd+Tn2'
    b'`HPmTt%C4?Gy=ZY=(|~u{0M*`TGzGF{i^*6#{OX}HEFk_^ko)Cwfe0-VW4?)(V{!)LEBsnm|(s1I-8GK;|pYDPiQGoX!P5!H{Oz6M&+|~28&Tg'
    b'Qw{73>+V)NBSl<JTq!o=dlKO0JYMkd2G7->=e92e!>-gAx5c-zIZltq`WLiKk>qo<yZ?S*--~@FyAuKsRlqRbO_4hVj@ki!yr;s{MdG^;5~=F{'
    b'ZoK|6H#5?zRv0pLlp}`3jI;$92txrZE2>7Oj<8>xM3Qe4ypJ;CLVxIzjs;FN3_%8hP*D6md?W)ONPJthJzF!|HK+NG)OdGU!-dmPFYw4u{)7=&'
    b'Z|RR3;h<Kb*aBemJukHqINUpWO2FT;b09e1#frm}t#H|!b1iPxT=Gpc&<$te&+7c3SjZFYFj#=E+<&jlc-HiVx!vh;Hfdg==K>Ef&a2Fv!;nAX'
    b'=wXnqV!8pP@AlMoTDw&4+R8vzooOrdri<I3SGzEE?NloPhV4EYg_GIYwbmwhErj=?WG5&K(1_BIAn`nLzAX5oH(2cGH}?K{A7<ZXcVlnM;U%mC'
    b'-VwTXdHCDXEz85TZXLy3PE;<+P5Y=I44f2K&Ro!l_k9;xJW?y_^o&zd6xuREh@p-)p8sghb<HzOJ!Y(Zn{wrh-d2066$6o0ZDSs=7pBHr;KM1y'
    b'F#VW80h0--442$gz^lR?6A?1MKFatG41cco;Bc}hYY``|qUPJgIcGKB70UB12|xa_#%yEa*)<B}d!HN77vQV_2;p2-8E{sEImBt-KeFa#IK(^{'
    b'lJ^mEYI`?3PuDyhgAXJ6<mHZRaY`U%q{t?|(T%oWUUfk={xFWQUd)1JsmsH6e!0`M#5E`+p(j;MpIxv%E$JSdR=qP-v><id(393F(?GMTA};hT'
    b')ivF2$Cz(D-WK@90l{#QH~4&_vN-uaF8}Pe*m|=S2HUS4!WYy&#0^kX{ksW-v`H#Pz;ZxT-1^y=eSe(jp0eH^*5D`7S?K!76+1Cj#C$`6j^Ss_'
    b'-U9lm!9F;}?8v?)DL1jom@x@*bHWjdC0%UdyZ82oma1)>OdkU%0wY;MNJW5@Uunp3of}^g8cf;`4EM5^Uzd(*ja79I-uLER@6|cGUt1O~!6%z)'
    b'E4DT5v!kJwz7dhtL>0(cT)!^7c)5!Zk)QZJnEm$yw3Zp|?Hm2pHr%#rePg%mXzTNi`R0z7Q|=vgeP}VySR2p*mFj7=Xp5>~95UaWm})umD+gy%'
    b'g@i??lK}hy4*`6|UJQO>W(_kj*b>;7bhaV&xS+f&gzP&Gv!YX!<MH0iK`2Z(dN*qStbqRXDf%rr{gqO3A$R+V-lLof%&B$Gjdtc-N^M1ZfA{r}'
    b'52@W8`74eYs{_+xTBe;^vuDLhA<9`X;QhKF{pu=*8P(Q{!EO6B2(UqQHgLg<fZT8S1Gg@PL~z(0b$*^EsVd&8h@6skpKpjDWr~s+v8xDA#%0FQ'
    b'r4(Ksrwfj<V3S3Wf2oXn9phv*_V<2bcMfvS4ToTZLtm}JpFUy@77m_#&Ftzr;XEbJ?#!0DZ;7<~(#3vKy0YQ3wB1g6xv7XCnnc_bZ7(?j_)D#S'
    b'!1OM9_JN&tEB@^xY=v1dZ0*)NbN4#(S7Uod@;eCMMoZbp`$V36`_Kciy>(^@fiHEo0keO67N80$lOV={zqf>~rTM!fEmLemf`=xjc(Wh&)aRO2'
    b'41M^t=kmkH*WM`I*)b>6cgbIO-yLoLwBfj<OypsarB%6S0~RL5T~V^KyNrg*5*av%q#WG2d~umIFfed`sH_rp);_!VzOUEJH+;*JvfS#(W7CdB'
    b'o+c}ZXku8^-JeJ}yRwqRlfTdTZ;q}3I2Jd2_G9tDt5d8x7?KryvxW1hE9FIQ+P5tMhJCD>zHuIT=IU+z{h#cz;K8<gYW%0-HCI30^Et1y&1)Yb'
    b'pgZxhpez96ry-1qC@!4?K9m~wE$3cZ$&;=_Us-Q1Utd?0veJBk3$96@UAGt5YvB7SvXF}JIpe8BnoVwFJBt2R$@|&fwzhWM&DzOn?tz$<Pe2Z2'
    b'#obT8`tnQ5(wy=>cCYOguUE6ZmTt~=)W3GsIF~W;XdE9>|Ejlnvh99j-6fJjcIuMSRJzc9E;K}9Jh+%#Q(E7*w&H4M!=T64fdL42hY!yIZ`vSh'
    b's1w2_j=NDnR7~*p_VNG$c*bfO;PVDb3jMvu%4dR)O{lsA@R1<Mm3y4=qu@wF@YR!7&SwoAcs2cY=&l#AXYe&Pbh!KNxr>h=j4ygs(=^PPt{8Ho'
    b'@gC%Cte!mgL7v{;J86-FjfH8odg~8}M#ii&oOy7GqlW+(KL#a29f5CD`%oM9zWELt!u|)hakh6WtRSK23haE`TG)1VfCXkI#;o{!6}}l0bY}ic'
    b'B_PN@oo<nLJfR5zdt8ZV8HORLB=8cz$yHZRK4hO?JE!tei(mL2__X(J^7}_lWfhr38L!S~u|;j1WO=tMlTXj+z>fP{UrY|N-g`T$wf^f+&CRiy'
    b'8*;PmrtUf6>8y{7HuSlK=a{_bk;`YjZ&q9NRiw1AcbE2aIx^2$N56htle5|S^@>NLTV@p7`p#k3M5xi75LH|t5(NnwZ?6(n&8ez{hZ912zqoLR'
    b'64(+5(|wwTLeD<We6;IZdrwesBIg<A9bi9@9@Km&xV>?x%gs9F_GXLYUU^B0l_hB#Bj->wO{Mmp4(kj%cP_<DTKRbBF%58Jh7htI-&SQ;fwLK('
    b'pC@8r86RG?u-#aR`yeN{V^!U`e(ZaR+;dS`1<Anubw+pqcCC*&LC-5jl#$l}nE~s%-xXX%uC>AS_*&u@C05i0Tzirsjz&!^-fw)Fe{#~6#JGmF'
    b'YmUO9Hox3hf7Mw@UGL$*P!OlS->q!H;h7=cM<JZ+nVz$Dc&g8vr?ngit2&!H+5MfbQm*J2mu7|Su;JHA6r6ybiaBuTQO4%{IvhV=$c6!(*JGrf'
    b'v#^m;V2|&zPsiPCZt1yw2_7uDuPosvKf^HLt?d;P*|e!LU@n-ugK+00om{D@09{WizZ$|j7K}@AE07tddt>{hLHO5$PfotG0)$rNet^u_i02>b'
    b'UU#hy+9h@088TIGn3-d(3YvM*oiDNHjURftd$30KrQ(!x%#;eZtE#C0c$S1rIg)hH@07DoLn?cH(@y3Sri^=et@r)C9kF!-57{@JBc7G73hDnE'
    b'nu2C6Nf4Yz(K2$9E312W2hfTp@godM2|~z8d&#<8&LpdwsJX(XY1a9O3eOYiUxyZ0-G){5hhAQc-%-(cr5F}C^tuP;gZCxZTN0l^i>Wmsk!}X7'
    b'wPF*B8cS|peD&C;CaB=#c143}=ey4%A_b>TuDKMq=EJ(qi>2nbcELATefcpcZqi@1v*8|urC3wgOL)N@vENto1VTzx+rd}e0)m-m+0_tsFxy}w'
    b'K0mKov*~P1@@W|8FK&20MIXqFUsz)6t@ia);jzHnln9%}u;aaFV5#ZJl~ZDiAPn#Ism^B?M=#%9-wN3gCD+my<=czgz4c(AyQ}4Kb$$0Bo85b$'
    b'+m)U3GNSIO>>dm75nZ)pev``5ttX;k>)XJ4ZJ$(N(o+s`l+|*(_&v<{CW@@f&X0g_ZDYdbr+K1^H!B-^YaX=><<*otfbi~v-Jrr!j8C6Zw{`Z-'
    b'CBWExu8M@>Za(o9{?fwJ)Pg%4wN;EomrmeUjyHhNqHU`SgsBe7jt;nvHNkZAny)PWb;~nKA3)Z-`d9TsJuIwmpeD7YwBb|A`d9wf&*z@;Dvug)'
    b'-yQ?s^&B5gVTBJ5j#NO5dfu4ZE3Xy6EPM6sbsZ+6efqexeAG*<8;fl2W3ldRhp>3M9QyG&70|X^yK{Q#TN!6R5fjsZ-A-p#*c>_d&Hh0Bu^p$@'
    b'-^{j-YcD+W@=;P{_u<wtQ@idz%BjvC&d4}baCsj6+4~otyYJlZ{&24E(P{gqgO8EcoRg+Hk$Y)(4@9TzSC~$5uq>FFX6GITL&fx_EhUPB4!#RX'
    b'g1ww%E!|~3F%T|VVAfSNs3q@z;d3Q~WxZd!i8F^b&W*2q*wNdYKVRy2+i0NZs_ZyxtQ<pCWLM-ePX+BU_stEgthcY=Tj>s=Zj#%k%Y{4luQ~<U'
    b'srmK$VZ(UU$hh1Z2>*KVo-Fa!uy>v%P*4?R7%xS{lw^e4MaIqCGB-h!L1Qcu#ZgimW8{Q?U9+Q6q~##wSC(7`*;JX$>$~1SSbn#TEFR9pm>di?'
    b'bqo`S5JZ(a*S)C{I<ovO7IPWn#>p#9m@a54W)vi-ZD@!StmPC26qrjDlf>cC`7}?$YAvDsx9vFfG9L|bt4X>v#rbZqVvLOrwkn+I=?p(?I*?)w'
    b'?fa)&2KwTE9*EsOtMyHFc;+|{wP_G)apH38%QCDE9B#+Q>Dxf-00CtHe#83U(T-;=IDW0Hv!BkyELh+{SxH~)9W8G+eXU5_k~vza+(fGC>{%xu'
    b'oEg7)^{x4Gf&xk#@o|&Ob{ig^ty-Ae+txSG-PqRN-vI|%gHM?s&KZ4Jq#-3NuC>4ip=j-rg9ltiR%ryLD2XasLWsz0Gs1O5Pk<a<3E=|I!>h75'
    b'BJ^W^gH`xwahTk?rYsECE~22;CRzKbV<sZ2UG(?_(b?1~<5Y!%$7&Y9@oBRhso_V5-a^+$PI}to=?ZynKu<va7%FY9D6NVJQc!#*C=>u)X8}ZU'
    b'B7`zRGK(RcGBN61M>UbGhp1A@twpHe;N&9@G*Pfe1IU^J`OWhHA0HH3sz^7lt;ZZv{pM{6qM}p0g;6Tdg2I3%0^s76Bc5gIQskE>Sy2*~e8(b!'
    b'5XNru4y$|&VSU}uKb@gmw74Fruu3fCxTAu&oRW~VyQG|`M5G9VDh{C}Lq-@%3d^WTjfZejuZ0!{7w^CPwWfxH)%Jbv$2brpj?=pSiWAV`lRIX{'
    b'PZj2Kj-H09FWw~VEIS`U9dC!Fy=Gxcw^h#Nz?D;q=610HR;NGgXAWU~ZEQ{-MofJ<*2c-Xe6R1|M*WysE26`<THw<8WFA>UKteyn#<W#hW=GJE'
    b'dxSmVs1rRGTM{F2h|a%JXbeE+>?g$f2KXWCLu`VES!-KVSo*~hZvz=novbZ4$wIYi<_<s;cr!coOVQzQ89rPo=Nr3PR+R4-Pgg16iX6Lbu{iO^'
    b'9YVNGNmK{~2WUqRdkU3mkpjM<sR7u)3}BWF--LI1JEEEJ)1_x;6~w0#_6-pV1DD#`bAAE^sIT>n(`|Ma@+dU@^?Il}q1FF1h0q9DT!4s|?;4dI'
    b'Uj=~Vn_EtyDyT?FsQB)@9ek^}0^x~9x93YM9<rZ^OKvXDBv<pfl7jC)<Kv1rBeC0JdGu2zuhdSY_tqNW5T%8sfMC*!@6S?bKuc;I>9H+H{W0+P'
    b'X1V3i`hh@(oO$x`q*qg_rG4<bIxebLr=OTrP1^{&Ihe8IUmbM=zB{dF`tXh*0t8SX3<SN8uG@QDXJ>7**K~DnYte<kkb*259h0Do(2%{{t2vZV'
    b'0V0|MUB5BW`gq0r^R;uoFyEnaQpi%kk04ZfK77Q^P1p-9I=@WZz0ze%*7goFukGJE!7F_l9+Rb`4(7q7moKXE(}-viRDkD^3~(AT1*EltzM0Oo'
    b'0*cB<*Rojf^;fO<-1AWeX6UoSJKyCb>-CoR+-Ft|l+`^OJWvzg3x{Ffr@I>vuE#C_W=1q3ZzFywOP5TW_F?|1BTa#9?8^gufpE4ri#hkVj56@G'
    b'C#GM@@t8tbUVM%w(~0yn$OP3Z&#M}+K2F)QCU#{BJL6l<*AHF&EiE6J%-W{T>$f0WIZ?;K@~dIw@e3D5ca!oXa|X=qfv|4y<2_+HK}3)1vWX(f'
    b'7LH=>3IaHp$*!N`1k9+ee6axBXP#?hb+YwN5iwAlUwJ~`C#?6t`gaMv#UH1}J)f5yAnC?%2Vlc!gRucUCbu^tJ^Rb!(WX%)v^CHyrfN^-@@i#p'
    b'hRD}pGZESFh1FZqe_`#?=77s(@l_tT!P|Wxa1){_lofbq^6Bv#a6-K26Z`m7+%7p>FJC37NTt$7{Pun{$!)Ro1ZzMAP%<B(9BC;Jtr?+*CsND}'
    b'*~hbwoIhbDL`4Cdk-F=2=e^<nwzs&%-2yKREyMWMQ|Me%GeTP8%&0$O*Ue<64DY&MJPT0x*2Ise9HoiTd8;NW8R6vl0YIc^bcoQt*PfaKR_U;%'
    b'r`IO%C2$5>7Zg#DU*p>u(v~*-r6uEW5w6`g{)I`2o*DUxC{W}^>7#&#6Z3RiNB?LE1V!cEFbuR&BVzfZh9l1k0X~iK6Alt~tm}xT=qSU_wH*};'
    b'H%zx}F)MvxnK;9Ho7@<A&9Va#bDdSx59js|^l*&THuqOG?7RNA@C$@I$)F)+tGAD7R<-N9BV(@~yx99GLBxuqgL>#71Q{tdI02PL5o!FVt~U3x'
    b'eQ?d-_N)QOUOh(_A5J>57D0*!F8RfV84gExbe>&xWrOeW>&#2kf2gD<p`LarCHBJ3H#<@$izy)*r~^fG{>)LC3)H|0zz`V+Oa=ILi8RsDs2~tT'
    b'vu_zcV|Nd~c+p>e0AT=Yx2{`*e|g1M*OYZU{ub1G?%?TbEj?@^=(8u}M_1n`ZXpfg2tQ57V#Acjo-5O)QfeV|c+n8|;9boOrRx5l;{r+&wu^Gl'
    b'AE>i&RwGH=n>cT{^-F7S*}LogM{YF@_13}ol9{mbbJB$v*x81i{l<ZtkY&qEPR$zppdC7@n{kS!-~W3w9v2^a?uNIEio0+*G8Lgx-Nn2JmWy`~'
    b'@j7%+Y15c>v?u@`zN*EApKq*uGIW!>5Sb%OlgWm0rN0l)`PC_x%EJbKXFB?|339Dqo&lq8uA9pH&_$jdGUVT5dx*9(WzwjO%Ky^-V3_%PQ_&(f'
    b'KtKr|eOJbS_o;fGs|v+Gf<=hvNI?Oh@O`lf@E$?oi-*D+`ermuoRmV=$c^scuSVK`DJ%K=7OctL4=2QozH7OX_bFaGw&$Nt%YI@))~Nh(@87c-'
    b'aocZZ=+fp@s1*L&z;VW-?mGVmVE@|QXJ*rYfG9Y1XY^g`t-Mb$dFbiO-ao@t;r?PA&)obnQNM;Y{`<Vax-1!WRR9tf8IXm9xni9BsKa9N6+C5V'
    b'{{tn!`y~=UdNzoDIQs4ZYu=}Fcp&*Xfj>3rx!hlDM@M)2KT+oIgLZIk>!e`<kdBNQcn_zKz&iKKF(z%~*S}lhzxB|7jgY~ZYyx_|YK%heTf+DM'
    b'aR(RjyoQ|s{?rhCE(XHC`J3lI{_0QBErh!D$V8I(ZZ#t!ODSaDCDt)g)S!JI-%g%{Y2JTcaIggqsjblWe8TRh5I;r9z>77jiNF2Kdq(3KR5jf{'
    b'f(4c|(n2qTj-Jy6+(G?uwrl?P-~BtX5SGq10n+%URSqQWzzkyqD1xE)G-8hM4UT)3{8CAe91O0mW5`nl;I{*UgMIlhSN#zF{eB`o#Euh)$1WxS'
    b'Zbn6f%kFM}kL4v{+?)LyK)h3~&EWomIy$@j-^lZS-jR;uXwKLwT8<CGCBSC}_DfLc2;K*7e#P%z4p3i@+>ZH4GU3ghG_o3aD?}4J|BG7dIwpk0'
    b'fxCpkD$-M}JB=vwa2OZUmXJ^Vkjlv(9UuQkY&UEYWKfJKI8{-&iHN=rg&;0rsMAPXrhR9zKd}7Q+8jjl!?9gjZdnJ3()I#w;Nb!apFZA)BP+PC'
    b';HKb&HA{TSo|4{V#Ye#?@$a{k@P#l^wj|=hG`x{^RdcM3z5o!{fiO;m0z!crpAr}BaiLN84)EqJm_~k%;kgIlLL(rep<68ngw?@fa(fpBCgciR'
    b'Fx`hcA?BoZNE?x&(BCr<o@R`9KeFyqFOF^PQp*jX*nQ46Rs3a(Mnu9fBQIY{>YLm(TxIkps9-7%Z>Z)=3;tD@+vGGQi_a!<JPu}FqMPI)Ac1ft'
    b'ICxrk)LTA%{3BS1B_P_ko)xpho}p=}HL{XSqyfIMIW3nW<TfE7PB@84{g|EqA}}0f;Va<~2AL3>ACdstW35s>2}*d0FJB6fa~&B3A5xwbQbfqB'
    b'(SSvM0~CxOAmSgc6Qc3g<Q5y7U4{H&;`k3e;#W`I3nFoSgalNvknBD}X0mwnjt2yJ59Jl3n;`rsKW^-pUTmY(bU_nUK;~vsoJ$~ac<o-UT=3n!'
    b'>A&=Tq<N-8A_X*tQ^e^PRrA}hjb8h3Y(F*uUx0`|90p2YGJgHGmw@TBnmY({xr~V<IJq?>9A3IbH9{NO;V^8$b(wFR;u-ZVGlIqlLRelDpXaT2'
    b'Oj44xNx<RhMD8<5L!wqIc+N(+nLO=@4;qndlUVwr8yqf+cbPF!4#FDA<x7B~93K@Yf{GmcgLcSm1A&AxSSL&)4PpNSB>-bqIUIy_uOZB;dJ@_8'
    b'I`Xn5-p!sa@!ep*+w+46BDM*?u6|0m3_d2Ohr^K`1^Kr!${3(`;mb!hoLdZGW#6lF7$++si%0;&$zdIHK9O;83fG-5<pyd7>^c_{zq#Kv;+06Q'
    b'X?gPOUxpX#W)7#z^n4J$cuO7~S{O2Mk%o==Opx7=&IM}*+)ofbZVO!G#JH}eysY})n`o^4J2qTo1mU~RPv=|Vhr-yI1an_fOwEX@yezs7tZ~Oz'
    b'Oa&T_ix1lXKXH8Bmr0uL$eh8_T%Q`jU%(ordS9-D*0uz5z!Gtt@$IW+gfZtcJMQtR_bjJSIobjU?`5i-6k35{L`)@Q@7zOnpVakeB$H$CN@8)}'
    b'I;!_L7@0uWpZ$7w%p`X$vBVt!8y1=a%*=f(sH81I9<v0xfKQFW-78V<+5f*21iyiSyEg<N{?0ILdWh?^#RcbwGa<ZC!-zTct>3?J*&z!ESuINv'
    b'*935S=P3~r*p>-`0WcsP#09w99Vt-!c#}NvSGBhHeghoOKDs-U(gm@m*!0Z7`w$Yb7O&4&Opji<&I__X5AVNGb;-gX9Sf*E_3Pco;A#u1IkM9e'
    b'jPH8}W$u^k$resr<I8>=gT4#9<Bt_)B>BdHZ^MC+U`52i<1|fx%$>NZ+sDEN{MaICfb!=xp-vH-<oz0evfOWX(+QJ&%KIlfw_;sIcXnO7-vo2w'
    b'Pwp}%)PIko&bGtN+JOLpoULyGZ7dKcSrC;wS>FrUi~uz^QZl#lwdL2hI$D8cK%&-N-J|(oy#r(>tonh*2Z3qDO^r-8J}_s8^I`)Pl@r6tzUIjR'
    b'%9$uax9}9=!zC&m5dy9Ok?Vu((E7)%e{nvi4)uI{^D^sO)XrP>K9@WoEIP^eB*h}&ObEkL%yd7*zNSbr#!z;U)F}+o#c-Vm5&P#@e<hlx)L20`'
    b'TR`2qJOA!R7!HF9HnajzILK=D>uJIVB{JhebpMeD@Y}^b!5pkG+(u=n8g@|5t=F=-h%W;4{v;t0fY@^<j6(Q?0F)}QXd+E;hL4HKf{>8>`*AR6'
    b'<2G0ZCpnbeBrPa+FwSr*R^QX#+1vXD=E1f@Cyz%hGau@^d1k##{SAW2ckUO#iEEyiK0Xw0q)^$hgauNHqP&IG%f8j{q_O?w#hd5ahdB?EPeJTl'
    b'=e~ls;m1;Iywb03IgFicO4@tSR#0}e(ncUKjkX;z2m#;IX^*0bA3CNg)lgAM&|DbMjg13hw?mhp;8)iMfzV)AK|m5=_Gwz35_dQMSQmyJ4hh5H'
    b'z5U{w5`r*DGo!D)v=tzNNRKrFB+#vNf)*mEHV8$6hM>Y$>OfH25l}2mmn9W#f-dX*;4TPgVYN^9;e$~A6(;vV$Um=lfH=3oiK7#iAV_6fFKoNp'
    b'4c}nGqCK!YnKGFPD{}S0-6HudGEpSkK{jE#{U8v)mn+9H<qo#C-94q_Arre1U3cW<+h;qHBzFfw_~o0lZP41%R6blG{M3<}PNY#<|Idp-0i7f+'
    b'Msz?xT}c9XLp7>@I>8|xp7uz>(Yz7%ECNSbb8Ji3!^`k<6btLSR|P;{&y|YZ_5G|fooe&gn180yyu2=IETZ&MBm1@T@xy{M<yTBmmXf3a>lF^R'
    b'I@^8VdXEj&8zG9+roAE#Zrk&Fh>$T{89oNP@GXPM>4#ka{8hq%&k7rv4REp*gcVTB4Z_vO1?hKuunN9#$^sclQ5nNcTFdSrQ+MpMTRI<p@?X8j'
    b'wc0K1;t3lUR!LjsK>o6?7aqWZ@W361-xgKvy;RzEP0=JNJ>gXAoxq255$O}I^)XMJf~`uZm&J5584qg}3Jiec7>25-5RvRjM-1PRji8u-yUj)j'
    b'=rb1>ZX!-+Jx&rxkE3i_@%}c%_J*)~IBa~e+<S$c$Yp*G;HX;-wtxsh{qzDcGYY6#nfYZx%&y6s5h)^zD}~5_EVfVrKrn87&T0q{it!#F9NxB_'
    b'l^e-H;In($hL6cp_!&Z)#N9hMNi=^Ngz)B0!Unl!E5xw=jY;^U!_6Ock1drERu&gVMdg4+gsUD{3r~1&c;VR#R8j*%cW_?Z|CDTMIgpt#WVdsF'
    b'diJIB7kj-<Exqlux#E@W>8)|qOkixb<MKV~0x)l!0vbIv@DkWuse54~?I;5H5acKS#AQK#ln=*_UkLEw?>0f4tw?O;<QC#2At+W^LR@7Z8mJkB'
    b'{l&27TFx*W;%N964?ceycpn=o;gpnw?2G?lc@zc$$_N61jqH{sM5Q)K5nUYKtc_QENw5^{!U70G8?x`>R|2o|FgEON`qn!P3vfvb4%{Uq3#@=V'
    b'rfn-^@mdxEA9?;EG;#`p0}vu&74S<%VSW@JRKAHsay@W3y&vC^K6Skt{D*_sUls=(_4z$Gj{AiY=ezjMwSl<0y1xi#_g&9>8o5vgvG3>l<Tt1H'
    b'Z&2w!fs!6kbh;!R=LrkfO@dH-?6Y^}4Y-og_43{?=<zs6BO{n0Tu=-g6qQKthhLgfSBgO>&+ijKT<v^3+zDYmv-4X&Mx+%y`-X6f2zbJU>GiAE'
    b'^*?l)A0K4~-f00Kh!Qs=15P}Hu%kHt#eWz}_=5wF+(+@{1|d~NPz9eIN?KBPHH1%U^KbtDXN3F@T@+A>tAHE#aFIW){a(pGAh%kUo1c3jPe4^m'
    b'Gw<8-^haN90Do*I8@cx40G>cP_)A_h$l|&Bb6CSf9c@E|dl<mSqyB0Z@;-?0oDj_S`lEVaEXh3@*Wn4$!+uGw2YJ-k|A4TE<9J-irywgx2W(QL'
    b'lNoItllUpQ|MpyBotP~dCg6N%^dmz<yidhykG`V+Tc#{-%MY(a2=mvf(czQUu$A|z|2fptemVEZP;K+5o8r6{EM6T7`NxZq_9?hS*bG;V<T{AX'
    b'f6pcV;TK%QM#t{`7gI9lDpXK3KtV4F2<84_3%83SXw3V641m{B?i9t2){f}BO0xpb)ql`iIqz$|eQAi8F0=s?@F5T+f!M?EF3wyjoXTS%cDwK^'
    b'l)ts^C(v&0GMe5ONR&jNa1YVG2NF_AuT-P|#}KS_7bj=nu+6BOh{8WU|6f|qP|3k?G3xGeXohP^T)9;QwEcq2S)NsK?!h0y!Vc(ZIgbzNfxDyt'
    b';p;)%l*IdpQ>-ZE`$5M4JObv@Tq5A*Q2&;w^4|kQ$#xF157f&Fx?%7IFa;*0^+XQGW;)lVO}Mz=pDb*&Uj8e){Y@i8(BVGGD@@2tP;*ow4jB=!'
    b'klRT<aTkK)$p6x5<iGG~C9ZP=f{e->ijG#p@Y|<(e)1pe+!gHh_i!oyMF_txUkqYFnlhm-LufH_5V4vxPsx{$SVqZD0aG3jeBWO_s^PlF*QR@Z'
    b'TXC`C2LE~iB1RYhTqGm-=-7#VKc4#D4W6riZsi-erAD-PqKttu@$u8mikDaMa*E%!9gtJob37OqXs~>Dy%bP54@{)t_^i|6{@s>5C|(AIWPTtE'
    b'gy=j5Hm*UFcb6b!0S<FNA!t3jetLm649EAa$+%>KKTI*&MPEi(u4yCPrjREe|Ai3DXV23hD(nIU9{L}dfKky|qsBo9(Eh~1(+G#$=We*h1go8`'
    b'5&>KYfGgeyCf84AtOSq-gxyMvEO9iJ<ZS~3K<96OcqyTr5G`3=5Am<p5s@wd2Z^a$0AczB6lm!mLr4!c>W^-dX=#5M1g`m<mzdu{-~G##z_E8z'
    b'iFCCTCBl&ghh)Ot&s7N|)JR-Lt=<2?5{$cgAjV81yfWGjC!GgFTb3QlAO_(u_wNRPYj_+v_5#1b_IE7;;?g@imI#YrK5d*~cI(NUY1TRr+JypO'
    b'VHQSG6omkUkpKCw%K^f;`5TSE<Z9ys_&74iGGO8igmjb`mEo8&`aJNr8DM!EUtA#u2ZmUX4TrNMYiaQ0n(1kTQTG%1=bUgdniZF=$*~m}^B=K2'
    b'0^4w{rIM?~u+E&RuAw?^7z^RCr)v=l&j@8=nu)ySvL*<E@^kI4zkr?n8?c3}yL-YFv}dwd`{&~m?y1Lh!_g(DXspb40-%gA2$DMggKbyTqY|fr'
    b'=On@<XWq-e_Iumz3FD}<ND%!Nh!Tn4ZnB)yMLRCG405E!$jqZ2<PpC_5D(b9`E{M7>Q;{ff1TI?Gw7R~HsK21+oPJ1QPC5Lqm%JCPmtI|6QIZg'
    b'rIA743TYnXr~PlR?WwzR&r4NT7k1YB0%X5s1U^Gj>(i=96ElU#f<aXNT03TRjz6*A!1<-oy!sEryFE}ES3%2Oen^LdwP`sr1Y48Xg$mPJUIIlD'
    b'zipoh*5?<%#nzBqX#c`*49`BkQjK9)YbWFeqp+{syK}b_gUl->by+b7Z_*K0J1q#K&I;+!Cj_71atLN1fqQ8n0pY<65)iKop?`K%)A_ilI@knH'
    b'KeCS&iM4i_5=37BXRiZ@7|@rCB9TI+N9=awnc6QJ!tYpwgMZT|_U_1=c6TAH{rD{dCyASH)(~jxB-8CqU>8NzfrbEtcb*c1a59B^&{IfS5hTbU'
    b'O#0H_fDP;HN+@{B8u$qNU>#P3gVTQ-c;wkI#1c-`K23#C(OPpyB!nrC%oa-7Vts%Q#py!Nhrrl^JV>$o-Pjh!g};eXyZjjTadvGsm^WqJEPcO;'
    b'6_7Y6x;%?;hFFYaH<f$LP9e)1|DxJ(L+W^M+8sQ-I97S5uE*JaPBVnbII@k<ITY9Q<I|2O;JD7&<!nf#cKZU<QL&Hxa&w6xzzPwZobQm!K*oXm'
    b'<RyxA89`gU*PP0`$x8f8lplrgRZT_@asJ23gRrIa+dRt;H%>zs@y$nhlCy{kN+F!q#TkCoe--i7GD0@p%X`?#VZox$nO8%rmmP9EapVrXg)fa2'
    b'V3HfoAKd`BV6C@_cv@o~@%h^WN#15N(;a9D`znsD)emiaa<~K|>LolwZ$sGqIVmLx!aY~E&pCm!xISf(G4tR-F#~{N&|6jz=LX6o!d$l&Dc+z|'
    b'<wfomsQ!W_R?!P$^J?$~(T<N?4H+H74JYe3^Y-Iwe8cR9i=so|J4HU%MHt5X0A=~mS^C6b9d{w~ldmBC%ZcS~<nzD>)_<yP>3|gvk_(g0l$tNU'
    b'j!(*$!;2A+$hS&}aAcxF3?+363Y`n$k1jFG3{LW^3eFZ*X#^UtqxV4TqaCS7Us4+96u)84|ErP(o3LXsrx)U5Q{}ZP5U1WqfmMSXI1rI803LoL'
    b'An0iR9V)^nLlu({mazoZTJ~{=Q(@tAqUU>Gf312%R7>d?V)nrf3=T122{RwQys_y)5dQZ*xNM?$XCxJ+QA~vqK&ROdJfBu9odk#}_L7;nb$wLv'
    b'hPAIw!}_KVpKn8KIJdJ9VxAR=S5Li&yZ%hU>fH=4xGd=_u`8ZSA=#vq6iVb`8Cd}f$<I+_i|7H-gKlEuge8R)V*!8QX>Vxk?>D>)0?wvyeTl{W'
    b'tW!8|PtVF+!s)_3oxHFe!t*<(tv&e_!qusC#xNoNAd3YFKTa2N#*R?5Nca@f#S#L5!B0IK3Y4~)9D|ob35!)17L%TOn%FYAVS5;?CJl_k#4d6P'
    b'|Hg;9>sSx0vS$ckkc!gfIj~FsATKfIG+ShqtN2u7ZChWTi0%BV?#0~>^*ak;(%#vR_Pv7Gx%9I9<gP5g^qomKpUHg_DNP5NN5z~d;B8FFI>LX&'
    b';2+nSuxHX-nh-xt3<(C(LIx%f(0ot2K)Ehpxoj^k?5V^KU&3*H37<80wnBCtVQg+(l1fBK1|1^Sh@c`a6|a#rWI|Ow<EeI!2hPkg1L!WLaVjD}'
    b'Txh<2k%+p8#(endK>WLJ|Hs~U$H!4!3!gh>XM68myDF=dwCbzgd$EdTS+Z4ZxyikE<8I>yHrUt(10l3f5=ww1Bq2^hfP_>+3JD~@;|nkEy@d4S'
    b'%lnd`@1B`ic_nLc@_+6RyxN_aJNKS@`aS2|sek-q)%Mp;qTKoG4@Dq+`0)2W#6wIzeD6a{BzvDi<Mhiv_<vJ>u#Qem>Ajlt52sYr(t2(3@5k9('
    b'Ev(N|xipqQuLVk6UGYT=r}n(m`{P<Tx4Q01@8ACV?QeYlxex#ThdclDjb~qd@SUIk<iEc7!wWwr${&9-{gIV-eehG5)NN#cMm86Qxd9-K`p;pB'
    b'1^Cv($97&_qBAJ9it-`iWYKYGFEOS~rJaQue(SfXnt$^1`zTZE{+2NOgWpa4{ly=B_`%dWi+}LepD0ya`OiPjzgsB%(pwIfzV?kar<(EpX2a$0'
    b'G&iZqWXpw05#yF0#WNxTQ>;@TJTMjg69|(#r=~)mxeWtxe*4>u_{XU}+5hLCQ`GpycV5AgZ2$Y*fB$LfF$_z%>mr5LhksnNRK%I@7#H2cmj|pS'
    b'h6=q7lak5rpQ_su+FAl@9cO;AY3eUm&c8PQ@9(_8UjE<zedyjdFHcR?ooTsJPi36t(vjOx2TSW!US!zpHg+AT$+|Z+U%0BiZ>#3k^z)+}*48fn'
    b'zGz>dr(MNNt@u1xWzQ*#+u(h#5k1pNzk0s?+o^Z+MsI(dO8pO?f0kk*ngvt$JcwCBKiMdb^)I30YvT7W5bc0RZvm>iWK4le0qLF3f=WqO7xpaQ'
    b'I)#~KByZb`^y>$`A54At^8fqhAO1{#{mFm4^N*?DB5U~l>ms6v=X6i~?WGU@;#A2pO%B$Q{*8#-Xxi8Nn|B=IzO>!TDW<0W=j-==>JwDnJ@t)0'
    b'|88zq@A{ugA+ZyelRG{1Gr2qY<KU+ito#zHL2AQCE<8&a`omYA`{9hvK1lp=`<gGD7kj#NEUDWUo}V77Fg5k!!=TepRSaxO3gZ+1`1TKfLy6#<'
    b'zyHn$Q`a|5nRM(+OL3w<O4w^3ko#k>zp3xP#&8$+Q`5$pb{AE`eY;Qm<HM;xoqOo-@BIn)n}7dBR8gj`JSFw`;fH^2{IV3L-McM$?(G+5&K-WI'
    b'6Er-!_H`7ZI{v_c`yQQ|`qJfd56=zJsn%-gXp)g@2}i4bmb^%3UsS3XH>EF)CX24vU!VH)8*fnK^0k-WyS_7jkK}`oKb|~BRpZPtS}g`FbTUPi'
    b'03{uxV&m2wznPkP^uafOnqrJ-YwB0K{G8+!aT2hEuc_q>N5wD;iBMs2Is}>o>1#PL+Zo1am+j=BcwRG~2#M+KnPESpqT|upWX06uaZ%Gq$IEvp'
    b'8CEIiN@brV6M|BsC%sgDGC;T(_`4D*QLR$4#|1emQLG9>*|%&Nrr}pJY?FIN{|u+*6E^O419*)*5Lr3Sz#~}$>O_R44t410v~?aqS*D)0I4R9#'
    b'YC_X76iOCY&ZgGOV~(&KXj?ok`Ld3hlFDUZoen@^(m_L7<obOshG;cC=|!^gC+ex(%mfI1LJflbcv6Cw>yj_zSJ2M5Py)1+1!#l-mPZr6devG1'
    b'c)d*?hDuFNLTK7XEW&^XYUs#Qm_Waea{34k19~RXrrivibrjEuGf|+hkS@B3Nu1&$+yQ(;^>on+(e_~YLU|OTC#4z~8O~zda(-SS+_M^CxeP*b'
    b'u<;$ZRMTP77Q!%WxPDCjN&(fv7`;U9m=VB60=~oq(3TV(S<=;h*64N{ni8N<Xjy%kis2;Bq6I?(Jps8eO+obnwuPDA@mETn@Yk~L^rG8A`dTy7'
    b'Wz&V0rvvKbtLL(9RJtWFnJQe2mK7`}8K_o<_G!jA6Y=ZUI4TIqbOr=55aB3dfjFudohDH;vXa(kroUUQ^JE~#bA@zhvnb_`I&cW#Y0tSV5LU`d'
    b'9g=|}FBgwn7>t_8V`{-GCWS%1I!Op;O!H^UxlsC^x>#iioaQ8haugN*YYxHzMz;XGcAwnUv*^WTowDmJN6j*6=3>9BWj?KDDXC4{U&;V;kb*+C'
    b'^~^2MSU;}4L!tqEK|xkvhJIQ<ZNf@^5V|JPkn}_gAy%%rDZ!D_L1H?qb16@wHi3*Ii|ragsWGpYv8{<$fL6~Xz*vOfwr7A|PB__G&gk`B3W-Ve'
    b'`zT&kWCmr|v@PhH7^%-$DR;bmfz}K}*)%-{qDiiAh%nZeD&?(4A@P%R5rY$HubhlmX`-`?Rmwe2lAsnenJ(GU=?owbOCSlj73(|gilaxABB8#1'
    b'bd4YU7TNfJQl}IQxjC|<ra{LSYRl=|WK=A!%~nRpC#21stR~iyml0Z&;JG+~V!KTSlbQ|>u~8mx6{5Fix@wLIy%j5`eNU7lfjZ`6WS>KrSB5jK'
    b'5gEjpYQ_#)W5UzFm^Y^>)ze@qTj!{D28@STi9>S=TZ3L;<<llqIRE?%LHagHjYDQ2XPxZ#IZ{%bCseWX<wLbW49l1f4`(!#Te0$q+hD;-MW&I<'
    b'AQF6Ol{_CeVLhOn4jb-Z0{DkQezwTZDlEm*10Hp=R`q;ef}R~X<z}WshJWe2kC~SZoc=N|9oWM+JK36oKq5oBzusM>^T$H+h9Y0t=~C7S>!pjL'
    b'Ol>1o^1X~oD)uUOJWUGHs1`9|bX{Up>!f2~5?@_2Jyz|EpC?|ePo@aY1@Thay^Ixl%;oe=cQ)V36i~s&%21BwkG!}l@ZE=HNXE>ikW~sBq^@kL'
    b'3QuG;9FV-H0>crXz<0>Ab7Ft#3KJvkTHxU${IyhZG0@%!iEwg3qK$;8{hjn7ZwmMgpf>oq9GN`y5k-vTOiyvp$En+c)7E}kze|9ScdNX%#?de|'
    b'<R&x;$jVrkz3aryFR_x4W1+Kjx2rV=T+$#YIj&$0D(RvHf!_}i8LCYv4)TdYhD1GzcCDR}_i9e!aI2=LU|=9lxHOGSO)CY+0XwOaSF;Pj=VO~?'
    b'w(6QU3f5MtEy(DYYwghn88?v}IqEhNZ(8cw%1X~Jvgcceji0++u85gi9{=`dH<Y*)(_Varp_nX4XyhP7Ya=Qm4HAc@(GZpqg$Bw)C@E5#rA1jN'
    b'@CsE{2e~EzwM5Sb<Zmi8gZNV2wB%yAdP-vA7&yW!q29A%I-QLEnpQ8@v;&pLWt4@KmSt569@JiOIAMlZI1l5I=Os?w0tqE=0qTq8W|Lgt5i!BX'
    b'MzvB_V+LJ{v|?WJL?PW%jT~4JUcES^c)1K{^b0AyEUOTgL5}~G)etr1cf^>(@Di2<fYUV>N9M`cn@NEcDc5vL+`E^)gkcq|gj8xZL%1MYs7}-^'
    b'zy&8W^T`rhcqG$-b%0GoRPL;lqcR3_nTWg*quD?}X%$2z%0P9Sd}DX6q|a1<nZX*mESrERB5M(oaP&GTvZj&591Vo*(MePG;bBfbr|b|n5=|ki'
    b')sD)<Vy8ry=VCgN68}^XB#F!<`X5!Ow31FI9%Q8Bwesp@2qr@1w_C~^gG?&e-SI{uhbwq=A_>bv)M#TeiEs=E`id2-Ru=-YPui?8352a;iA5%K'
    b'1vpiNC}iTLQbEDn*=!<4Pj`#r-KaMurb2tjHAECi*`p+&yvFIwLSI5J#H_K{G(Xg{tPxy7K$f*HD4i^%X;yGvd1Ce`<fg~8(xVFqMLBa+wtze;'
    b'CeB+NhZDLS;Tb58N$-rPNJcGW5{bBiRQT~GMve+l3yP49kc7Z2r4!3D$1_<`Ez6Lhofw|@FRReUq-S|1LrJ(=`B8E6x|rBxt`op&(OD1_q-9wU'
    b'%uo^N9gySVYZY{kSvlDf&E(SYcDlJtS#?$E4tRK-UV6V>6HzI4RG%?Rsxepv6Kb2t_}oONf-u`HD5N#ftex+KfP~ND#2I}WN!qTZg5ug%1GS`@'
    b'NJ8^sbUMmT5{hv;LuI^{49P22DDYfF$(G3YwbryXu2=HsG?E!=%1?{r1o|Y{v^do<;?f&bsBZ)mtl63cHVwXXgv%*pGuqQ6eZoU5ah+dZBL$xO'
    b'oFv^qEmi9^)je4%I-xLCVz@+P9yv~fs`KFM$YixLaz!WuB_WfMNDhc)s@#Q1TQ9kpd0i2EtWgk`n$l>DG`Uno61T4L7*w1-JuLGWf1E;3X<IC+'
    b'QM{I4WV8~Exb6d<v~s^)H?1a7`_+P`k2D^%iWrhObrp|z0#2Bbxd}qTETt-tgRV!vye0}>!4QqYE!!0Bl=fYuFp)8&QY)3rR?-)eZr)$tF_>;{'
    b'd{QY%aCgv~n^7US72;PvpHUg^4@g;gP{J-5r&3@~!Wecq(}k||k8=t8P%CgkVm3zn<iV|*u`!ca8w1isHdI)}Y!Z==Y9Q{BE>p(a0HxFS)`c0+'
    b'Som`?B{8`+YgBJY6OS~2QUk@zI>Tr}dC$#`50|Vus+NY7sr4RG2JKrVHK)qitsq*5UEZ9m_LZHh@q4;h{qz_>Oh1(tL;5GNHrk|L69cB2fr3v='
    b'3(rwZGF2+U#wI3^%~&;pI-J-8YH`$%CauFJ%fJ?nIH<5WDBo->G&7MnG0MEXOdHp~wa|8lT9RkAJ*BqJhMFCc5ws&*zzv4|Ln?6;=rN<hE}fH@'
    b'uo<^VELxrJ+7<}{`&wE_Etr5!lQ7uI>lv_eWd@ggRfJ!5!h=FIpj25|dA9i!F}*A#%m#x{g!8t_nA)hf8PW=v`LdlR2yBg#W%t`;#WS;M^{F%K'
    b'UXgt@>y~IMPO{GJoM>7iL|7f?WRjEx#_W|xf!d?eu3}}laU8J-xujZ-moeewJJ^JI$g@0A<SP#uB)!MP4rqWBB`ShOIigfAI8Y7J)dqzgTx(4s'
    b'8913XO|`b2ujC~p%4&A1t^UGeI%ylspxqTRm+`MEB$No9Y#(dR9e+S0G4?G^g<U%ob-^bs`T+XKd~iD*zftl$_5gf?uu5q@5~Xy`$fU2mVR?+w'
    b'yH;njJ^FPGJpUvVu#jW!JZnNDzQjVn|NU5phGKU}msn&Nw^=C9=Qcww;Z&5K1u8sN^_FWStCK3W^(^RckB7m{=}K`4B#X~Z)j}uy+T{Z>?E$*T'
    b'hGcq{?d*TGmV{H-bTa|n?$P!tcESp$i$YXI%h_47v<flL;1Po$-nvY2k1p$gNRuPe*+sKMK~|`0l{%7p+(OkVy*gN9pfhm#*rpC{SECCC0+Jgq'
    b'1LlpH6pd&*iqQn+RjhmxFfM>FuB#DC@FaH}$~Us5?15klFqNhFVtVz-hDw)6N<<pQWB=mJ!5NHX7(6joZj~M~{e}9_`d0y#U;+Q8a=Ps8S1#&1'
    b'xh?{gJy2B-+jrgHR)O!UQ;90z8$V%1OMHo_!W53!q`<Pdq81AHUXtnCswG?-CL=S%z7JZ2cH2!9V-JErA1ofU6|Y2xPmp#w=DQW2k^#UuT=70%'
    b'Tc#cKl*7g-^a|nP6|+*zpE81UPH>e-s+&a!3Sbf+<=E^Qo3Z|?c{?f>SmN0(wI0aLOa_-beb#m6k|w{T97*)}_Kfjs3EZfWJsg{<E>|!E!>Se-'
    b'HG68C;6%&Od36*~1Hp(HT(_sgeUDRtaL-wQulF@t5`r{u$H6c$EUPK6hfOt5x&S9oU1|@bX8<xKA#m)u5eMq)izJ0Zkj%e1Q9Ytl=qs40QUw;h'
    b'76SE^ig{3JD)EcQ4^;CFh}A^7KHo@@rrN(e3jzG{67<iqj4?Q)D-(oNVj^<T(n(dchH@vGc81~PD#pVYUt>r2BaX(5Mu7~F8C?|@4h4=jSZ^-B'
    b'8vL?ycZ5-?H_;XIi5iJy7K}k*h7M_1ArbqT8P78}4xeWH3P+v(LVhUM*>*21h#YNO1k0B#>C2*mi_Lxj#g#%Ahc$S_5Q{G^Yx(pFqY|~|%xkd='
    b'F;%h03$A*9b_QiXP2*yTw~WCp;+(^h;ql3ba=?KE8^A%?x(`-J1DJJMa!)%0^GJrPn)mB-ftvRg6D(xQxIGvz;ET2*<RWokJ1Lg#aad`GKKIEl'
    b'pmk?b<_BiaPLZQ4r&w-eT-zA16h=A;_zWzgR)b`C;Pg5Yw#QOH>AP4oU^&oTAH|x^Z1d!JjU`JfygoXo61#%KqjLvKN`Tt*IxL=0V%3Yh-zN4s'
    b'ZT^U&f`Io%dH!mTLpN%;H_xnl^tN88NxP(b3?BC}rf3?y=q!7nl<F%A2<Mbg3Lr-}VNlld6<E{Vr1M>ii0pGjnEZT_HnM;Wg`u*Fp_*gw<XQ!8'
    b'=-4Ebcql;44@$++Ww=JGvp32|k0%qYSK#$JZrq^;uW|!;Z6v@zD5FeMg$js&VO;hChE#cUk<|{WxI|r>wKh@uTW3{lq0#~JREQU0`yL=Ar_R-&'
    b'9sp}m-LXOwp5)^<sKJ(nVjV%hy5q<_I2xYJDyA+?u`t*?P+yyWW$=tItk5rJEga#LEK$}#ektyKU4gPpiAE$|l|AEeo=X=4R#`p;lVWr`!X{_4'
    b's#sl7cY@mYm#BoBC|c~Ss{%MKJhg%96CsChY#U{!Mf<v_M7{Xycd#$DKJS`=r6g6lYL*)wQfJcz%g+{;t0J~i28pyyp`i;gUeW_L3KO9whtlto'
    b'*dN7%QZ>@nojA@cCS2Fy?DAH)Et^4=ZloAjSv5bZ#)4#FYi0x9qZYVwy7<+iDjmA}@qK98E7YyC&;Br1FX35(m-RtcT{~qtTPJZxg@tmdZh{-B'
    b'=MW`|lXOISEefdmb1%P*8mz{}r_BYWMV4iH&_onjD>abSSKGax17n7}stuV3q$_J77(gOW<R2k6F+bb`nDJwy{9}+qe*sVbbs0x)MI_WHG;;=t'
    b'=8X_<lS|X0HP*I<AS2c$tb;pu#>%elqehx#`vY`hp|sMzdGxdJI69HKerM5WkZ)b9U(};BDp}|n;J9JRpw-YR@UQ|xWg8K<wn?$ecRE4U)B&)G'
    b'<EZYnuH+AoqOjB&XXM~ytyPrSe4S<wnCu?#D1(`2q0ko6^Nj!<oW((r*|pJgVh`4zyocVOU-E-&G}N_<{29DBW_IXSGgW1FpE<f0l*-lhrzr0+'
    b'!q;&xEsgXdB%&0PR?$WD*pa1Zn_v11*7Z<2^X4v@Vm)jvt!&TqS1szafxaf_AL`dMMks@-W269DXdWV1hQh)7^LodD5sdkhRP~GY_oKCROf`sX'
    b'`jJ*6tf6d5HBn7D^Rn14-*#%Tlw0m~C&^HVc`WU9q^-|lFUht;$UFMH3645L8{hZ>!1m}Mf}hWGK8AY5plXl~z5QFiMC#Cz8o7s>kVdIyH#wDT'
    b'UZIy->)UiULE(VL#vlb8+bJ^9jdu)$s_2N;k0Wt#Wj}k)O(l=f9th3_1@$&2T>*<2b559xKxMep5e8%CZOqO(s++YQD#98V{YuR_fP1Zb=nS>{'
    b'9{+umh?}o+2z&8<f75y8&X}F_>(5bgSYL7x*vM*VS_`-xYC)9wyrD>R%@k$g2p5tsy=q5XF$KEj8WWZE{qxj${JLPk)Et4F{J{BrrOUECaVk<c'
    b'2P|K_ZCfIyv}?SyzM5Y>t|fT`95s&4_g{d)p3S|N5g}A!xl#CdWV{DsDB9pwN|mGh;jh~$iU~UJEUUwLXd;toThirOn0=)XvbasgOt@IIMft6h'
    b'bjazeCQ*<^tgrkWjm*1F157%<@dws|iEP$uTrqoJrC+T)sOHrLT4WHaKmi<kP~D<M#nsm&>e8d{ZO=YS5%(v%$EiH7wEgXm4!T|jQ^VXxw$yak'
    b'9Jb=LMP1{|F2Ks+mK6h^EYFKl$}2JCz-ZkEp7y73!wSj?19qxCl}tqKysERm$KExZMn!3*btw$+JXwbsYE2r^y>;ku&)yvrKWz5<y%Y&z-~KR4'
    b'kwmSErjodU3l9y9*ErO%o{Az^<Z6v9$kT0Xq1;`&SdN-4&goXW?3?}lq`R7-W?qCU?mc^&^#}3v`n{qr<#UUh8*}JL?{M^VqQm30JCS8*1V=I>'
    b'%U`s$JxhOJqjr<K|G%NCIQM)6LWj@pcx*Kla)YBDxNl`i;j5pdTH*s=r+h<G{^(zQlvnr|$!|Bdb6(Ww)aeJh##>b&l(dm-5RQ(w@?W7BdlrfQ'
    b'v-|G;^m8X@cNzDext%VV=6}9|CG=G~M{)(A;o=^9uc!0<Jly~Tjm33W``f(7C_cT~mgdcif5|8s-$u-dMb*?fqAO8r$A;^@5g`Iy0xJx_p_?zZ'
    b'dC|}<UOtK#@>Fl7zlq*|a&Y7hEIRb3-#e5TYvC@O3*yd$Ls@)lPtNg}kk(RDJX$@HDX^X#b<H|GON}B0t6B|94(Y$`!{W%RiZYSDe*A^Kx2N9+'
    b'FwwsJ5^j{g{udKnR)IH}XZEe{?kwJCn$SJDHl2a=9T|~N#CJRtrYx&+=@;R-k{@o{L9LvHO#rQK1~?n!n=1Rataf-dufJvaJ+Q{VE_NIA^h`Xx'
    b'wUzRRz!^N3@<P9R(en=hw5-`dRnJG3{$?HeRc(BFk|gY?Us1yrSJifSATv}D+}C6XEP|HGiE?z)DsuEf`@vwHU)4mykT+@bj$AMtx^VS-^g-qF'
    b'd#Ln!H|uK;K3+hPX=42WitaggJ{YhfG1`MkQ}g-z#v2)huWH@U+L9s|h!L_FKDKWD7~Dj!o*dO;{l+)1*57uKF8%zrPYqCkp?vE1nDnnyd*%?^'
    b'x}H{_YoPe@rnvRe4=dbVv52jBVaEW!M4u5p2lkzm3*Ua<`r9ZeG=JL$FE5%{vh>rGUVZ^ky6mijg5OJVd}3v+y5mf(kQZocSJrSJZ$Fq;VJd0k'
    b'dyh8M=O}g6&^P3%?}hybK7YEEN@mzIUxWJT-+xtfc4&ysu~bdff0yn4uR3s?s?6D%J8k`Y23tFtqa|e<PqiC1G+og0#rB{wSY}aD1!lA8)m}RL'
    b'83v8(8RyS=X2>maL&r>Ymo=72Vq6&raRp{IIihD)hCRjjIuFwP<ol7ty)AOply(z=5L?3NL`MaM5M9lEH8EwSyy-)KEN|v@(_26cGb4vmE$)vt'
    b'ioRme1qoV|28QHpk(uM3S>tWawkEAysnJz=+QS?nJSatD&BK<dEmCxY9<`FE&q)bI(u~ZvOMmd;IeWZoYb7wYb$9w1rVI<+WmkutRJ89}IN1))'
    b'6}!>2Q_Ehwa5UGU5yz+%`>$Z-`go#2+K3p8V^Gg5o@#Y~lCxFJi)wZ00y<|IGw$`O4RVkZ!cY6J*3dg&^LY;&SP<LpDG%mR>&K<`ZD8mG7h(<q'
    b'SC(h;^I%!BJWg!DmZ2l#D|uN?R?L0oc*M$QziD=3Ww|3t1k3uYm>9X4DyQq2b3WeKod4J&t1*iXyA@q}`;HW8od^w88Y<Nj8k;#N;8cuZ+yW<z'
    b'Ci%dq@tsVj$q`LU6KAXhEfvPM7?mc;ldR4`2x`&;q6?>7bb!@^wgg?-*D7{Tw@}$+gD;|pZf)nN8K+S59BUH20s(Oj>*1QD$3JG~C*9b81H%K='
    b'QLXCXtL{jCXBN0s!jKUT4zPhZ9xSHKAHwmu7Mtp+Y#OMg{WX3q5j^%3M}mP0;e05<su)lhFsSGF{-YVvb+hQ2zior2rI=cC%S2!C*kD}tOwFA%'
    b'aZjG$9D$}?8nEz1kV7Iy6`ZV^w|^d@phk#cANg4ZgVu%74J?Ictmc8kxFcvJ(|aG&%@d;Vs#0kz@_xLEnp*oP-HKSvNk(OZW<?U9qJ1FX;*j8+'
    b'!@H}pkF?|kZZWiYRiJt_QnRqizN(6ny`2ZGT3u2gm3qg{w6LGr+zERD-#AnGW^TMP`m8i}sk-l;b)c=Tg)GLRal!UnPw-2)U0cofpf#p09nwFD'
    b'X9KXuHv(L$xfG_7kwU68i5Xj?*-r3jf)q6rF_C;(D5}$BieQKv#W9jeM%?j~T#rJqx(}h_%bCmh<gH``6O@ol5^^zM;cDB;VcdE|Z$VYjqO+j7'
    b'rgBsd-$V5&m$ix7Q{M>OHX?2vs7Ppz4*3m0I5jozd7z`Qh<iQ65NS_#Vp2w)gv|OH5OYsb92Ge>Mp}1|t*>3=E`?78><^Z`zc~*a`>B}LhCpW!'
    b'^k5Lg_#Xi+_1>^DT`Th^9ApDGS0RLta>IQpq>po}7WlxrArB&~;jkMH>6-3*26IWw@Hkrd<pmR#WmKn%MYhnMnv@@V8#fT`=#NQi?wAX5$-rYO'
    b'(Xk~2v20=ehQq<IIMD(TkF*bS8nhmJ#7Y!`wtpq=xY_ixVWBFuLOs(_j1`VWW$xZpP}8KX{IW%yr-*<GJ(Mm*gb?-A5UZ?aurv^-o|`xFP4i$M'
    b'L^FI~=R&{<*>)qv7@iTKCr5+z$;Cb-&3D&<$37|kkt%nzuKcl#G{Ln!XPy(ZIW_ybnMnhMnN@2OOWR8P5VZjTE_2F4PO7gb`gFB3mL`~6JSZ*}'
    b'pE6CAEny+ZfBCb=*dhMQpwzYuErk}lBOT2RSd%k=4_3vyyLOjQamvLht!y8wdmbYI7+$!>UE*C~-bf9p3W`DwFq)v0rvhPE>5zBBsGMKFS__gH'
    b'iFsm6hnJO$-g?fSyxLlWiey3S9XaG6?IE2o=bwhnn{$*a4g*F$w;)iN<Es?jMydlVSUS2L(N{;1bCP=BT>R6h)o=#GqIBR2w^zYhF0yA4@Hx<M'
    b'K&lX<M~!7q4=)9XiMxQ|2ktIJ!lcknh2JHQdb6Tk%bdrU1}hA^Z><<U6~9~pT>sHKmQn0ZD+H^dEFB3aOu^&=BUH4E7^NLoX`g7o+rgmjBeT2<'
    b'_dkZqW+EvCuwzLr<BZjm5N;#00|IQwqyW>oyDlz4_0w-JKw;2Uq3ln;OkZ)}GPU)-xofWu`In$_BqeRnyQDN~BIyA^WA%uxTP=a*FUU)fCVl4h'
    b'l`R*sXde2n#$GIX5*0I6Ifv^Qm{q*KT(wG5OLjU6AX`z>z7N7DZRIT(LZoHx#M2I=m1|5j)B>sDOjPRa?743gw?Q?Y>&Vj|H1XXqq~h7iHHU#H'
    b'MswDJW+(6O{SpF>V^MdAJ++m=EV9-RK0ROwK8X<{z8qDG#oCzG$pw59^Bk7i;SMmXI$cJ_<LYlNKyT_WEbHG-?cQCK{m`YT9tbKFfWpsT>;%Gc'
    b'E*BKE<fz=pt>PLCYJ&=Yi5_dfDtv?z-2T(w{E>JLjc4u(eh*D33-%bw7J{mO1+uXo1A(T@hTu+A(*o=sO0RpDu8CDp&RwE-@j*I~!~gSR4ub#<'
    b'uB7;u!VH6|QMp#_g0|dRs=c@8SHms`XU)P@vJFa1W>oue?{ffUHF%iG#Ht5>giJ@>UYsI3J6dB_1XY_%YO>f<4~(bg`5ZXgy68wQ;$`NFDoRcE'
    b'z7o?dqX3ticTuZ#wdHIxE}X;YNtmhiLwe3xj&)asG^+bD#_U$OM45OOu8jipC~<dmtuA*{Z0K#nQKk?4?h~kbD5Bm}3DY~5G<v)8#}=x&SeqGI'
    b'y0Q<r>le+dxeo&<*RtgXSXspEqjvASD;R|>akiq1_RrX(1z*%dw`jch94grQ^NrSeyx3vPz{T<0(bRa@hCw;&s9Ep#{A4$JmQ`ulj=4s$`$V;O'
    b')VIM=kh4D+2bLKbD1obae#(UC#bbvWFzLB38t`2@0+74swHkn%YTtZXJTXLNj9lv{<DM$zA!bXh8j8dq36^s5lR>9aEL9#D<ZyNJe)-gzPpzXS'
    b'Y?bac3d(&KZpOHOt1)}-gCG`<`4=>8E_0Ox7;POq%k%2?w!_0@ax1;|NUS>mk%jQm34q5oZK4y+QJzF;Anw^T7yEdd&`iw`Zh0o40aXO|&ZlM+'
    b'a{C%0M#U_6?Iuq%rL-LPy_6{~xbqk3I4MnD&RqKy*jm!pd6a#XCBh+ZRVlP8x7yaMy|bNPL=j?Z;a$LH)hrtaI7&e-FgCwIt1UQU;@Hr<5=?=~'
    b'RKUJ<w}nLvwu=>%p{ws=fsYd9C(8Fy1HEAIGY$^DKDL-^_M6w1?OD;Ff9Xz6+oV_p#R2cgFl;=PUB3_~dm*d48aDPuAA67zw7q4+W!zheKg)_W'
    b'U$Vu?WOkX%X4Pb<M6arJfq~U&Y>>02s=5%tp||9saOm6B^-k_~YQNm|1-dpFgFpTpCZA~)?(4x(Xv*p<?A%bahCM=#Le}PvoTY~@@e}3yFm%2u'
    b'2wA5dp1+6U?Murr@%NoHo0vF~-rlKAV;B3{Lw=*3+R%1t%r6-UuanM)d~O_fF}8bu@Kg_d^wRThQl`_~_?4HjsIFQEbC$8M=xF8E%*(ly(YF}1'
    b'pUu-%bvo)4uy9@X<dQmohr@gO>pDw&AF0|lzo4}NY`SAqB<T*jf76DPzh~bVqU1N<+WzJflxH8h;|<D{mQ8&3GKTsSa9qbt^ec+XRh4P0ZeeZF'
    b'F~~gIw64gpbI(9qkaptAy&Deu`>%eNih;kp+lrY{>v8kzb8Hyv$!a<ViyfM>3qGpJEMZI)eemeliZ-^QTJb>XVjRt&BmexRy#O1Ezy5y!?zcDY'
    b'B|5C{Ta<i^#*$|{gUc({`og_Kr*4MHVpU#VLH@R-%jo;Yf7)I(dFs~>wg6CEDpyjN8pFD9Q5vx=Kek*6LpEhY50sC1($?d8UU_#A{ea)Fo_OrY'
    b'j{xTP-8@B6f5X(>$W%DJdG=;OX~nWwa3nlg+D$$ONAgC_Tj2Pr@Ux34m|?}m5Y`y`?4q+Tu6`Hbm0#aP7tm;Y;m52P5v-fTHH0m%Fr!wLv!e2a'
    b'ZMLFZS8UCE#}X%u9xx7-eGzV<*pd#J!-7Ap>6VOrB^6pN6#0ywj{Jcwd!`Zd1}&G)<xrDx`K$fE`8l;TKK3`toE|IqhiGWH0q!0-LFU;zEXMJO'
    b'W<67!u|K%5dqeFmuEbdZ8z!AMQQUDB_B1r4)n%6MAA-SVVyb}c^H;8R<NnRq?qT#1Kl9js{Y-y`nvJJybVhdd&;nkMSrhuXin`@2C~X?*nuyl+'
    b'9L`khw|NeQH#OC`Licb+P!@pcIAl5Kxbi3(xfzGPR7otuAnvE{Ri+hFf-f*(atub@qYl!%LJ^j7BG^qBvoviDjV4Ytlcn%4E+!A+pQulgVRP!7'
    b'kJ_QmtH{-StPd*J+cpBzGbZFZ(4x#(O9g9VxNfgX3^${1`TWO}N>ST3h)jBLJx70!z`6~|c2ewSc|3BmqUYnu?>v)x!(pii>X5FCn$471Q_F-3'
    b'RVox5Zuy*aIVJ6xeW1c4^pv8b?cy<M|2JiQ9<5xS-BE^T^fbu7vb_Y<*U~I6w6g+gRs?f|;OQ4<)e4i_Dr>Rc*2=*q<6c%<u!P5By}76MD=49q'
    b'YV={q;gw>&oW^RBRFAt*e=UCz+i!oE+-LeMC-_{Anm||RB#i@fe7Q?;PI`ry-=RP^mRiA~J|A3Q;!h%q`1eyzzWpW(QJ^4U=G4?EQ!#LbdeA!?'
    b'8M_?$Lo8r=Y+A3x$J#$cTuroReql<!c>Nf)C4}eKpt>rlx>PP@k0<VxL$BAUp<kEyc2>)#u-~U!P9&EF7d3{_|LhkZqYN{BR$VU9oj*;Gr;dMg'
    b'pCl@j28uI@b$&K|eMVNK(2cHI(s!xZN~}oxjIKeA=&tpEmeo_a)kwrBcuNA?b8nLWkTXVCTupv~>Bg=dEm1Q=7LM(wRtRB{8<$b2S=3`hK(_0V'
    b'>~FJ`THI?B5wG=&WbX_!=V9u!ZDZ;(3XL$x?a{jd$;RrYcSfEC9r6*iS;Y1e-FNn42ox(=>5qNqSfWN`SIl&I2tt4aD9u|7Sz;2ZL8_#s8)pR$'
    b'{ehgM&(<wh2}-PiA{Og=x`b!Q4UPiYjwO~BtUxXmwuwYm!+;`fraRnXz>pE~Px|lU-<}>>3dgY-a+}Jya&L@U3%+rWe_vM9ZIsVi)C*TKVqT6n'
    b'Tl79^K{Mjiu*fWOIbhuhg+jGY#(SFt;1~Xo-21Uo_$M04Dg(hpZP4uAaUAwDxOKzo#E=zE$sptD3K3YM#EX79{ataJIOkNHi{!-fBgH*-pQ0vP'
    b'tfisTL6tXr857`KM*8TvvrB9!FQfwd`zv(`mLr2p?N!!jT7Y;7Y*uxO;ZXF~Sc`O-k!;A%^{o=DMtla@p+~D1^UzZJx}-=!2B<0@)F*5S(!xt+'
    b'MU8|Yu&QqAX6+i$1w^^{124Lghc!oA*q|)SA9fjRbyQVSdzP<gNiVJ!sLoJwi^~_cQB$Ip<UzJ51e}<s#2Z9sB@2<tgg=qw>m?pwlz2+|2h#5n'
    b'T6t2%2qiU*n^hX(bk#Ue`J!U199_d+Mk8+6vqn*}vbu~`Ml8_D(Ftx{WUZJ1^O?;te_R*tb3jp9%u_}V0(z~54Js{WKxrA)0-K9((iKs7n>mj1'
    b'fZu=Bp+S9H;@Pa4Fcn-$kkfg9(d1wPah!o-Ue3v717eMXOIe{MI!0s>ba<u-m7M58=0+=yE?x!^vkxKQ&ZMLk*W4nCrj63^Cws-tpG@Y<4}Iyz'
    b'J5>y??HcYaH7{S#mBm0+-lCzPw`{a6AHYy)Z(_Q7#}?DIX)SlrLEft}Vcj=$>rq|Yg0&ENAIt1S@G9~3yc}|8mPWDs4-(l+Hpuy-H(W{d5jySb'
    b'fn}qNcE5v8`OF@IP7KhCyo%c+s-vn2*A=mNj+;ukv*S6E6ik6AtK%w1rYXD7f}E*fCml@oP397)bkQktDh74nGVOMOh~dk~bN*IdY!Y{NWIkp~'
    b'Cu6-@Bp#CyeTn*FfvOMcDk#Kxm6JR)1aj|pa@WG2f1SZgk+O5cpRuAzPZ@4*jA{nDW<ABOu4-ithAc%@5?{HG70Wb8YUI%`s&BNC6%<M}TMNzl'
    b'sEt2U`y8-$4$$E(Z!37<>r`n_1;pB!&8^UZky_aq)Y946mv6?6L06(^AV0+Dc4gJk*Xl@-9{1Z0QNc}ai%L~0>5NcXb2BPAN7w%o`&3|Dgjv$c'
    b'5V&@BQ#h8VWB8$wDX0hB)^$h~4D3ukB@AZ-1<_|e-zb*KFwe=)%*}?Ly%7?=7*c|hTDT-Pod{5*aVl`v4{G=*u3smq0Vh?`1Sgg`_~6b^t1E~k'
    b'IyZ~-X-)mDK1zIT#G8@shXMsFP{QJz0%<~Lb_7`mf6<VO8l1_5&Y{JXQ5#acFdGEDCLLX1DX+9}=XpAjBC?9!XJ8nt(wNB*F)(08OxnD{8y0R='
    b'#YyLgFP5gRbt_JOWdK~6u?z3e&TYP7YUfy%Y!<U8%C`1?oN6A<wZ)W4eDITScO(N-re^Rtm)omft)nYyF#<2Rz{WS(T7g-Z79K{O+r(6ecQ4%}'
    b'en=j^Gv8I+;514eNI)=9&6+Trf}95f8C=VN5L9Sz^NR9|KqLL&8hO4Iw^P*f>DM#=r!fnK;G9+&Z5c%dy)DYB^Sow3*T#dMi?u7EZ%djY2mMs;'
    b'9O<y;E@^hV#ed&E9nZq)e#E{H>vqMO-Cgx6wv5zN*dSUID9nVS0!5dVf-;?K!98cw#IcT*YRqcGjpJYcER>D8gk}|&%wyeV4vIj*Vb$mj;f?6w'
    b'e`-M7jhm#J3|QF%=<k{azQ`i-?v!*UHZ|?cE7sUdMIk4%FrVpJ{}5%<r&mxuv(P}Uw$jTw?<z6fq(NPfdk&yS<)&{Lf4?HC>c_xNcJ|cERUWpO'
    b'N|>e8dJ-}h!x~t_UxM9Tl~U3$FQqlLoYEv|YRV((8z}kZb`3)e%5KQZgRbG-kjHjx3j<r`VE3XcTxoe9D--t^RtpEHuq|eC=u5uzABA;DSge7a'
    b'wdBJwzkQFElxR!RIei4f?+{#<!{wmCctpv71%8>du!qEN&%PSY#!7f3^;*ZR-3q-yK?W=R<&EtdfmLYM?12*2$A%Fdwfs`7;&fmODU6AV&tgiV'
    b'uRmmsrs1Cc9L%D%z@UvYB@Ctlj*TLotTj`Pb%1ca=ym{s6|>Ny1p3#DqK|g*^siY_WBv$?v>Xd{<uvZ9UO#CeX%xjxj9ps*rbz>gW4HFKR+J7<'
    b'TvhSh1%T75ZlY+g{c}#0&xD~8$~k(T5G+hxZtIAry;z@>b{hyvJEgQxRwcI{*Hy)BLC2vsG@`;Km*{2CtqaJfpU=^RZ8<A4vrDVl{5tjOo?-|U'
    b'ojwu=OHG{p)Lwk%0o0jwyUVOq6oy7c1{G_!-tSc6cBxV`+q;pgXv=amb85)QVROAfDB!KS9H?()*;QhNMzEu-53RShi*YLAh~9s<wj8HAT}tTs'
    b')@duYFUeul%WchWVu(RD3^w<HuQPL<0+-t&pf$8(-_YRzMakv?GnGBBKU3J^(V*6^nIUCMF6A|pDu{9_yIsg-`Y4zu%_mVAfpcg?<#GdJwH`Su'
    b'Us9>ReAOi8qVa6X5o$^_{dvP3O_fVGcAw}sz&=myydc;P-QCbxPcKhapTJ|MZ`#m5acU93$M-%$aqPKgGb%BMU#+@6_-K8DVAV3dtocTZHn-Oa'
    b'S)_^gf<GG=F&LiOoTxh`v`T5P>YF7uiDGVybnoH4t><~&hRpoIlBazz&Q*q)Nk#TpKSIfhsh|DJ&kW~LGc0Yms03@a`J!lsD4FE*BJ4u_Scj)*'
    b'p(-?AXEZDXJISwD0f%1zgA+r1^rUSU{kZv&mSKY0nZ1wlhp+y+vKYgRbQXT@Z3PqGqZESv3gwn!C&P6@#9vo^>oKRV9=B^qF7mOjtU9{5huUrH'
    b'eYoTY*N1B}sj{bcUMqu}Rc9hzhce&Mzr0MDw-j`S0XnHqcX+*JSaZi3+=sPlR#q$*5$`zF(Ww6VR>dUl<7kY03Q4U`Q!Y_O{Yws%uF3cMjd1i9'
    b'jVir)RT-A-=KMC?u`8NTl%Ju4x$Wv_sb2Q#E8P`38=b76O2(Fkd-5l`l$_#ZPK9-IX$4r^6&VCJw(CICC*}hqfh^uXQbNT#1o|CxT4%mrzQl)N'
    b'zv{W`<F5+qID5UlbVIz<;%a&ve56c!wX<jMNH=BU+Aa436wF(8xq>p4lO&z?@IYs2linz1OUo$Y%r=&C^^4W<>}sQ;qYSn$9f~dl%S&x{zkx?2'
    b'xZx)Bguk?CUo@=+Gc0b(qVs#dY6Q(myN|ivxoM3vchq;E0He9e55sMZ)?L+@DBiMh?aA$H4vx^NJzubK82a~^RhkkpNTIzh(p1dVwjOrRAIvOJ'
    b'L5)WjXo5=%S_-ieBh*{1=vI5<<m*q5(TRLwA0qi@{<EdGfU1Lfn|e-sT2`X;`diu{&#|B&k_9UkRPkfZzNnQ7+b&B_)z<&KaIT(?>ez)n>2PJu'
    b'yeiDPH;e1v(HJRpIL!H*H?Jzq+^7Oiu8Qh)En~6RV#IEvU4dHYlaK$rU*8VUH#kbk`m?`pX~=P4bha?(XcQV_=UR2V!b0+W%w?!6NH4o{`4_X@'
    b'T>#$lN;_o!;Pe(XMW5|oe-HWpXkC>e4?~U3qVp!ENNcX}W;Yy4TUeW`D~H+z&QPE!5BC6fJ-QhA(ys5^w`j*|fF~9`aD>XN`<vP`s4RAA)XB2A'
    b'qR`kH*53ccDsAcBdyX|^Ejn7WHO@ifh6-IJ#l!p{Xc}FnUMHo6H8C#jf%flI>sA76dgz<)0DR$3`Bfo`2`a0o<AyYC%O5@#G2J}bywb8F5b?Iv'
    b'82W~`hl4c?WX_LL<QjgUzhV$Wf{teQqto)oQ{Q;`&=#t1?dYYyzWwIH-6a(McDE{(dhARKP!lj`N9M}<5<d%Tf@!*ft@$^fqSKx{)LIHZdi|*<'
    b'k5OiSOWFmBMn_Ip<OeCOYxJ@QP|cNRuP6D3FZ9~G$wJ6snb@+P@;yJ=Mpt;~llM0CbkA=-O_4#!rjq0E-JvuLh~$jZj5AI;2((b1h(S;c)leA&'
    b'F=jF*6P-V6<s1jr#S}LWVWQ9`Di5<AObp8`;OhJ0>WNa_Xd*ogW|@osYF6;<=4tzwK<>)iwj~}GcsK#+CWe5@p&Y1Dq5BiVTGmx(v?)=RaZ&oM'
    b'#hd2CawCLKmj5=`HO|)4KZ<5x>})rC6?~MR==#Rjs?1>W6dQmo)MK!TeE3SDAcoYNVpQ!Be-cC;RbfhDQ72j$y^#g<AN7o~8<H_DtJ~@p!WN2g'
    b'_E-kza7=cz&uM@-YnwrRZd(;ZatL(u3~Ohb1zf!>eer2X$J7-isFZLr!^lfhsKpH|1z5o6N_G$?9MFkH9hvc(8v|}xV{Y~;Pw)9pvK$jU5d?;+'
    b'eMR7C2VEw{PT4x3o__F+wck~s^&v+1cCh*BkXoAqOv|gz#ZfBWf+n!AQo$2t?Tq{P9ZinP(%b|e)ihAcr`N0Nfv-@4Fuhi@VY@qd8KdoRqqe4<'
    b'kZh@vL6QqSd)o4rJ``vMOrNBw<lv(Lo9^>d9$F!|+e-{L>C&OI`-%1}mP55evDslZy7E+!W#XhLu0K)9Q=369d<A0BJUKFM&J-6i>+_#&MGA}o'
    b'v1{uFG%yHdz<b<TddO=ux*D-Mbxn>KN~6A#?hHy^IC{7B?zvCAN@}HL5oMPV6g!?)l;D_n%KJ#(y)hp5=PiP$1&;k!xmioqFpJ(o8C=ifu7MOA'
    b'l6FW}+m?)}dn+XxlPcV}Omb}^S;<;@o|7tsNF@?>$(m;Bkru?j1nsCsleuo19bGNjt*-1FZJOp<$9&yu33xXyEk*b6T5nC24#d;|b@o^LpouLO'
    b'-KSRC&&~lN*hMeDTp>n<{#h4}Il2A~lL+7=^7_U<dI;Aw6<d~_s}!n?Lng?@uv(Ix>w$9%^imqRhsE?Eh+a}Bg+(tvtrHRLBXSSY>*tTQ2#taH'
    b'3t7j`2&EG`ZayTDi?myMDqbVH#>G4hSPi6RE(C457560yNbwmCh&^FjH$E1SmL;)A_6CD0GNm`Hd$qu!h{!`rf%1C2xTPRSD3D+XRz~(I$vc#W'
    b'-hu=@G3e*Mp-*i0mGrdu1z(4@tj-d58`>K()W%+20}2w2)mFs&6x3wVF)pe%-_q<z!@8ZkfRzJ?k5dBI&tvMxwWdm(|CZo+-8Xpu?53uWCd@p>'
    b'Wn;n0-UUvQ8P!8;ElbjnGsQ?g?uS<V8AL!y%<7ppuR8;Jc6*^EWaC1y{6$O)7bTokZy<V$jS?=#5sO7>t+9%HbTa6aDEihl8(nj(1kXgZwX7k$'
    b'tc}IONFe0$JOSP2eIOl3EjjAR=bTB0P3=tV3#QztR|4?}I}_v}Izh<XX#&@JRW{v_H`ewj<0_v$8abOgZ?fA*RJx4SO+{giQ6xbHoIdZ?w;sha'
    b'Z;B`hU;UY(&Fi7xOp@4PhKvlDal6z+Nm$H%r*ACimoYC<9A{nfC~mY0Anxr@e(V*wUV594e)MwnaHY~Kp)^ZG*7EQUpL}#Ser)J4+~5$RJzD!-'
    b'RjAhLU*4=Rpw&JOLOP{i1sZr1hv+Yvi?t99;>`jTO2Kl<xv!@UWs#yH#<CEOSV4%R>r%;b)bJMFSh;d=$2SBbPE;z%cgGDTjOFt}E3xLD7iy_-'
    b'Pe>MEIj^8Z?St}dGX!zfG1zo{PcvHKMP3^<I+RN+CC2uq2*fne>~091VZF$X*NHwALK*9EI?5gqdSBfcz5}~w`I*41j)pU--N=aNw(Z>~!rTfg'
    b'L{B?h6VEdq;%~gtT91-&f=!%dP3=DVUTt1J1q070rTof5Oh^tA5;l9VWEPI<C(q`JB{1zNrJQlNTNlvmGHjvZuo`a1;j=jqj51cygXfX>U{_&S'
    b'fpu67Vf_BJrz+=(!$|3kHFX%6`qEz3@fb&7Z!Hj&tEGLQqNdYE2W64?8-I9LI<C95932Ed{gm2`&MrMW*P$vFQY<D?@S=K)`?QHIeQ{!Sb3hbK'
    b';T!5Yg$s)KKzoOJCCMZWgesD3^PnZ5WwlrWK|$up<;F}XaJ<db;)Fl%%WEPOA(Uxz4YS?SM#42%Hd+q><sj|C9s&5F+9atOk-1n_{@NRj650qc'
    b'Sk;;^Ya}E_hAG0S9VTBTHJGqp6)$?Y#+NXnEOwO;s=j{qYQMN}>N#U{Y0D_ivpJaTmUyh1R38q3j<iz9{-fS1Il<+v@FlV7TAXy`kGv?=+q9%c'
    b'*3Mij+fuQtbG&|^u%xaXDmjJj5syOQK%Z$AHBIR~&f5h&R+Hr`kr(~<$3h)OI~Gw?%(Y(O0Zz%Y3N|Ml`6izDx0>R7WsV$8v`CIDl$9|l)$`7K'
    b'*@QKd3I$pQ+0u}W&0R>B(U8@HJK|iZm;ySEP6>^$3<G}%%bNF7s^xN?I|K0jTl0@7sT>#Lb07P&*gCIPO^C49%Mk@b?G}BZxa&7A!mNC*N64c$'
    b'k~ujhtEQ+cjJ4C@!YVw5AqxvO>lK5TNg_;OZaN9voO`-}s#~5kKftg5=qW@c$)KBin9)3=&ZKs`14frJPb8mcF#}WivUzHkC~Dm)>2sI(<JaC+'
    b'i`#W1_4Z3^ePgw;yg`vya9e@>xC*q2Ak}!Z7F{iUrlZV`Vq@uNdRjG<H|;Ut2Jg#<7_q{f2Kc#E<~<ut3LOcUTTn%+L>{Mc)I!C4`YBdF;6$6v'
    b'&@5G~Ur+`?fZxB+E*?<pOnp#p;o)xH0&f0^^d9}n#!Zl;(9E|K-fv>fh}N2{F_FDwwLDSqAZ3OdFV+J*c_^?^K?lxQRCCu47@j}0yHs}>A`?1B'
    b'5G$!N>gIydpjd8{NGT34u+us_{c+-T8QnFh+$s}hMUFCT5{_Fztsh(r86;vV<eIv<`CHKo>P469LiccqeGH&v91jrr$}e~KfGA_<a7rwwwuOda'
    b'!65Od*f7^d?`qM<K`d1&4*+*HhN7wwTzL&aY5c~!?QSG|ed>VAh28ERZMCIfc$q^vJl0F+eM^Nw_rk#ycqRqql(_Djmo4AjN0;UNZQWGYeEIhL'
    b'GR#y<Git8a7xq3EuQDvO#?Mw8ph|O&4sE;20{>Gob7Qhj4z7|0{@E{%#c-6a)WKDr&5fPL&@%hu?_@WP*jcc-g!z3}H~zHPM<?C4ScNMye{ALH'
    b'*a3j=H9z(!z`NgV-(W1Fh?J$93+Wp^x!M{~1eb5HEP)=X&y+H&sCIO*;SgCV$3)TpZ@T94p(B0xJxK#)*i^#!OkC;eY7J$ssyBgiyA3Rm<((hh'
    b'qqT-8@}FT@DwLf5dc(XRz&DsM<?Q$TsHzjIVQ0)<@BH9!Ly<n5woj9%>+rNdK5=`NLB+?FzA_XDd0<)s7yz|=rJu6Y4{WAwbg_RnJdT+{CO+j+'
    b'r5@Lrnre3~o4z30T)5^C=uI{Gp@(Z5b(6)Y26-u2>Nkw}t#r{RGVAGD-}TGp&H@Zih!|!~+Sk`dEO{B)K}|-re{Cx$I1FL?D)@^;1<A@}VFqaS'
    b'H_w&xl)Nuey_l}a+g+l@U>8#CQ<o1Ho*-Ush4u8Z4e@LPtT{GN&TSukJl=br;+yW|St`}{Rt}wf1>jRV)>EGT%R3$)an?|#>h#PY>}3}s!@f?n'
    b'{+MG}h%L&297u-}*ria)DlUfvaq-*<@puY9L4N!G8=H#Iedo|{Db`n2@9J<Y=m~9J7E|8B8+#2|BoKIPF|VWq>|m&2xA&qz!sxc_!m4AR{zE)s'
    b'psQulvdL$FH+B{^bruiJpXjU)xA<~kN3?lW5L(_oRc}H3SB5(<!ctkjZLemO^6@M8(=mPPhi8YvRDkAa-E-$k`&>hOKVx*(W#z6a&1_RfU+P#>'
    b'5V?InWfR9bM+f8TzTD$<j!O$o6bD~?e(RdnAjP60xiA1*<gd+lSh&u3JeMn909^+|=3IDjrM=yQ#&p+YCVF(UCSUo%+mBEI_2sLSzCL*8+$95D'
    b'*=VzWZlPkfw`Wyt7$`5#TcK)jYnGWEWva%Y!i;6Kn<`8D;OnL99((vZ0B^th+(LlQz1J2qW9(;*AeRbN_$Is~=5-b2#`JD$5V8!0vJp6=xFwt+'
    b'7KmojaSa{m-&_8zuT$a9Oj6N4^u$d&&FScSv8C|h<dzjSZZRq}6IuSoP{0U9Wjgla;NKc`M<|I#diBMy<>&7_e1fWyk3QT*O~FsSTD4p>f?evQ'
    b'=xn!5-Qde8u&kck(C(>D1C7UA95ZAb(OM}x+7K9^$^%(-`K{cQR0s~YEu~7*2U~7aQn?gmX72R01W%4^`^-YNu*h-$GF{&%Div$f4;<?B!Ij0I'
    b'Z}`=sEkX|Dm6@`auJLB-ctb{cj!;Kh>hx8`qcxO{YR=mguw?Y9^Lsx<t(l*Fmm<y!U*42!3Shp)waDW_UL8|s1oxf{xc4%O;n;fR17CXro_zA2'
    b'6VC=b#I735PuDS-FANqGu_OvRTJ(xI+<RhYK^n%y_O)%maFaVHUwPoY-vd1H`m?VCOrE^3JDtAG;}=r7Q;4^2kvd*rn(wUK^;2ro==~<!*#?g`'
    b'M0xUX&p{2m^Mf-FeE9)7Zq4IVNqJ;{uNM<D%}kPRS`whfucEACU2Lm<y|SZwaLYP2Ba04aabrgi?wKgu2v1Oh@q5P804MGpt;I-bjfG9^(E4}#'
    b'cl&qycl&qycl&pf+pBGFaXzXSJHpvX!aTT^osqu78SP0)pvT^moD-ao@(AV6Z1_BH1p#hamuw$*kI%fzVo!ED?|c1*qwVQF@q>LoB^lI6C*vVm'
    b'^+buEy=vx-?x0qjfaI}z|E~(sm{XWiM$z5B<)qfav9P-=S^xjsl9_keE+?JG2AOZ&aKIN{x$BVw75*(uJ3n7bb>CnEu#qg>ORmR6j%wvb0qjuv'
    b'pMN19IhE@8qIaQ?zNK|#a`sr{^RotGS0rhqKYCr-R7;WLhpm6rUXzn5*DJFUx-mW>hel2}_P*qAXTEpC`Mv$sFNuX}mwt7|%X<@Pe&RnE1z-mG'
    b'`08K(Q7fWSJ%3%{BQkVko&)pKhAl~+)-|(^dVXR^+T4?F`Q>jV#8jlL^#a~Vo5{$tkmpH$Va<Y>cX2bSZ98_S>@Lw>xO_DoQ&#+^6uBbKh`k%z'
    b'C2QUx?N%pz2xbq)alH9nv$z4svMI9TEFBRqdNU^6NoEyu_sm^d`fyU@{7XNRaymF+j+i*P=}UBay56;!$^EQsn0b@CCi&a`OQ|}WZlC`6A4_m;'
    b'x<8{>f6Wv6wfPcFOXsqEQ8s?FMezLY&u%fNfJw1`MW7)d7z9RPoBn}XP5Wlv)K^NTuK~REE9qB;d{iAR-o!JY^)g8=Wy`><drl;OVV9@wOm1Jh'
    b'^=+6(u`Yf{CqYu;bajbc0?8%81Jf=-!jF5RKl|yvc}as$)#Q>7N!C88pLvJz>&Z)b>^IUU|B=QIZ_}{gW)oR`xJo^<(A;zal2GflXFhV2*q%TB'
    b'(mhL~KB(;0Iz`(}oS1C`zd^j*FQxl?i{;<NZ*RS2&6}gES<QA`{X2yfW|SDzonVvlsvdknavCeRkBaGHBZ;f(#G}6HO%|!6m>!Z!ZZtk@PP#T{'
    b'dwHeAocGoy|C*IMGyV?2eN7g=^dqN88Jg4`qbJ-oS3Js0C-$1cBw+sXeaWfATRt+d%`xL@@|IDer7uptW%aYt=STFpp#B+u6BTgjhZP#BAfec`'
    b'2DC!bqlx2w9U@75`8%6i#cQd7i%i))Bg#j*m!IVcOHSCZ%SXr2m(Lly3=$&F1pS;-n{k?>s{EgDEj-u>6bt-Mqc4$@d&QJZ=~0O@_^|Lan~1&n'
    b'_IK8bjF*s<;C;~#u<S;AP18-f&-9Y?Ev1G=aS-Hm?OBh`YDLN556oRnbmjmigE+O`bowBZC>o6bk#~y3w<zg~p|f2l`qN){cg%;M!PKbmtL^eI'
    b'X2}k27Sv|Cq@>^tO={tARmCwgSAWh89g^6k##ZB$&*DqnaPOII5j#^|11meNq)e+v?6vnj|80Nbq^DHv;k%?Wi=@i8*K~y0>744Mmn4Frl$MmR'
    b'edW9320Y2hGCjT&PVl5Xntb+J9g<W{k&|}q%d~4x2Z<wQq{YFKeiXV@gr(E}%(s?^3v4x}9PQ<Mu8OL%f0kk>%%XN(GEkVPbY4vAoyD=wJk+7h'
    b'AaL)rJV>z)N&L53C%rRuuW*j)#qn6;oAbJRB}GuBon9_F>X%-XiVd4n6Ys}r>w6#0W#G9-QolOU-L)q5H&;bFx&8Fkv;C8eVYp*U>Q2PglJqw#'
    b'9p3g4>~Xo(MDH>tZol^L%$9&`ANKX`I|1<}I!#I_yyHE*<H&-8aP+CwN#o&%ue&knxX{EvSqDkAYCCogp4z$ajOOPPqxp@HSUYZZ>8ly@)m#hJ'
    b'NHyG_thF<9hxbZNhR8L^MqhCCJMG5nUpAwCt8CG+$%@ql?7gmR5)wJcm<^8ikeL?I%u&gw;-$!m!glMn<6Fi`);aFKeRmTJow7(j-Kw0?k!ePR'
    b'%CfB~yGyjqcdA4!Q1Q_rQzUu7zj#X_0>Pb{%(f18SHxS~7vap3E<%U63)m(e9y^lH%LPhAy;i*=iHn0EGbau_sW@);zV3-wMq1vwt##R^Tr2qX'
    b'XCMbw?)FNhgk*-J<@lryu6%yBNV=|-y!Obgpk_O5*G~EQXl6<^h|Aw=Z9ukM&$6ksn!$msd4*k-0kZzyF_Oi?E&K4KRZ`Ds>crSujJczfJE>1v'
    b'!WBoR|4fCqvEh!fP+|6>L#Gxljj;jntCiH8e`ryct>6%d0lXO2{-A6zNs##a|CLJf%)MbLwmk>#9wGZX;r36^R{$O_G9Pw=5tZn<Pnw`DY?4Nq'
    b'IwB6d<G!l;(rB+|+1|2|cX>Gc9y=gF*7l5|HWVzStHeP5JHF4T!W{r>#g6{;OX={_xl_8t=IpMn54Q2_nZc2@O$I9zo3v><cxcF)S8xi%7;_9%'
    b'9eZVL0mk}D2JZj;Q@toKU8%!08%kSmtvaJEoM=-mz&Of`3{YBO3+H7db5s!!QwA{CgqqOy{a6R?<!74eQEV($2lG>OYwfD?I9P$V9!__z?Wlp`'
    b'PIJ8%w0kc^(s6zAe0atj4BfnA3yD&^*^LPMllQ6`#Za--DxNjlKf+R7<L-EITFVfD%u>FBg|Yej^To|%pGs5^n1MY54r(>&%CMT!&tGd6d2>eU'
    b'=%WoyHMZiasw(0tuvA_!L0Sf1jNPW|_TVOD#`s7OK~X84`zqC0x&Nd~)Pc0A)n>==pq|s_knnbow$88&N@GK-T~NDxwBR`Avjl4}>IM#;o+vs>'
    b'ncF8n>7fw*&iDKGsOa0&<taI}KTlX(mIM0Ra-41Dl&chK8+idHJVUWB;?P3Up}f5<OHSe`vxB+@iWu*|RnU$miqo31<bBAh@fI(J%E_MI0fvgo'
    b'(F{D=&(%c4v#tfHD$~HrYojZU16({b@Fjr1{(k2Oh6tu>a#I1<f2PU~L}+fAuXf<E>E&KR8I5zIUp{2hfX6d}HXbj1cn4K4@BYj#fN%b=Z%+k%'
    b'yP-sPUF}J^xzpTOJWr8Xw6c_PK{e~ZlbwcJb(AlTj48op9lG))z<;b=a)9>tMm!gfLas6tHO}rRyT=rzv=dh4#HfmH0h3#sp#VP9PJT?gD)M|w'
    b'KBLoj@2>zpvFw&HicoK!s785E#~4%8<~+W&bv0i{)Se!Z;bDd$j=8o_3XPGEAGLV`79FLolc%hE0lxO*m3!CH^)i*W6{nbVFvzYnR6{7;#MD5n'
    b'geX_#)?&Q!654&ds%k0y`?gJ^<p4i^b8IE1;Z_D(o3HC--pBk-4MU7VkIIM|NOqW7gP?a0T5X8zff_Lt#hP7Py@?vXx9>iFH#O^je5$*VqWhS+'
    b'F;$e*m91ZeYzoOU2a|ai#f}*)joh1TA03>M7}NEKcwW0DKEj0Q<wKDfvUfJg-6&ybc3XJs{;LPSO05_k?)z;rcbur2+1D+9O?F6q`f}QhiW+Y1'
    b'uq!gDvH7wcMbC8J)a;<BloBRIyFKkr?PyG0JNmoHFdK)38Kip4W%#7r`ysh}T|R~GAAg||-#Zhe7jJnATvQsa7u|me2c|Gfp=mgi{MZM7N&J;k'
    b'0ggM=`V1xnn~?CX-8RSRUjI_NxBEF3dE@!y0(!BBXWX-Kk%R_Hkx%~mFJVcmwxt-WCtxB*YWCeX!>-Gib=Pla9K8GYsT(^ztYG$2plL*7_@8x='
    b'+^}6<`2m)s0^wUpKNg;yanFi_$uE5Uuj*-6M~Y4vsyks_$cY(uq|LGjmHQ>hBmKC1NH05UQ=WCBRRZUs`hfQaxvc+UyK?q7ViAg-WCQcV86_*>'
    b'ff<8(@mDwMQ^%EpaXu@$ajzZWIJ@xW;u-K*TnGO|)4Caf!c8m;_s`t_&$KUn<%1x8e)@+=3U~E(`45Ru(~Zf?_s~0x<daBEfQ!X3s%|h!Znm}d'
    b'Pc%wgT8VjngjM%1win;|!(sgVufHr`Ar_xOg>%yriP1?VsfyjQ(l3gZS3Z<4raqi0n>Ay=>Gc<8m|;7k$r&oYcsX(ZM|t<b33Bn7R5sGT-l7Zd'
    b'6+hp|OkR}NduQH-#}Qwf(Z~K<uJxMQm3I=D|Igl=$H#G<2ZG;wb@qMVXmq22#(m#6K-?ezf)_}D1V|9P@0%1Qks>9LvTj+jB_Fb7TZ-+-No*_5'
    b'=_Hf<?8I>{Z#Ksyp3F?L$!=z6_cxo}?CfTKn`HKVud2GMn`m^?lK=B38_nvjdiBolK8)XUN0hU8ww#gt`ad;F+AUjeAF6N367r9h2w!^nD;T)|'
    b'FI_bsuu!M*FHMj9H!iKDlb!R8U;0}u&Ldigp<)aTR~&89%lvsW$&sqX2-7a8#^M!M^`KiQtVn!RXoS}_AMp2atqp?Hb2j&`ivpNZFnsVIB)_>g'
    b'o51&6jt`%m;bFMS%~<+wDj^qi$)ME`p|`Qmn%2S#N*;sNNx@`A`^=wH9myB;zxZ#bHDpqBB66sOaaIZr?<y45dVdHQ5Ov0$A6+A^+BcPZS6Vcm'
    b'-go{=)Q)B04*jRMt0;e@>QOqQY2*skm0(agU2f&CjX{aDq$F^Z@7Dg2!|LWsJZO1Q4eKAg{l`Z9M8R43&u>|8U@QM?K69A=M9xUk#g_S34h;?`'
    b'2#`R|M15%F@X9VdG&Q_Q53@kcc>O#7x#%wc+$-Uy;h8IQKl`u%nG3mM1|QoN)PK9%d7!zQs?}gM^|t#_%kbsH!0DUCZ=&X7`ho7Tu*H;p?MQTI'
    b'^Lx*I@$Exqed?`;AIN34bnR8}q1$vgyle9Gts94i=fw4tJEMgD&`9F14&HtS&>FcV?}eJz><#bzY0>w-efrP~pSqt~|E0vCCFsAQ-~TUph$eS8'
    b'kpkbF;Ip6GxBlIG@9+BN>gDMv59mpPw>D}PMBQ2V?k7e*!O(s@xV2?4r=cJIbJ1pZpPT%t^~Lv}nu;vlq^c86U6be<{Bz{}-WKe)KB2#u)2y1='
    b'GXsU1UBC0-&c?P&>2IBSwY7F40tt?*Z?(E8x4wBE?rSOV-S5A&e7<8j*tU+LgIi_1%x;8_zirW^9Dl*reeChQJqIqHdhO2S8%s?GEpYU>UtWSb'
    b'^0+9Y>*Kn1*9X*PYT-=AU8bNsQg-F!@VxaI$IOYh_Vss)P*sP;%3NeBb_km!hNi;A-~&(H3k5ROXmITtZ$B+8wY~8FzB_hW>BanmwBb3pyJ;n1'
    b'1Delm^(%+=qci2bEeB@~tXChqv~vLd%WqWGB;gNTzjAgIyZuxjLF+*qbokMOOcOwUenU&Txdq1E{_&C4ZAzDQwdG(UeX$PeD-SpN8NQmY;3_#x'
    b'HO@cw5S$M~HjDDvXe_MT@7sRxZ0iH!``6#Lb<sB_Al5CCoBwT%EcqD67}0jd$;{nYZtqWinC6~RH0UdYM*4@=V`agSou@W};l$Y!@ZPE38#QqG'
    b'Qg81C<a(nc_1LXg`~P_XYw-?oPWZjXDvszPg;Vki{?_4Lgu;uHB;dK;0$qDf+*pQhOSNO}9(II6ljzSytjE`<QfPQUZ=py_Uj<I;T(F=i@8her'
    b'*7W-7>yeGmojZFh0Xr{llx_Rxjo(jV#ph$^F<uJ(`IHe9g_HXmpDWl!11_GMbM#lpq$^VHuS$ksM||h?0F1XZx4m|X{TyojDkgxsQrms@HyCOD'
    b'-~XVUHT%0?IK6~&`gDPc?hI;GOI0jNw)J+p`XXW@Na5zUs=hfo7{cV;Y7C2bgHO11JIyxndoINF{bCn4|JRf!3o%u#?;knRyd8$_T<YVQE#|oT'
    b'_QW6V<Xr6d3g=-wiK)IDe*y3dKlsMC*-`D?*s~G>*x6$(pp^|*bh=kuF=ccN7EtBk#VX0rn_P|YBPpKY=hQjiPH%h);I)r^=NkaO`Q0n0r`cv+'
    b'J~-E~d8<I3&VlhDoSY70u%QK}rrDBo_;&T+j!Yj!jzR3a_`>ZS0QYA{8DFwWIvOz9f0wg;v)Uz9-)<WvHudUcE9MKK5bd!iF}W$ddx$NB^-1&v'
    b'mq@!~H#-A&AH2po_q}i3zK-nTrGrAD)X*(M+uLw?1D%>)IKdC&_NjJl1@!bkx10{YgUP0`V_w$mPk-;?wcQH<BL|M|DA4S#!+ot)QxIvc$9U3C'
    b'ME%#}PA=@J+yGY@oL?<t$mQ9|_E9#s;?5nlwQPA?`Zwul!#Ar#7{fhR4-#d^Ivx~68A9Ijj&hWTt0S0KhP@=-)W%Tv(EHoZ0Q}&0p1t>gy>{<v'
    b'y0B_m0D*#`cR=o#W-~gCOPLxZd|vSG7MRe#@e(Rw@)rHqAo^z!Vw47`&82dp2f|b_qI5gN^ai2Ca6xtx^4Ke4hAv9b<jRs-RS-hNsv0s6&wb@O'
    b'Z6rPBIaox&h|p8<!28;bXZKKki@_pBc+G_j)=ok-5Pyc6G6FPjlC5k4FGXP};yR$*P8^wETLfzw`W0gY3JF48Fk@Dj3i0ImhL}i5ARwjohxMDs'
    b'JJm9QM5^@53H;1X7OnxwnoAunAQgQBr}WE-GH?o6oiR?iBbX6eFnKb>iNV{p30|6SEYH436l5x98L%;x@%;mt$*GkoG4XCgR^R-BO!S$Y7O4vw'
    b'cNvMNxZ2fD3>6A5Mw#WW^Yo78ZBnQOq{sD3?z54(ce0K8B49DD6(agQGBG+Sc2hW<9YIGeDKk;vT3#I?^Rp16!Fg*Yf`AHswhsDiFf3#a!r=M('
    b')XbA+HzasS2o6XhF=>f9ED(~s)KFE}h$4Wfmg#LB5Pcv_*o~P9yevX>*73ew0)IA1rymwuz*!a4?o~w#q_Ra!C3?#Xdq<6%<GjFXMoFC3B@>;%'
    b'yQCa>%`Ialt<1`L1%aPay-$Mb09o-GBibpDz6(mXk!89wk+XX4NySNA8P61{OrG{-+#plc)@l&lnZ1j?5LsvdMHqdvUiT`b7Ajlht9m#2bY)+Z'
    b'Cpz*UvRO6zF~d{V>z-?b(qPwrw&doFskt<Nq1koMn7FQls*)X<E$JR~GX$66ww45mGRDkkz#^xKtJ~Oo(S&UyoFs-8MP5%IfdekXTHHV}0weQU'
    b'EY)MeoOxU=w^(OaD2&G{TXZ!_+&1Fdu}vQk+azAo>>N1Kw{YQbuU7Q{q^NCJ%J|z>Z9}Yc(AaFL#Wu-DjiSJ(YnvmfCZhXR#RX5RQspoVCTusQ'
    b'h}CZ(%0O8T_O{|)$rcx0LB(6P`<0SU25W$3n(~2_8bQ~dGS<EN%)Qlk9IG<V9u$B5mlws~UeL$h5%MjTE%=R@V2rmlY3w0Enm=f3&FqZMu8LEK'
    b'K-I%Ic;33~x#Ed0X=Vs<5o_#Z24u};+x>XRJeh`Vyk1tOsgy(Tn6{(Z>^&F|GQ4TndCa_T`@gjF>DxUE{rb}zE{haWeMU@>MckIK)@9h`KdT%)'
    b'e9JaJs*fPoxUe%0=Aba`h1nOSu!EVDq*hG&L_)?!9k%D3fO3CO5=Dz%J{tCV%V;yTROo}UVR%P2ndJZ)W3tjm{GIyRYYVjt`m;CY+pyw+PQ+Jk'
    b'r&49EXLXvVgq#f5)*5)w!t1fCW%^WTj_8?wc{C?#V`AL|#L-}eOw)m+ssBFUZmdRrkF$b>7r4^FPNZ3rx6baAl`&`S#*4Q58SwzoSnu^$?*8dH'
    b'@4l%1^XP@iZ40Brzom`WidfxgSvP1lYBrOZonRNZ`Q3OCS3SooGbk0AI|m#wh9`i7N^axStGF{g9>YVfR%}2%-ym`ef}lW#ZGvTMU5vIGgcc50'
    b'J`s{9iBEr1L-_W!i<KE%(fHVJwa=>W8_WUHW6MSHe%KfSVIxRdjb5;|6OFl&P>awi?b27?CJKt(-DC**GI1nm)qp|8B#1c#FR^5_tQKO~W!x)B'
    b'c7{7Lq(~iU@@BXwOLfCSjlRmFT;@A93j4Lk6bqq_j$f)bZ&eSm>X#0z))=Hu7<3;~>Q+%(_Cyf7wMqN2mi0~wfKIPa(_NmKJY2+tq9<Q*vl|`z'
    b'ji8Pw{@Cj<&J1HArIfR*!`K-(==y4XP?o4*CG|wd=YrLH#I>Vlk1=A+CDyDT%l^Awg*K~)ENb7>FxG%n4$bhZdB%JS0TMHA?ROKq<+%257xLuU'
    b'Q-~C{hk{i*X-MyAR{tc>L^yMNiO6`iK0`wjv{0X;F=>dWEp<?td@O1;O?f@ZF>-ja%v0_shFtj;^+Hc5oMIm`Sg^N>&>p*SFLkipu~T346*?Vi'
    b'q*Xev5s5QWuuCxB>9PbOlT*e^24m&p)lQ$jtlOa4O8P8@xrd3Z9^szVtQ6=dug#2vEW)rskt%Z8%^i{jNSAD^R@;6i3-$KQ>ir8qr^L|Ds{TxJ'
    b'(&B>^kN%n&QF5442FjLThiY|dbJQ4?eC2A;ru9AKnhwKZS?|GEyO6Lv$Qb8b6=e>1wYA^WuWa%xLrtMyQU#pz*12W<8duWqB@umUTNFuwTCdU4'
    b'xyZ3JTuoQ#$D(S!`7X4>u(nA3gUww~Mh&uTZx_oQ24Qf_PI=R1R-F|q6Ujs-Z@Mc{LzMlB&H^tCZad1v;p`MxO=OkBc{ACfAY^HeNC$#P-Nv(a'
    b'aLR(D7@OMSWs+lK=HAImvvujV%36Iky5_dawtBmE;Obg@Y=9As%WOG(%$F2nZG1u!sd6`!>-E(NxdxM@Zq%v0qPu>*IW<H#_ci3)W+DAHujvDl'
    b'&W6K=OexJ!5U5|VCLEC(<7v{3MZ>zv_3ib0tIwaQf6`v5&*r=*F+SuU)w#`XKa*c7i4kBDORc8@S3FuR*jxK*2e*f{s^M_IN*Pr5s^do22ytYS'
    b'3^R#sj=eL(?6A+SiCldlwHm9S$TSeka{iT;TB+=2y}@A78pbR4*^NWxRXz128z9*>xaXCx-|ZaK+n%aVd8CwA)Ha*dUzdPPwD{z4xjB)Q_|A63'
    b'j;e`1T|~zX;@dA88X^J7Y$zw*h318?B(o!tq1g(=INFj@4Ow+>G~%l<KPe9T%i7brG}7d8G+XT%dVS=lesI5a<No8i{5Mdu*b~o$CJ#4w+N@22'
    b'F`6BhU$&<=XaSWLZ_%C0LYfuw#LCdOMemksg(XO2%{T1fc}GT^l?8GOyo#af2(<=VL!B-|;1V#Id^Un|SU4E;B{RC2-rxW7zfWEJn;rV<G<#ev'
    b'o|wUDw%43{XLg80w1%zdC*a9Q=bGymdDEm`%+V1LXt5@YpkGU8dk0C<3jH^9#0Xm3jYnm#P%bKV!~M9Q#>@$ww?!pnm<;hy@i{zFd1lY_Hr=QO'
    b'k7(@NCx8D-Z(dF9>e8F?ME@dDbF(sKHKvVmT>j~7m)VwRHKIhAye&o)w=oFOP7-acPJ;~agECR>(x3IbEm_i|)S)ksvq8KAR}J16`s-K1$6AQt'
    b'9p-k!sLM%>5Zt?U{R5rTWL97M8TS)|LwAoD=Xva~>b73rFqq44UjC^sEZluDpx^ARtGCv+kFo=|>MF<N#7yR3Z2iv6)YpO#%2>1?g4#{K%LVs9'
    b'Rb-Leo>_D-&Q6f3VYHfj6=yfbrq9maJD&G|7`GmPnjrz)UTsDdhzP-HEAIiubJH4blOg$5&!ID#wBBhl-yQ$3{-Mhe_c+;3$EFu5+z!eu8A<rf'
    b'h1WayY{WGLE$L`O+a!+Lg&K?WwkEz#HfAgxa1;7p9Ij!j9UQ1&P5E$m{hR?IPS~lAs`Uaopdo`2j~c`c&-1y~O&TW4UWzuLF384@?aGY_eCUy)'
    b'L$4g`^sF?!xW1bDQ|MLWuHiJ}D4*sYeTV%tPTb|?GFIx+DAI+q%Zprq_G)KCv^u~gV45@hd1b2?b-JRY*0rM}EQA}m;Llp<J~jez+$IXrp51*j'
    b'A}5&`B$$^T+qRp^o@()!APXtBS8&XZpgqYWUo;Ar6jZIwf`%jWT`hE&Se){9P1ahV7Twv(l{S(M<NV9b>na#fd@iL>JAKf+x@Ra>#xQTn=08^j'
    b'V{N-)uiaxZHDRLu;fdD)u_z~z<_x^bbf;s$cDJ#GjjaqKPGro#lYU-9GCCWP5_fTb15InvnxE{!49PYs_W)5HlHZeH2sUVO!(O4%L6LPH2=dc%'
    b'RVpvTathCZm#x5`zfiETK0zzRI-SI9$0%Y?L((>YTV%gBcOpt51U*3!>Izv==l0arUVpr~vWB!-*5qV7#l)a0d#^1!=`R!ABQYcTnIYdJYZHj>'
    b'v-bBub?sc`?=&?)Pz{cE!$kEQ^n8Ph{is~AAM$p_8QT0q1x5RpE^N{Y+5ScX+#{ZFdq6a_N9S)f@$A5cf6cUd#N?5&<M6|+aELpskhGi@+i9F}'
    b'>nb6xY7i|Jk(c8FO(WbMxo@!`R#1>uzw|_brf_Fhig@(vc~FuHk!y?%t*&%%<hNo>lCe+m^YW**m@MCE$I$gXi`I1gJ1W~GcDW1XS0zLZJ@z7`'
    b'HTAQub2849_J-j?W6nZ-TLTS3OaC@|u<S*)oRfDPFlTqTPa_WXa<M(+ZRgf#FE0;x=JF=3kW?Achf0S?tqM2<yDJG7ohN3oQ@V4$<>?7tW#eWO'
    b'9{>Kco3sMMv#3p_NtM`|@f>*eG{b)9%fM@Rs@hfys#gJNsAgB{-!i5m35dfQf=+PqdVj5M#m=qu8BNkGXAm|1Z2z6D+S>S%_n95@_g2Jxa|;s!'
    b'BM947M*7r@N&+Z7pijnTk53iL*55HvEp$k3t5DhQtN^RLz3wZ}f7srLK3+`dWE&{7r)geg65q>y%Fb`yW>r0GutQF(;EI6C-R?HJkGQXN@!{2T'
    b'eUhbLOWa}MlzIQJKGed=fGAB{Le&Z#FPp<kAjAR->WsA>=PBvtj&v1OZGD(B)ywNcK2_LTjJ;U&qOq8cRH1UBjtjO=Ku%61>Oo}=)GIhcZx#wJ'
    b'G;SUjTZM{KGrOUNJaM;)q_cUeX}nI*ye|;DwP>#pHCCXPv~WDA1++PYhuX~n$>vO#JC8bSvoXdYcvB%JlT4~3bxAjtR6zf&meh5pe-PjoVra)Z'
    b'y!+uc9D?7HCM^_1k0;4{!sgBYF^wkcOr5o2e?M;OW89JZ-sT?57Du&MJ}P!dvWJ`jLGhCTSPNet$5BQI@_o*@Fxt<We}XG(Zhvv}K_$Y}qL4Bs'
    b'd^ox~xxTd$j<Ctor7}*zLXyU^jd9)0r+#|tX@Z)z#<Bym*Mm-B{wQnrc=Y=Iy7dJ2_|%oYadhiJT{{ylFk?P4`>XJAjpt{pK8hc^zDlbY+TYD1'
    b'2%5IcfmBwzD*39L_Bv~}H4cIt709O`e)4v@oDJfn!rydiNx<sX|93qWGv50U0-TU!t6Kn~NaL}v9`U_4_o^1^B5TIHTDxLF0mth^G5#~Zv-K<-'
    b'rpef|k|Kz<*T^A|#3mYt`%1^KjiGy~8O4iga%tSns8lajZ-W2nA)SLml5B3Nc1R)Hd#7=fY+lw4XENQZjSR>68tvm(JBtQeoC_@mdP2RI&&GRu'
    b'AXGUo^zR|@2-|o~sVP|Z3@~<}pWoQ-5<Gs%A_O5VoY1wCYf!CGPF;;CmNjr3sUf&4&6~cFLA|g*D}`A2MEEnFK_Cs4QVIqeBMzk&i>$B<cqR3;'
    b'4^y%I8Ti@X%FO}`yCtjQmTV5mX0c&X1zBo_Bh4RlajnE+CztOxJTIJbGSn|8Q39#>yCRcOCjUld%h0~&2Xdo>@ku*sS8DGpwpIZgQl{aH7oGcR'
    b'TzqB?<kRU-+pgJ$BMxghw{a7T6YkZ0T3a~c<hO+ysyOrW&LHB%H#eh-xo{%wZfUpP8)!c<JOYj3UHvbAQfwM$Gw{h~J#$fWBt~jTLa2A!TSwW^'
    b'tb=dEq1{~?&hXo?GPq^e`Y|O5u&^K5k?ouNU#~>#f>rJJs!q}lIS8{+DR>MPj<xm=_c5lZzn<|Cy(_Jitd+|==h>dM+{dFXZ=FKcSA%tw_JSv{'
    b'0}jF8UHQT<UBdAnI>NmtYUWyp)9kq1+=dyD7ye+=e%RkWKeGJH36CrMm<X2}K1dy)ANR0LU|-%f)Yj}`yxlER5y3TOwZ2@9rlY<y!+T(tB($dB'
    b'&b67l7r0}L#%E7>+C514`=fXOP810+Sn@`W&D~pjX3u4~_0;R{e5#hTt6|~zMVqgkw1UvknQnu(mj5@EH&X{PCyjwtYG)(d{w!sy^6`a2ZSNSI'
    b'sdhd4bZwulIS$(+qjP(<PfCk#0z6oEfV$hWQpQ@_$+p$Y+WnJjRiUQX;iaL-?pns(r(bmk;N7!_>`r#XPNlh;Sa`8%S!HZ*{F;X?d31HN*LDr2'
    b'yD3~bbN)rxJy~z>d+8GgJP?``IFG!yXZiF*>fq4TGqs=Tfv*eVw};OC!{dizXmJ0-Z8BpW<i$o;1KTv}6zWXL*EStmeV1TShOT_9zb4{HJ_qh$'
    b'V(o`RpZLo26xV9Jo9i~Mf<;s?5#3po{~cQj_ZuCnCoQ3omgMdaPSv%JHa!?P*X3y&_|+%xPu9%Br3rdz_x%2iP6eH4_Cn2g^GZKsda$gSNpOz7'
    b'aHV~B|Le;7!qq`i|AT!WTs#+{9W|DCqPJrtTpxkv=wM43+`Bh*fgn?O`={qL-%gR2o0fY}Z7XdNumEsmu*^{@Rj>oH(*3z}Ya$~FkyX)S$E00}'
    b'?r-WUA-zw!q~icoX;l=)$3;UQVlkZ12{+>=IbTE~Li-_5P?1W!h>hi}%)4FxtkJu`kaCo3M{&e%3NAec2t{VWDsYD@yol#<JoTFSQZs`iYZBwy'
    b'np7DSg5sie_jp9`2;|yPS&9cW^Uo;!DNRj<b%zh^V?wtIX?ZW(iiDh0R1!+JCmG)9LE<boJcdK!lu7PngO6%QmkprK-YLjtN4pxkVG+i~?=SFz'
    b'12)DHPFqu9C1lfBH27<_3Fiw}sVW}gmwv-(J5DO^+Y@r#F2<%ei=P{wY+wt5c+6d^_`Bd8Yp7OT9ROK@{Q?YE#AEzuwX|>vtCF!v7B6dvZyj-?'
    b'$ophmy<@!&urP*-?ef`+FzR?|eF>*&n}pV$srBV3PR3_j2iV_V9?olk3G`g|tAz#<{$G%7995q^gs7*Pa>p6|b)-;<D8@T&Kh^!%og=>RYc@^F'
    b'A|@YxA7lLnw+eqLzRMza)x;TPuBEDJwYCvNyEsN*c3bbrXLn-nyF84dz;8w-oNTh6MRVkrGf&3L#XTPB^VR#9P`ejG3VMD$PM58QcAmf6su^xH'
    b'HTr>jTldAa2TdnuP}Fj&OwhE5ozU!`i@3SUi<jYqioLhS6vq3J7#_AyZB<e(W6XAF|4Q(f!YXd75wu;O(CtdP3g*C;-3z}Ri4Ugl#e(Iq47Nxk'
    b'9rX}~(-`ybDQ8>EB?l#=MsWl-AVy<_r~mHOGr^$7FGHHt#mREQH3LeheYg#tnvcn0G%u$VD{hAF*^w1V<py)MKBs?bvv$0YR!}BXsgXa6z;iW+'
    b'^+hsrM`(<@wmE<BOI!8J8n+QAu`wpCt|I{{=vWwm>NtpBMMG7)$c<1xTcu7nRxrlIhFQwG|ETC-^-xURDFbnW1u`CTkgpYckeBs04=xN`PL7wK'
    b's^8XE3uG)A>VV}Zz-sH!e@5RBS@T@LjoAbdN3DsBsX6bul9Nw&b6~VOCMHvH;p<TsTlwhHE`~!IpbMqakNK_0<t_E>T%u^@;4}UH_cm{cNGS?5'
    b'8lq@XK;HuP_kOt~@j~oPTD)*qxkpi1_iK33)?feiEqg}dBuwiYgZN}a2UNPRX_Dkg&9UH*oTLJgNmxXR_?OQVA1ZH@p}v5Z`xD_p2_$T?sh`qK'
    b'JDNiD(vc!<O&*I3Oq_o|xH5EA^~=}RQ&MCUE)u>QDVOW1#CHW|K9&hJSs!!r!_jXS?>A9N4S2e2gwC=PLDt%QFnBadx${yTZAC)*wY^OPnD)sw'
    b'f#>VcW&v^NNCQrRhBz+}1$vY~^?f_HXrTRu@o;Xz%khdvB@cam)9$E>fR(9<3#1OVv?T0Dv(b(O--<K!T;Ts|YEW*p^NO8pHg<o1%kf#jaLJ*a'
    b'LqG+u7mb--2$-sy-d!b>JCkw~)X!|CP}g9xd-QH1;`-pA?Dxa+inY!${smhdLqO!9A$Dub6vM_C8Ec0Tn$3%VNG2T|<%VnRwtqNY^p(y!rz|Nk'
    b'k3&?vF$hTlZGtzcOOnt)>~81Xj~@K_qo|@$S`;>4^_vDRx`|lT&4fUap?W-us3j($VUK1^P`F)v<9dyXe5{|(U24mW#zYmwPt%Zp6k4l2Y}<R>'
    b'9c<ZFrCvM*^_oBI3%6-fW}_aph-^DOd#zw&K8u~LyhCsZ*6<2?+d0r|*Z^k6>IWe)j-oN)wJTpNnwX=xPHG=YR&Q5bKyQMQZa4xLx?T<VFnwIi'
    b'4MW>ky16wPC4SikhFKgfBn0h1sJrE+Wj)UOlk<IPCtKxvRk)y?V_UzyCn7g(yAqTgwia6o4pOCT8ZM}d8{AX-4ngm={;MtHXjJnpp}zh1Pi@vr'
    b'T~rYQBD(Th&f?%{Wiy26GU2{QM>L<<mf`R8SbG@`d<J*e=RRF*VqzeLW#V>*8Lu+I*pzTe0HtcbV#AetOvL2I&x9XWdfEHpt}=$Y-u&*v!vl+z'
    b'a?i6e-5U@o))@`!=^xKJrl`k<-bQ%!=`R)Q7leDDv95OXT2n<cvBQAR(~!QuL+Fx_jo%@h?gGaP&p4x)J(D%AKhs`rbGdAOEaIxA&Po&b7_9m@'
    b'L2uODjlWpAlt2~eOd3VCPyg}Oy=bizhui!v%M97q9D^NFglB*FqMM*@Y+h(Wx;66NuYb9F1>n8ijGKU)i<`AmPMs2>e>R^)Bd8+mfj?>Hv+>*-'
    b'M~P#;ZD;NC06+JO0^<q){ZmCIXiA;+Ij6?FV~v5xS&-;HI{H?;T$<*gYqL}3@LcC#yCxaV=tX?}#Q&3hawrjWxaBCDg`4bvYxzWE`n>j|lI9HQ'
    b'TxH)20}M6nIf*zRvi;%r=fU7(zMVZ2{pbFnwMSZlQ^(=svF7AcO7c28eARvM((0i)O_%p4jD&Qkf>18hGA7+$!_Ib$bzsFiuVLx0#remjox5t$'
    b'e=50(7Qr{Rn2kV>(iGqCt^aCIi|r^RN2;E1!2Yvu)_W1NdAr8<LiuCS?pQ6rAHU{jlYc31^U;V^t@0?M#X%iwj2GO-I3H`>FMn|o+2Fsa=BW<f'
    b'-7_0K$b^~Kmm3-ZzV+S~6VdflyejFr9JzK1<R~1CIA6bXx%{6lUSg=EZ^9afT?2jH48gu2vvz+vbI#?MU$)6f=ZVy5HhiCi8>2=2vu!*(>swQt'
    b'O?O4Aw~sJ99PLAmK;?t27bFq9aMXG5+4Mql5<Y0{TX=agd9)EGtIA*^fW$~m(BsYn(!zlj?{*Oa)=G9}-z4ADM6t&f`7WilIVZ++)vxjx#w}v?'
    b'Q}dBM<JFV<>3c_8pNHS9KP`Xyy`J;+J|=v3wLOT#==f)98ZeFzlMnvTREog4s>Ux=5zBS?ygdSaC%g(1t>rI2F5scAn@J)+YpMLk?wt(%cYhia'
    b'_6@zYX%FtWFCFN6V|noCuBP}PC|_HBF!6-v$dx80SY0cB<-P6Ap4u7C+HyTTl@GV<{29+@uhZJYF!^Hn?l4>#`~G(Y)GqFEzKSDN9DBppne1?U'
    b'9XFCEw&`0j9-ko`>z;<mj+VK}W|;3A@Ki%>)t^m2{dM;1tNYQb6dbkZ2K<b4v^rIkNs6Yw*nZe2z|gk3;iIjmm#&RAoVgaZ!E-|)@~R98&O20&'
    b'Pp#DK8f+YWs`12YFfo_3Rm$_nx4(iM&DZ<p8T%sc5?@A-zP~`%X{(7uRSk5w9m^N5rz<WTIePcwgR46mXPwV?oqBzH43<aG!K$1zj3<{m=O<fI'
    b'b5PM!{h$_{<mGcb8N-7s+}_NjCL5O9kg7v$XCK|_L;&<Y=DZgf9Z9{_IXvHe`g*Fm3*>=6`nd$SV>F8Kok~N84}w<k_=CQu_u5;h7-Lw?R=inN'
    b'%8(M})Jll$ez|T!iya+xm<9PWS9E2;kD6@8^BlCNC|wEkhXp{6ht!2&cSEu%$);6qMFYw1TM|!lEONI;Iafy$PH7sHvYdh@sq2v2tsLuHfttN$'
    b'h>m001vi8ld6gxiD>}+2RIN#>ako8p7^1e}R~TGvDe417G{b&?v8P7*cnQuqLB$|_J%};tW`s)6MPn$GkJ7vFL|sxOm7&EQgtpDLEbR`r&>Gw1'
    b'HsrjcsF={4_BN8{b^NXWQloR_n}wJwWRoxRU>z_goosO^Q4(%J9|ATljaFja&sjCC9QbhylO#}p;gvVVEw!=$S8tvfVfP8gc35=ZT=b$$_2k_2'
    b'yy4Hs|B9P+KMMnOVvHdPXTtoY`0?D(Fid%zjZ$=M7H*seK5hBX+lglC&0hO8L&Kye$j|9oF@0kFg1fapIyyVoSSLb5Tl+$Qpa=mGjLfv7Ih|zV'
    b'Cq4VoC0d0(w6$hDt-Bx7J!G<>4JIgINj<xv9hvWzDjNi9+F3hZS%B_#F~B#uQ{<_Gj4b!MZfc7p%o_CFxcGLMA@DEMR$`<!dj7Ef?F)>B(ZVAr'
    b'eESc7g;;Ud5rXauLIJ%jS)*K!HOpi-0XcUryj^Ajvw+;ZqPgvP{Sa0&CZnyAWaP9BT0w<OwBAg&0A^IuHe*)u7tey{gd6g6LSVGsvL9-M^4{>N'
    b'GPa<SOC54r`KHMvsq-?lhhOXr`Z!Ci!8;dplx554w@sfVU|DA`PYFZn*`XwdjI&o;*Q!NfSZ&<8(5Z{X+DnvTyT9RB-Dp?$$g$A8VoP9*J%#SS'
    b'^f%+S@k&&H$N>;Fq{@ew?<Yo1l3FaFd$3R82Sm#z_|2!P?UHF&DzyTNtAJ5kproKUXii*K2s!x4L#eK-Ub7qM6~XJzYE>Krem<N<leF4N>)dE?'
    b'dUS`4-C98#>e|1ws4jdF10cKT$~r}thpZ~lh-#x4Jd+7=Yk1kK`(Eqom6LU$sL6;yQiewMY=WUI+j2Sggl9u>s5FjG>nHtbcGNT3@<1$Htqeg4'
    b'B-KO8Dx7AL4%->PjyQRDRkC1(uX2&K-})92MMfq)D&L`X=7)t!St?^Rsyc3A@{|n^EJHf=@6>6_r=zGrc8;>)-1cIq2dAq}KWcGJB$`Gq8bUNm'
    b'sAC$N8Hu?niZqI-rP`6E8(lsj2DSkRTbqf`KIHCXGFIH~Ac7<4D@P?(tU8h(YHVTnT4D#!o=N;V*lvWf84(}ahxV;n6bo`H?v=cZgH(dY4hk5_'
    b'hM79cHCH7NbaGK;3=yqJQW5r~rms(Q((|rfwh^D3e;l3y>Y0nR2*WO}n#Rs2c-zLo67!f}j2;z}>>sUGX=(wrWz%JF&Ry-C=T4B?!Kvu-ns%yG'
    b'*mlT40L-!+7J_>tOyI!LBwCI{w5%byL`b_RoHizVBN4jmqqNQ=xl*Cg2m~#m`#^_9p${FkR5$k;yjBAqPF>0Zn^a=KckRVQ=WM&nJOu|1sk|YN'
    b'{mG%yMJv#7O)Ks4#~B;c2Iay8XH0R%-DJ$ie?~(bTwV2Rnd*4KAWs2CPJ{WX7B+>0gw}bXH690>;1yMd45{Ko3{JV)p1lheC^r_MW0+6`m#J1e'
    b'ZL``1Ss_k2avI}Jq!4uX%OYzUJcOXWRrD$j49k)z=7bjt;Sh^vY1VKZXMn)QGfe8E(pNZ#Jjwa1@h}KBIq39EjeFc(5RA#7S_C$-o$560LECqk'
    b'4>R1%jn+Xoo+BS>-NemX6@ivHc%-n^Ph6ZM=)v4*L}QK&@?K-^r>(d<Gei5kG2Z}NNO3sD7COXmN5mSGBotL_pk-2?5R6u>#ZT|j@BwkoZ4WFr'
    b'MZ_cqB*<8aPjKq-QbuNzHggdIvG{Rmc&aaUwA`W$r3ti8q6*rJdvb@MT5tyu?ti&2N-H#N19CF<&E*wTM)^TYq7pnvd4vt?rqZQn-`$L-Eg?HF'
    b'JB8Da*~%R@pH&>amSP(!w7&_+@OB%;H7a-TT1#zyko~(*lCZHYuN0<fl1qd=5}Q0cVjc|<<I&Aa5uAg13hbR6kcmIchEHTtu~LgU9k!hWZ<t6`'
    b'YPPwmGR2O|Ok|AodZ>s`2F6yayw)x<`LS*<wHzWKb8=%NdIAl*zSLn(<cvNR=Um$k*wtfIA)&pKgyQ{Wtdn9>AJhd~iI4<jqqrNd+SUblNqA6('
    b'yv1Ix1zD6~7oWd=OAH^WNMVAQa=ok(zl&qI42$C|E<*1TeAepvlxx0HR>wPR&?}TxuEDTSCDvdYR&es^NXtzqO%O*JZpkefQL-eFc6mmaRBVDZ'
    b'in>d?6a*$a=<#Y=*T#hmTaSOYls=dJuEb5nQYKCHk_Y#K5S5#!z6fq_l?Aoyl<+KEzJx@O7D{}tSqicsox3eIe;}ZK&*`Uq{$;k68rm8_QF8*)'
    b'VI{}yKq;71G6S*meU-5)G8R5CWWPO?0E?yU;4!%URIH49LRIp}#duX?mtRI=i($QLfsMX;qQl-N9ZZ7L1EVco5an{-C&QAd8)3`||4KR9Czq#b'
    b'|ERO>F~`uP#a{<AG&EEV_fCgx0{U%K37l)a5SwhaySe4l10a#Y?b!v%Yh{z|Qv{NTOn`-S`vN?h9q&xulUfJmtrLz;B_ftR3I9xWV>;M7aEM8~'
    b'UeRLThS^{ciDMfPI_|^b9$GR6=cfB+Wwh2F8LD<2UY20^oodEOPaf$(Ea6+(&%4Iiq_w>X?#?PWu&?%FiIQheI$Mt`R&l@Nj(xCL#}LHG6&P-^'
    b'ucJ#_h<oX(bCxx`PZPYd%Vmb0r_YSv@kQGIV7fJ6XY(z&%TkPlT(D>dK+xEl=l6?z!)YA5x2QOIw3))Sctn<ik>Q%gQSgiQ;MZr@E~8<mo$f^<'
    b'@rCQ-7pl391{-y5zFoSel9sf5$Z=)J;<VKrVnaalMpH@z&AQIv?vPE)hFbfJoDBPuk>*c`>GStTMr~Dl3AEW#G&aX3kF}usF*4x5!6gCpU7UH@'
    b'B!m4*&r<EtKu2uh)Z|oq{4BK6&hH<CX9kYj%J7WK5JV9)bt1Bp%cI=hFK;zv8$&~>A*u7^$<MC73gzS5K9*=4VvANDubzKyO+X$$(v7i***2>0'
    b'b~$=a4woIiGUc0c2_QuJjy-_po3G7Ak>t;Obw4^5q;FPF)*WD!L&mCN&cg0l96HBhiwD)c&zxIPciE4?fK7(pm2E%RV6R`BNv3Z5_U<oR!h{Rk'
    b'Y~aY5l)mcu^iutV`&ymqX|1t93$?kgz`Hkn9T5zNq;VfA<tAq=<(NlM6wt1=MLj_dr;i<2*zwt#{u?KIX@3CPqp_B4bK7nlXX~=RGOfU8s}J18'
    b'-Q<g5X8HVB%E-pH!AoN!?ZdN;WAU~&X!b6i{NdMU?=J$3+ODEE%qiPkcYvL`&N8&27pMXqeiCdi9~VMTe`aZTz#AP7k@~=d<-a%kb{+S9g~E-w'
    b'3H97d?`<4oOx@}8w7&QG(EYP)?OoN#HA%VWcl~z#u+rV|XVv3hJv<X!A6c#r?*G)fYstSl2fO0E|I`6ro*X;8iV;vXeYelx2UJ!2P%#_FBHRAr'
    b'K8DLfhguIwZuN|7rTd&4?%j;N_^m^?eY@KL8tn^AaQ9JHIa`XRfTI#aH}f9fz0rR5gy@+Kse{h{uN55srgrSq$*ZJ}NqU{?Ug_6f@(!b<Byb_0'
    b'KFkDCfvVu7E)gZjC=e#I$|L>sn1hR0Zm;8Lr6|>6S!C4j3Z^Cd%!_|=_cn~_vLfz`ob@P_DzQ{Zc1w&5(12YOL{usYM6eU@Y?J6l?8cd>iM52N'
    b'=QOey=r|wjM&~vYOg{vKNQ}KVNI5kztR$q;P%>*r%^$Z=uG-@rR7+6k86ae}6%NB2O>6pa+FUV2*^-02<C}~{4l)Tnah_OZsX7cD6-k^gD{9p#'
    b'+A$Qirke^JIiW3UAF?8lG}hJxVt}+rFn!0>iMcdL5E5?(`|PN~);YnsB{xO)4DDbSS38%ZR7Ud_)4h;`<{EMiG$~|d%-+HC=b;9Xw_02lBU_s%'
    b'jJu4FY+uzp#w`yU7TYXO%n9s>wF?(Kfe?vKs>y`%#P<~sLGNSQEx3*nO_7-M{>-~F*Ew&se8^+r+Z$kSYE@*vFeo^Nkbt@ypmKI&#}1CSG#4Y9'
    b'8!cX3MLN>a!X?xQ+Zbt51s2wQ8fmSOk<9xPzFqeC{p~&*DkU+RW($VX!@6kWN{!6)Gi0KkF={vJ^PVH}JW@Rz^Q*INxIfy=E>9h}w<rP~Y)Gq<'
    b'{SZx5P$sU<bE$;MsdZrF8zEp`?F{HK1ZK&)V)EhJ9tq-yy{x_7(K9l%8-ivXtbR_D@Qli6xq0@b;*0G4GO3ml82UiTl)ghlZcTdD&Z1y!6}m;i'
    b'ckuOVojM_6j)yXxWF@vGG-Zo^pzqjteJ+MS6iX?KLsZDjboTD<NQ<_KOce%9>g?i!USCbN?Py6y6_-_<vXOcc7%1~94Q#@uh+wT$qLncmE{<2p'
    b'$1{4|xY-2gER^=RR3Jxist>qKPF5WfoM0RTAHAXtY&HjR30o>VIVcg>O{8E&R8n2`70e7w)M{IT+uAKW)^pJ(D9B)_A}VlQo2!DPW1>$5Y8_E1'
    b'kEpa!T-?^Ap1#MHo$vNdpDzg62leDDi2^r10>n?(q|c;2$r$){Cg@N>cG1Jn^tw>vCZJce+S+LkO)x~$9c3J`l&=fXG=hZd1~a|v-jdpvf?@`>'
    b'q3-2bJ>u*UC&Lj#?mf9UE+-zH77;-J>b=C?+E`udLb9nR;bjBTlRjrHXc?BmvpI2-W+9IEOo2`6vuc*!+EWpm)r5^BIggSOObfcRxHdc5A?j~G'
    b'rHRO!_9IZZ@|XcVjHPNwcaSiXjhg8W3>@1vK~wrHx;1W?Xa#c!*PBa)b#gAslhI_@L-tv3FXBg042WB@8&hw?QIq5J79$Zgg2>rth+t292Z5`Q'
    b'w8;q-HNvhx1~#A7#uHQ^X(Jv)qAtvuhOOv}v8@rD*%MV+l#P=f7i?wwtDr@6RMe;9;3N(<arNBvV7Sgas0V?I<ERBL;=rLH^kmL=A96YooGw9('
    b'(ImmuopbgxW{DmoGLb2|$x2#Hi<3-R!(OU9%E4Nw{4EEf2?mtYx(e+AVJju(W<~GvKmsx?@?EchgQSp;mc^(bXc5tZz*Qrp8M5>YY{m4Fbw_PU'
    b'5!wXI$<n7i!?$d<H=2^y4B_IUZ~1z-E8b3E*ARsR1{HA<EBDx@0$=}wp$@7{fqrt;t=CaYjAI&&KE_xM1DA^@?Zufpk5`Ba<>=)k!+Az+5X;4Y'
    b')_S@%W~T**>Q+F@vMA#@P>VQOAc4!Cky5-LO5i3KGbnlm4?*3qfa4N_LTzi*<yx8Hnphn8OXuZERCPtXxL%GT__LwMoe=3QYg;B4q!YALXolRX'
    b'Gx6fppejZj$x+oq7fCDYOD$J&l55oAq@9=(JA&;U3pzE~n!A}5l}s20X4p>E8D1`~YO1#!Rw7{7Uihb4oMQG>ipMOp{52O4C6#1t$zi)+Vu)%A'
    b'siNTGW}R=ZTN8E2dN~pI2*p~B6FKZcD<hlJD;e=r(Nl?R_H=%o--n@7CT)8yBLN)mApueGw&n#f((FSg4WiocHLLpx!BZxpR{}^|37FP|ORy8S'
    b'P#thW4@adD+6`rS?8i?Hn|%$U#reR=3(oqGKt5j~%sWQhE=G?;m+zKbPtbf!mN^00=3J04f1PH7+frw;GF#VH>#waMRu|DEEfF3L54Pt>3y$J$'
    b'92YN*w;dvW*B~7Nu~7h5)V?Uvm}3K_7%33N{Wx7ywt{ZPM8O`4TjRRHw4?HX93H|PoRcErVIz@X-kHu?){AQu%1(-(SHe;`=H0%+h^*bW=p)^#'
    b'OK1=f;bCm1HOK^8<U6P==IZWpz&_?3PLw~+gs<A<i8!*(#38^hgs8An7iQ2({F!e~^K)r;px~U?lC*JXc2{`^AzZo8UhZk_s{<i$VA`6fJ@`ww'
    b'9;e`<3x(`qt|qkd(H2&gRt1wUdI!AzCC96gPArit?Cfzv$YAryIG?!hwdu?PKl1Kkc)caqsQ%{i30t@5Jy8FRi(uK&{?ggLosMqwWK=|Ksw@1)'
    b'0A>7AbegwV2(gKlmIj9y^7#TVlOAQm8ptich@D!T%;W+^$A+T2@XX?y{WSrnW!OHaibt)XL+NR@G#2g+HW6nV?otbk@SVajh-LG>)gEn2Jmskj'
    b')6V+2tI-tnM|;yD=&+YpzQGw_HI-z4S3kMrN0dGl<0h<PPBHh7H(cIEyFb}pwnkPLMmj4%9A3D&R>j6NZs~0eHPsEq{HRq?7>*1-lp2sYtNQK)'
    b'*1Tok+Z#M5z-PKr+d9Di^xNGv7_E3?`^+b><5O*wmLWE-1W$`p%&K;JIXah!UO4r1!`agZ!~N?kw#j1;4*c%?enwC3U%KLj(EXc(ldL;IdyG-$'
    b'Wd0BxR2B9lb_7J{N&n8uVRmBdjcrT{>>5oD@*A2_x4*Z=-il~b)Y4%UWgHrBcq^~Zw%q9G?M*w!{t%AF7CtDy2(3GN7?xTO-Kl~JtGj=a9kS|r'
    b'%>V4$6oXp5l>^6~y6{rC%#u!bRKfAK<Lhp3pyku^jL{iCQ2T(9>Cl1j2xH8K1{+6N-wF`*Z5{G>M_0x1mh&gts&}nT``k-+$;NaAbb&PH=0Z;y'
    b'k$OXCpE?;#d}F<J@c4^u*0THQg|X+@aJ#I|v(SEM_T)M{Ue%t^4Mt5j;Tu;M2b*`k?mV|xzc!Ux>%JTQ?5?I6Xn?6zjr4k3XOAigoBRA8%WxmG'
    b'w++A61VQ!k`QLk&{di&eb)?*+vU~@QVOH6Wg`SJop6x#G^c<O7+7tKf-9;aJ|J-YJU%tPmZT_!i*1_HHF8&_a%Xe2hI}zdd*1-tM&jow@R6lvS'
    b'J$+}}Il;Cu)YCg!@qf&PS*I`b9(WRxmg|1x(Pt>eMHWP*KY^dXPv9r;6Zi@I1U7;0Uk<vEqx<VW-)rJhet4%k$8zz^GpT*qtF_`*jqT61b0>%L'
    b'gjrJF(Vh45edep;dTr<ojWj+RR4W*{|CcuwOeVqq@qRpq1vu~>`xs|a_@JW2T~CKkMqSw9`!nWtDi7t}MRKkSg-n^?O#P8*;vBE}_P0)=BYHWB'
    b'#Fr0o&#!I=ke8osXo4lGKqSjjjbC<Rq8!+JZ_Jrxi++DBC&Ci0{H|nLg!(O$Rd8s&f~k=yT%Is@x-mD-4=~4e7M#Uhv@1GBM3nFD^iiT$XktV8'
    b'uU~_#Pc6Llfu5kAi$uP{8m>LP6?G_bKKXp5i6I>Lx4C!Ce#tz7aB)Slt<_SCTE)%=Gn;umZ|Ee)#v&KzamV|IxRiY0S|;BL8{nRgX;nsbja<VG'
    b'N`w|euaGWwaBL0>PQdQ@3Dce1?JYTi`0u|rVN$B}Ru=6kbf9+*g_f}S%TQka)`pLpuYASlwKrzr?t?=!=5PCc);!B&KWqNYRYV0%!0v+qa4vP5'
    b'+GshGtAhLTcg*WwRb0sh5yL0Nth=K559THsF0O<gY>8nQpYXx;gPLwxKq2(fp=DhN(>nckuj-CNd<Rq(jez3~=>blrVGH?{wtKSH0sv15))efO'
    b'B0w@nRh+2Fz3Gdq<~ec{x4TWZ^)xVH62A5gRSVMMnD&b=9mtu#H}@N+6#P?FG#dbelxE-0U_BhCC!7;r>l;%|`>Cc#j8q2lMaAAcp*fVBfxf7N'
    b'61XmFHA^n!<OH~OD%TNe;;l?hCid+>J(L0(-OA*s<U1*nYl~kDn^Fdca!&XbK=UjH`NLex$sw=iZIex4Y;ha^{2#LUmsoHA>-Xgx8u`PYF$evP'
    b'7WWFkyLB?3qj*l_nsa=r$>fnLKDXE@x~XPA2XYTxDdv3MEk<g<6sPd5pUd^OIr0LeveVE}d=hY}^wCQ?*2<nW6PVxPEsnr65?6FoIcvYA2X+?l'
    b't{^5SY~`5gHo$MbO=LkQ{WzYrdkaFflmDCbV63=*hc@t>iR44<QFDiI{$L3dAq#QdOi}fbEhkvDl+ZQc1IyI{|JF;nK4E`<$4qCYH&0S;hMc67'
    b'reWvfzT)vgInZq@vtc6Mt;2P42UC)lr3th&Q1e*bEw|82?Mw&R!x>mKrf=`u^l3AkI;v_;R(U*Hz7kL?38*RgOVAI#y1m}zWjB@=3^95bN^qmY'
    b'j%X)U_q*W}*CsdR@NI4L=AAH*Cns$JM}F(;W!NftxVO1})m*bqO4W~6U+MESxe3Jc6WM+^kT^<Ev|eZwA&hh_H%y(J1L)`G37m^~vS_o(zrC?E'
    b'Gai5^cjh$n@Qp4WQ(mge=h^3bhx%)+6{%@zB^fVvVM`&47DtSEwMupHiS;=o(vic04Hl;koxl6oV;>uAf`2~ZiThGU`7}E6(2d0Ow>WfdAMQWW'
    b'S7Y1P-&<G3<OgkgwzTJtGk0H!#XSvP(31gClUwGdU}F57#YLRKchB57*ZCm&-!Ig)ObxvXm{s=y?0Zrruvwo<orJpDdh0@BU05Dyuj=woLzE-d'
    b'^J$AF<88X;p5m1Ebfbplw6M9X?JJhML}BjRqeDlwZfPMn@a1h!+-!aJ+P}V7d-P-DCm?8fGO!5$`T-^46u%*esqCq_2yH2rlc~i@*G9t);qi*K'
    b'=4ed~MD5SR1z35lPD5yV(Adzl`Fw2_B$o#d?rn5~JOvka;uK(tEi8P#^&u@`-HyF=bnnE-pOyXXb4$lwFFy(u{uiXf@E0#w%9gmm>utt7(UTq*'
    b'uNbe#q8DeI_wH*6Y}8wps>VmFkKS}ZnbXErXa6%wmC-X?tLIW)6H!u&)g@y4_NSUEmquc~w`-q@9Q+y+L64_KpMl2RJ!|w8;9fDj6kgfkJB#R4'
    b'OFbcg^5U@{N8WBZws!K(BY)p@|4jWa%)@$fdG96ozn(~5fBZf+SJi?1{<C|$RbhsjdBF#$DX!JqcVGv(xvn1CGrzVv!dTsCm;?oQbL{BIFxKc0'
    b'g(?ho`25MyK^(a@xAEf5#=mx8d7^VL{V&f{S$CcrXU71mG=AwthYfVZ&g(T?O?GGTO$qr8j-07Ed2adT6aRLkd(YZm--Fiigzs^9{mt`dW>MrD'
    b'A8SML@z}}rcjIj0M+Y!dU3<a$D;b#EI4TVe!Oph5=bM(^Wb&9B;skD9JiB1UU{Slc19$1%mloT6GVW<a`_baU>B19d7JBWZ>FIfoH#k?t5V*@<'
    b'4S%t;vIy)Yr>{gYwdp%OOT)L0u)a@jumhtMcb%D?Yh65c{7B^|cBlJ7Lu*hmzkB*L{N+pIeP2NXdh^jeScT(P9)IrLA;zSS@9JWEtE)iuRTJ!<'
    b'TWs6Y2<s<@rA{&n3mc5Ndu$~f53K`OE%oXbU)kqm9rO-%GCrbei(@czdt>A@JFs(m`p-E3dKLEWc=fFaY?L23S^H}M!;_t;>H6AZvu`4&)pJi~'
    b'?@1M?ZI}gjItc5P<j`9~=xjrvj*F(zYg0qq?{G!Ksukxx`SqWD9$@{*`%Ks!tlO$ZZ7z2ngM;-jwtsD-0UA1J+&?pfe5i9f_|m&xx_*_lwevYP'
    b'ja6H5kQMX$cO5^YZvV$uR?o*qLg1f*%1Ze4AGDt0b=%gOuVeS#zkKWHMRu6>?_b-+2to1ANjIwO4U9<Fhs_9G$aA!9Ymt5YTyo4^T;C4UYaUv~'
    b'Q}cZ206jC@7~gJt%He2b9X=pfOg+At$JL)U1PxAjOUNLx^rb$jnzdmoDbrKQV0(JZHDDW#wL5mENe6{G>Kf~{baQ5w{JUGqyO}%fo6f3q6e@AA'
    b'^l>Vl?Hb9^h}O)Sa#3hmq_+modQ?rb8R{gZ$>k-2>rjA~d+XIxXb}_+|IK8Ccg~?L$jeu?L<dqmu9&ZwzTC172^7p{ayF9iVYd|>1R-h)C-|tq'
    b'>Ez*CR6jk~c;wkhZFThGVLPtEnC5ql|7$E^Z>GVE;dtkHNjd{=<Rv}&iz_^_1c-b_OAy0^4pfdPAMpe*d7bnuV3cys%H}Ev*8ZdUYN)v4MZg&I'
    b'3UsVBwMz09?~#K0IC!wAMG5-6M}%5uonKJxeS!VFX}g_qV_&#t;me~3y8P*PHRmOb-`$rirCE1rS?GQQ&<i$}Ea(;mA8~}s(Wg;u%?hHg?9};X'
    b'eH%Ca2jImjHNn24q?d;_J+L`+^AMy>Zuli62K#ZrNR@^KbJTN<ol?#aj{X*vkR4NaS*abx6U#t0mN^%7<UIO$*k*c3akY>RANl?&YxnV&UtLa`'
    b'zWq<%3F-7p!wd2M2(?HZc%FaQS*k^bL+*CS<7_pWQ-ZzS3_m`fz#NA5xBK)r=`{HEAAkopvJ^wsWu{bZBGvwU)Hv+N0SUz8iDr<pI^cgYQa<Z*'
    b'@ri3dCM84txKx~fg+dfOkFkhyO@>qgwKaP4<C;;_oaAc#{{Di|FKzq&$v<jmTTA-3zql5w)KO_rUFyh^kFKpR5hyj+%;LBpdp5M6!XG2#S}#x6'
    b'$tG-XarxRP7f}o}dvnQggzo&XsE-VcR!yw@FXkCb-uQDfHtH>|z+t4pRSHY5W#%X$=vISfEGJ2}iq`*8A#BmfBj<+jPn{kiFX{90Nq}+-@39^A'
    b'Z$(?A(WzsDgV^OFT4g>@)unQc1J;qsSe2-ye*8$KCd5>E=WG%J8dF@M9qrklHmAOsFRp0uFOOayIe+Py2DngFJi@1B7z$7C?&@=FfM-00x%T9e'
    b'chHtlI_I9P3m7j>ruQ7KoIN!ixbhaff28^NHJAnaA(XPcnMQsjm^?n+-*C6iwSBri=4+n?zo_+0pgCQ7#641FhfzUnyZg`&5~m6c`W#)9c(S$;'
    b'2Ts~-!BV&xI7-G&-iih`j;GIkp-p-Tj@3O0t?=h0=+?9H{b;i=*>|Yz{DW(+2RwZpJ3oFNQo0N$>9pP0&+$hiAj_fN##cukHbH$z@Wb-uv%|+0'
    b'--~~LPwdHa;2FG7zYY=DR(l-1`3`qT$UGA!jyw`2?Vme6-gtCh`l51g-{oV&Kph&>(OVJb+=j8OrQ#+SGpv5?$}{h*{M_#m^4+t)?OBDh^!;=Y'
    b'XyZVTo#dz_b4n?=s+(sR`U+s!SVM7LxfjY0UtIqA`9tG>wDH8gMOZxf#{OP7Pk!~#SyYn$O>f{1`}h=<I<ut<O4u5HNL9cI&oNRrwDj263=qrY'
    b'X=K`j0nZegx$BX6vC4z%NV<6N9nj(jx9RNK@|x{k*Z;C-+E34&gG<)OFP;=SBMa6ic@*Q>hn^^*s|37fH)bv!{kZ$o>e9~rP_eHpc$n?D-&mi;'
    b'DmMS_cNWpMF{FIuN@9|``3c!n@LR&5>r;zz1%w+r#)S&7cF*j3h3)_KDz@sRSK-)K-k91UqN`wWuP_d^Fz(q_2HhuIJzOMeXajfx+C>-z#uB};'
    b'XSY_`{LL@iV$IjP2J*f93V`px>Ppj4UAQ)y-WLMjGEoo1v@pE#KHB$|=0ACxeXM!j_}NQ4m=t!RqLs<6#fgU`DJ`u#?Xn{^IT0kgL5^e4I<d4L'
    b'?#0^J$k<6%pKEmm;Mjw=P5{KV-T<}shK3VIe^<Faf9%k!-#QID8ZTb|?Mn5)>{EvT-r02z4^yS<n?H{eb7~JpE+>mKhm5W0?>`O)k4$v+^GqJR'
    b'P}j2Gvm=IrmURPr&8B_r>n}YE@b*)0z00s`ahDPaLS3UNm<LOLEfDK&Eepe8+>KQ>!GYNW@Am%m8Gv)2|MC?~+OSn)5vba~aY{aXr*`#@fc~lL'
    b'QcQtAe{gc`3Sz18i~EsP`oxWyZ+zzofJ0;N-eMC`-1i67k&=)uH0k{N%t$fU36(R)iE@N!I$Q)bDuoXl5i|U%X5P(b88=t;RS+tgWLR#^rC9>X'
    b'zxQXEgna7+%~M>_Y$XxoPsCz;YvKJ!D76_6+kIlp=}MUuka3zpma0t($RuR2oP_^>v&{CJfaD^A>~Na36uBeH(_av3N|B^#?($gO>^}3-hYNcY'
    b'>J>5rqQTn|OoSq3cLGko(jgXjw4|>yePfbDW*Qy(T$KcrG0PIQW*5vO(cH2^IaZ-u@EDFnC3VyEE2fbq!R##Zt(i?^A+i7LTV+Phf|Yn3c5eZB'
    b'(oYo2mKo8u25QYAtu|uKs$R85O}`3+WVe`*!vzYSu%D6wEO~jP+)6D)oJ94;uy7wC&XNYiT~&!_!jEQDsq#W2z5**-@7@&%hnq9MilRj-SW3t)'
    b'fGmo3W6wzJj7pi;)<|(xvSj>Rq81w|rU5C!AY?j4AP>(-lw|izCUp~s$(EqyLO7c*3^RP^p*a02%s3QB)|Jo8@CeVl#vvkFtv+*VAMqi>Ssvb`'
    b'D#`sNt4__^mtua0%)jLbbj|0jGVRW!!4PDD2*mI!+_Vkj%i2b^Fa^`^Xbb#f(ADZ&zrgSgJ3VLPBh{H%rI0DH!N95HWUQ`GU8Dqd*9?UO5KbL)'
    b'k6pHhirZEu+YJ#B1d;gEQc>!1>~ViOSRgHrx6LXAV#X#XGV#l5CI^$Cg4gDFD4n4JLQWSM#gf5V=(vasR|u{`J<k0;%{4HYsc>o2V%*ae@Kf{y'
    b'(xFCnJ>^~L){g}Cps=#RroAh71v1+lbGs>7_C{e_*q$vVgpHbVM|!Yum6-9KHC3TNsBk!Bh0vUiWLxGtek^l);}9OoEZ;=rY4Dbr&Hp_)3>pzK'
    b'N)n0nSh-=eOL-nYIm^&fkt#~<L(_mDYgr489ug0s*`p@rD%R{kLRnHGRA+f2m;;MsH83$Da+y=fcs{cks*>_4a)v?XZ>C0Hk--xS=<fO9vt%x^'
    b'fBA#{Z2N*mwAd|X=LieQa*l45@yOW~q)sc1m3V>#De26P8D6=VQ3Ro;Fm5oAI0P!XvnPP$CYZ`kZ6*jts8&8F&2T}B>0Tv^e;Cu&<4X2snhIF0'
    b'g=LQ1;UQbrWU3%W`FS@EH&NM`sNwWkMtNeL?45bOL%R6}v;uB4Lv$#(DOBcA4xv7?l_`wm^@%vMkz~Ra$X*+x@vQ8tVpK3{w9B@#Aecl1WH@a?'
    b'W@{7rkT;xutHL-5Nyy0vYsrp;5wQ%f%*SjaTdIY#42ctYHQDsNMOA%S!Yh#+eoXGZY7vaM3=eLTXa<XhRJJH;F7K~DS>a;uFcoGnwa5;O7y#KE'
    b'As2jDg4!IEyiLoC&}6{xvF9f?%uKG|?RLAoO~%g_Ni8FJ*{iAXZ~Q?t`bt5Pbq=RSaM`R%JoA)@wSh8Mh#yRc=poORY)3^*{=;}B{ZhzF$1h_&'
    b'sBGO)g1a~qK`5OR!gIl3&J2-&aWkeHcVvB|sTf%%XEekWRYV~e(8~vToJplCnw>kG)yxZhoC(P+oq*w6BtO@U>5>ZBIE^Ugg9Xt%Dby6#LvqsE'
    b'?Rt7NTu)mwokw>J;>ujnHZZe!<_<(K_pdZy;?5qn1QhP@!{3*PY9-tpIr3^2o^MhnuJ@XS1Up|k4pClEBr|k3NYa2M--o?4jlJ%{lfx+sS(COV'
    b'%^FQPykL{%`b^6rB15t8Xt83S(W}?em3~3AWVW;gSJNnIX!VJ<n4?U;64}fMIe9xN5nP2h9jtOdGa)oYWpaq@&BG!_kGp_YB<+P<XL$(+lh{d!'
    b'Me_R%YK(JY%T82_BgziMHsf+79R19M^nxkm%zOs$SvixLOA4|6I9g2DEC_<tU<hOnYuA<u5*MgLZL~*BnhUnlSxiHv(}L-mNiuzqG+t!$+XFUJ'
    b'u%b_ZPStHJZeMh#^sd}wJe!t1^a2&K1dO7=gN^<s>Dqk0K4KsyvVsT-*WqE`Zqu~t*=>mtfkr-Z_rERRBeX+;KBP(q->7@t@~%(wZ~3Ss<DX{1'
    b'V3Vgm{QFD38I5)_3~Ou=UEz4MpjVRBKmi$4m(SN01x+l~cz6fV2(6~{unHO}**w&9lUEp`R!$YKtx;vwA*o*qq)Ie)JTedwPZ|<EhVvMUT7xNA'
    b'dH4A4mPM<GsQpJW(i@btBt0C_bk+I?XTK#;;7Sy#&Ax-!v;xvan=@#W*)b*$tfi?+DPMU;rb0zC*#4+MNslhFX5N5QMB7&eW<e+`qWvf;@@vnR'
    b';2^-3!2u$sz|oh`PGnud#%ZQqmfgI=kL)IF9)i)Yl4?z8z@!AHLu#@gjh1E$H}mBsgK1Ejwm{JNS3Q45nam6FZ0&8&*%o|&*G%NdhjLdnRmZ4A'
    b'LmDL{FE8{4s`ZIHB0^Jg$CvY*HeV$<J>efOlfo(0>q8Xnz@r}^qIHH>wdLDH!vtLW1sLUrlUK2|M=I(^O>Z_ha@lwTE!H=F@FkPKqhyG&MqUkx'
    b'O8Pw|jwuH=H*A&a7Ud$aJG7ni@{%1YDmJ|-QzRzSMNQVDC7oY|ad-*|QAOx;U1E$G#`IgP0|I7KCN3K`<su4F3AJEuAq?bb<LbC<#-ostZCme^'
    b'U2vD;H81dEggy7@q8^T(S`5!!kx1MlQhel-MIQQx{>BnlR`RiKxj?3vXF(Q;KiQXfhYv4*p82)GTG>tC;ir|)f>J#D6?=)B(QhJKL@Ire4cNtY'
    b'jm=KDW`(-Y3Lh4A&c0Y{1TFSdPqQs)LYLknw#Bq~>XJMoM65hXV_>0}g<0Ta%@z~wBmhutq1>J<TDjxyRxX$iZ3L3{p;5@<!R~smT%cA;n2O%-'
    b'1D_Nmfz;u!GsQ^k%nYiZ<eZ%NL>qfnpPTO#q0LMQQRX(S@Ft-%s9C_hDp+~3RcVrhxva}=wp$!_EQ8H9w}|Azs&fS%BD?tZp^C;CNu-*ay-Ess'
    b'K<x=@iHdeXlA%?W${Z<|>f^~F`hi#lt}r+0Abi+C?ab*SCwm#%hPhCx7keUFT9r-H2yZ$r2bpT?^!p@i-y@b)QTo{?biQ&M<zfkjNfK4(t~GW|'
    b'snO$6v;s>u;!tqyw!|9_!6D61@FhSE0UK{UV_w2yjRYeAV?s~?#sZ^y1IjjCPe-Lf4_YEl)~$*<PJ(2tFi6rUfK;Sl6gVyB$j7~PG_b8JNgZ5?'
    b'%1^n=)l#+tH(m^gA1lwB)BMaFow<I_*+SCn_Bhy7u7s1Ql}|dU;p=WEqL;6GNv@+S7CN;v(J>lqT3Piwd@#>WpoJ~t6Rhn4euq=9bk0DmtH7~P'
    b'jI_gPDH2z<J=|IzsIjV^@ahlYu=G}&e7j-1%ZJt|FWaSBu}xD>s6Y+WdU~OKo~rFW_7<^{f;1oqqz>RX_2U>t66E>-VT-{{u|xV-FOo9!xq0Gn'
    b'R0Vr#2=?`8sC95O*eCbw4;->TzH<(2YcD11xiS)eix0X9ZdR(Ga6-27`TN$uL|W{a><WaESm|7HgHXptBZbi>4;B?pU}r%LV#}7|=?2)L@811K'
    b'Wh-K1YZZZ8U+D2yDUy8IFVW<kr`Y@len+-?1f_l%U^+3$cx_sadm|5l4~mnIiBacGx<9!5kHo>)^V8FBCoJ!XeU)YX-)y-B9ct>{OL(X3z^sa@'
    b'5J7icWJQrMN+l%0^D0C+89l(3O{Th&kP|hU$s>$B1Pd2^|HvSzF)7?uz@b(9C@2SMSb$QaBDQwTD^GoN@pvV|kKui~V!skez-6Q>wb9%gG&8Y2'
    b'RQr#uACCl@s$&o9N9;cTg2>yDY!_fiHkZmD&F*hVHHKg$Q3v5hD#jsG#F{0@IW*e<PN_gObraFpj?(Iz^83lY0lJOQRPlR149J-<E955JTI~?3'
    b'S%lqU8r4-LWE#l8hut(;nbc`;k$R<r6ceU#>5H>Y`V@=YD4T`NGzca4*Y1fjeps4<0Mg;TJ&YIqXre9(fne@0vAOkKKh5`EfN}4f)%r+7V2Xgq'
    b'&V$9m25xoox?;FTl0>f~SAjAes2(P~u<36smAlr!7^${!j}|9t0(>(W6s~cuoBT3F>`B&|qr`lF9|>d)8k&SmEHW1-rP7Z*|0{yTZB&3niR)_w'
    b'(UNPQe1y(qW?28mZ>pX1XppgVZTh-LlAFca7~4t6M17jI`#(eJrimXJ#}Kwd*wE1#k{DJk7k5rktGrx;EI-=Dl`=!-eNxbl1;tPl6(rpSP&AO8'
    b'NW_RnH+TkVkQj4`GgCrdx<ZgYNt#-yc$FO!l!M5mm3tFx&b;;{W3#Iu++QFe8_jx->mM@PxQ`T~huKtYik&J%wXpp!$Rc~CXp;hn`Yfsi#cW~`'
    b'71RXCTO~J^kwuWR2B`nPy(<ll>p0Fm^X`3nVeiEa5FjoQ;01ypcz`#=`xXyKBn46e35mBviiD|y6mJo{a1f*<$`WNevLz>xRgUdAk)7C8c2eay'
    b'uFB;~Tt4D*tV$fKV%c$u$n?zH#qI)Fyahm!si=S8?c%+i*KgiTPj^rE*97fTsa7aK`CR){bZf7`PJiIaEt%ZiW?23MqR4LUCQ=DTKLCd6^7icM'
    b'8_CO3A+-?9`XgER#-L=wBtTLp=#=W36q3THux+nIoDIy-M`+Z^CIXoa`WoV|OAa$jm|KIwlM!T=8@gG7wj{BN8^2T!IA!Mo%D$m*&Y_kY3UV*2'
    b'xj4=>i3djn)6QHH3x71J7*SBV3J!@=qJvb2%p)p^4b*hrkm^v0WJroGOVv!G;*=_j&@gv6Xo|uPDwc~y3*IjFGG`~Y_M7oYIX>@gLmViNkOm4>'
    b'zC~oV6lO;F`1zsy$<kDwO<6=%o&vdg>41<`B1V^<==i0IpU0Q??=kUYf$6qJj)XC5io>I`(cA!TnFny?7gcfSRhQ3)GlfRoCi=`DNK=86QksvD'
    b'H-63>?^`IK7Ji<?ioBE9AZP97*aNqfN{EXT8xmFM<RH#A*=@S%3p^-Xsb=;wGrX}kDhClq5?@CMN5vK>fog%(J=RtfRit5^_eoUbjS_vl9#Qkx'
    b'Z(9i723>c|l`GzOyab?mm5DA6nvgl~;eI)0L+V+Uh%a(jCF+bueuz-wL<trg76Y!_8JIIu@o7$Z#@Y!`uk6=mu{ox>%h0M=Y-Cr0HzWcm2P+>2'
    b'Fu|Rpn1*{I@esEJ?sCXI0@<3PnfM;m+2~sZEvHPv0AkPZh;*_Fjh)wwnGO}cGZCEArv(F&L1b>@Pa`?tcZE@;rl?$}&1`3Dr@5ehx8VqYPHPlg'
    b'9+WJem7vNIj%h~N^ptq;whb!W>F7L_mm{62ejF;G;#81&7uJKbYNcPygaW@7A-PPX6yai9ybPiI6v!3to2jb2U@Y--_ic1owWYcEbWYC6h<p3S'
    b'_Fe-#zHu`HFe|bHYu~}N6$;8F-o}8z$czNlETtr?s`kro!2+`AOKi47VUYVeYYtK@*g>64Wo8dvo(@HuNhhOz5@>A^pIXBv=YHo(^?^dbsweq!'
    b'z%A)S?_bFp*B#sc<c>(&s?yanDnNVa>x<Ft6wSVfL(Z3#jWCbQyr8&prQp%0(ht`e6^o9o)=n4XR<(M;aJhUH2&XL@C;=S-4ZT4MGjgLCL1|OD'
    b'SheoJ{;%zEvlSw;Vd8;2l69zg4P?*h3ddK^+5&fIso|#!0_V4Ghcl7<d7qQ@&9wRi_SXaq(+m;T>w`^Ss+W5^p~Uo6&c5PZM<>GeO`98Y*;?W~'
    b'023#%iP99Bob8Qh<D}eiIcwO6Uf|lne&(tIJeUDGoj2nS(>z|Cb9ic+@EonyV4Z15Io?SyDZdpu8&y**VZfc;gjgYfxU`G4f}ph&Q}+`d<nDT1'
    b'QuKZjUpXw*L%CNNHmG}}sY8Ui1yNZc0v<zz&G4NiuFH)<IEB^UlC97fe$$vx!aBndzVb+kexAERl4xG<_esf6?vRZ{$AIAjZ%W?Ma72<n_c!Jk'
    b'`nr2agDnRmoGv5_W0i=x0<yq|vHSdqam&@i>-v8DPdp}fq$0}*z4HReja#x_;#XBFats082WjG6hv6-b!X2|$1JLg(&6LvrDAUACUu+ig*c1}q'
    b'R`d^lt1+ShHyNM=WaNTQbkqpsDH&oiF?K<0xfrtHST9QP&$4Bi#*7Mc#C<c!c1Qxx_7ZR{Voc3&=$O+&z#s;yfLw#9msAqQk0a+YGaBRDP|Vp8'
    b'QN0r7uMcBic(gOcOhnlkcXJPXh2zA;s!uvwl(Op~rKbDXpt0{unOStX?1AzWFQt3fD-6<H)n}kXI9GN?NQKUk3si7q$m*ET5Y;_0?uJ-Gq#`Ov'
    b'_!FEd+(|QRlLLIMsT&6w_D<#qtHY6`iu`>icA6V?oCaJR3pi(n7^_)fu+p_M!?_zZi3rHVd|rqfn6VTOMJR=d`H|_{w2l&qxwI)5iQvxuN;YNr'
    b'gSzZJE-^)zw^)yuBKr_qmo=`>N&@<VvLj}KQ8GM}cVVt(@n%U8<Ixch9J-~sg^nq1IL%Kya+=U*J2axe*+JT{3=&K1B{(pJ@nmz(;LGcG%BApR'
    b'ea&>gi3pD&coLXU5%@KsN*<P3*X%_OB;G!=-G`wlyb>A6)@uc`7~#kn9`E2cC=(i??9qrwKeW*ScVQvs34NftEfs|*D%3!w3^Xx)#G9wd*2m#k'
    b'kcZ!EC>hCiiW}q87K4*=BVKUf6&o{^q9+x$symfLC2e#R%6Pe?YY{C-ac;yf$ONyALHu+FKTSl$jUri?&o<cPo&ifqVaJ$WXLX>|zp-O?$eOV|'
    b'n<CM?=(;+q(3d0-N^oyoD6GROk^_w1M1w?p$ns{IeKOT;RD|aGTt|&51lF)-%H8$QBsYvleM|~TSQO9UAXZ98Iu@Dc;}AnRak=gvA!1Btyp$ej'
    b'HK0fZt-d2nT}<QzXqboH<-2&4iLUX?dS$Mn;2V<c?7uO6G$A}USy@SWxweLPO<ic0N=!0y&x5lnU>cv@GF_|Vl%ZmQbW<V;=T2Jwj9kjIySZ7X'
    b'@UE0%kHlKVvFwzcs(scN>CFzb_^0lG$#eIi1k$KPbT;lF2Yrfw@GW6{J44UGJ<j!CtzNOe&X`rODo?J9yJzwjiu2-^?hMtmXKBZ)du!XWw(UJ~'
    b'w6dxL3LLDH_DtcKn-v<5pbq8~Rq&kYbTR(aO`ceSvnp5J*gq-a#=q#T=t9YMQ8_I8cUqHHGUf17{&v#{LNOE@S#-lTJSR}Xec<B06gq@7(CcC4'
    b'UYAcHbqyyAVH|g!l`&rAVlfd&BRX1X75FTjdbrm)F{d!s1%aOIRoU5aRBwIs5%+YIz%v>vq+lucA}YyG*irfNJLk{W9?lQ895tW(B6J>Dvv3kL'
    b'OpQJgJcu03@XqIV)^v<AGGsd%Msxe6V-unev`;^FdeZDlXq?mXtJWuWsI%V#ShIE0IFGD`c?h&V;Bj`5bL*ZcUNARj);T&=%7>t|jy-d@qG`Q&'
    b'LtYtS8l5i1i=y0)$_TI?r1AN|x+zbuh&Ej*27jbMC*xpaArreRU30g<Y*{iSGL*#54?f<!;qa3O=Ufa;Z29to@Q~d4wCXAkbYZmm<aO+d!m<D_'
    b'yG7+RfgZ)~rK_up-1${t7Rq6@x8sO!Q|$+E?3l6tK-DiGZ~eg!>XsEQdFm_d8Mi;(HU0s)2BB=oVEaCc8m3GSE!Y%Yv)EDhz}oUslit|xnU@#6'
    b'Ui?Q;^K6Imb*Ab(@pv6hyS0}mwE|8(e^B-y)S+rG7UkJ<c^gB{o`+-yDLJ%;scaW_MnX&H6+QwmYxdl);w1zthUiot><zd#$+ZPd6;7F+P?)*2'
    b'#n;|MODFS;fSD@ziNTgN@$S>SKN+)yEg6CtU$R6HT~ubWPm@V(4yO#E5eG@xCQ7W$3nWY4sFu5pi2sQ-+-8)*T_Fkyc~~T-JNAb+k%U7gtqw^U'
    b'DijwGm13G@30OEd#Hws6{`axFxJdjMu@ZcQK=1_zTsmqRdsoH%LpeZ7=4gD-5uCw@6@nY+@i6Lp;q;2p*p4a@yUZ7N1f*nSf|F$N;0h_0k<LTN'
    b'?+QBoy`)&KtWhYk0%CFVtS^Ev7JHE+V(PB7YvH|G@6?ES)sk*I{N2fb>l6`MVg;CBu!*(2+|%JAQ&}#qcS<^YQi+7XjCcs@Y6=_S7$B%8p)LGh'
    b'CiV<l(1wZ<SrJpz#nZ_hDiyl2u&0MJ3dHJ{917-3Jaxa2<dz$zLjHj~Lsw*3lN6m)7pTja%>cn_zYcnqOZRYRta>lS^cWGLu0kHmkT)P;IFqo('
    b'L1}EdXG}Yp4Ou0}pxgng_=MVwXklDz#ZWS740z^a&)*tIF%GN<3k$!_96sD`03|xbW3M_Dmpb!S1<{l*GVf_@4sA0o8i;zYIujKPlW$U?<0rNy'
    b'r^HVp6>N@wwPpR?rDsWP_AXU#8Vj<50-*mdMEG#BLhA~Kgk|{nC<n9N`I;30VyfUH6ul5rX$YAM%BG0%RYV#-x#tTJ${Q+HQ=kQ5D=$KD<tUao'
    b'{GE-u?SfLS6K_RM{4yf)5Dv_ySXpMAIrp5PXq&goY(od6WTAcRggsfzmoPSmvM72QB%%=uH(U}f;L51P`<vJ|^JVU`Fk<%@3qjx&P)qn?O|cxs'
    b'1hdtJ2@rfXZs&=`cO;aMP5GIWDY{*y1W{AlAP0!5$W>v^Yo(SG0yV&6RB;q&iWkJr!LaWgJ*4w2z|K)?8U3^(ORjxvPGN+=Zd%4(bU@Rwj<4HM'
    b'q@q)u7fez?R(Wctt^6VadE~jFLFh(C0jH!oU^#k<UDP86prN_>4!<O0%!tb5l-Su!tAVgVk|)gqKE#P%s07aB&1FXNG%JkH?o;eBVL=Nqa7w#O'
    b'%&fxAOUk-UoW{oUtf-3N8hkTv`9ZkWdc_Tu8>h1$y2s~oFLKb@myK@?+QSeL^w5eIHW#?gKHCh3s+w6hO@q}EAr*~JU>4wI9^g?P1_uw7Ne_?6'
    b'q<~DP)h4>q23&3ruBe}m*M(u`3^+nnBAe_6Zd#2f-W=;g_+$-PWOAqDY|A)L!6cpocXZ8y*2lmVsx;>Uk;_`ev?f9X8EP($0-L^sSrxONnD?LE'
    b'^8*u$C$HJIQ#mN_aJV#6c@V4DnodP_J82Cd7|UR5_wiFNz1-gP?asD`VehvW+yrw%`;2CwuBO8WQJfUb+$@Hjta5NaJDchNWqvsJ^tM_mwT$1p'
    b'@ZB4Mjo*Lp1#px;z3+K|T2JLw2$QITE99<0>w;YNEUYe@-q|v-zCkK|bP>RF+o6=rB5D0xyuGn&3YOY)Dyojd!R~?-Fb~y*mh7KITpbIS)dwJV'
    b'_p!wje9+c{dCN0^&cXP@0524f#+m*GoOyWn@>SEPXPvp!6?zSv>yLVG?5wC+cH$(HReQX70HIvBX>i25biK8D_9k~Z+1k}eSC>8Us?UAmyZI{s'
    b'CaK_%Xo<LFlXB_Fhn0sPDs69k@Zxc0%6ogyJaqi{hPr<PcyZg`Uj(nJDn>SH;X@7QWgE6mztHqnxO_&-oNu=5uXBW)hRiH<!sYbUO%=@r{tv%w'
    b')~rAB?|*&>mY#ik%MHeVWP1Q(pYodF2yZ3Vlf^pPFo?af&G}P__DtFCD70@FZ$8$v1zxY&V8VIh`?moarEEk<(R}Fo9y$WqO(wk5{Lyl~#dSXL'
    b'^D1fnk)>3HsW%$fFSBJIsBX=`#a|m+8U6`<LZ8ql^a*`J|DTBHTA~_7!%;mORUk`~Kh%~!C)6(0Cx3Nb$nf_{0y?&lxR)$5Wx|anyyZrDF_y<S'
    b'I_1EflI*Eu>ij~ySVCkdqdI~N5@y7lI;sm35Mcj2foMO7j>yf}ghV`a!YB}bAx{-$$jIPSmhxT7*#B&bI228>BD6SrhN58Xu4RjFDpyk6R5mEV'
    b'LrNeCFy1jX5zzx8ze_T0z$MTZb`!;n8JYxoYrH%~Nfi|u-#;7AImy6l7SIwqpl72OOuo@BZZdI`J-~$F$ea9CpD>a}5+jk4Hibn<3r!ti!;=Wu'
    b'>3_+X3GYZ4II?zk+_~Q2FB$Ly<kVqUKn|S8juu0F(}bu9?Tfq3GEb68HbM=t)iHYNABhuF&ODe2u3KVTl9iMw_@k<ZFte<SgrCOw6pT2LAt6c$'
    b'ef|kD&=(n-ZIl@)H{6$L1BlYVc=AQiMMtcG@JO5FLa0(U5IDc@v_jhYg=r~KcF06zAzAGN#-tP6g~{K8!<Sf2AuITv=@DWKiCFF`nyuqNP(%EJ'
    b'qBWx!z=;DWOwGjFeXexq&m$)rxTXUMy}eY8aOWL=QEKS~S1~eQ?Bp3?Tb`0ezJ#U7zA;)0)6s}>`!GH>is4X*Ylcw0N@G#r2*!mNo+#>RJ?-gz'
    b';Attb6RM>$bOFX)rRgA3MoxJ!0tJ|tbrp!Qg5|<Orcm;dbQTcO^P||BOxC3Wi83K0c+M0WYj2upFAES;oby;x<uNu)V;=(k@%Z$A_BN0akK<%+'
    b'<ph&uR7t60+zAqAB~O4E@<%O{=Lt2zCD!;aeL6i5T3SjT3GS52@b?W_8le{hMr7R;#oR9H!RMFECceToQkserH9W<)uM(d*$nO=ef{<B@3S!^q'
    b'iWP0F_qzGAC=eaR+$Xd^Xifq#3rJ<gFORjhQT#ULUZY_?LX=vV1ZOY;Ffp+%S!$2$78b-2|7;0BQ_e>*9&)SkOET$($+T$3oMV97dP&nhLr}L='
    b'dd|PK<C(+$E^3+~Y-H+A{4aG`n4mFKY&An5m1Ve%#<TLGJ|04BS&uW_E;Q|?ibB3*k?hZi^J*GunEniG0}hi^82fjom9A6ixViW0{zJy=lE;^q'
    b'=UxK4kMlxAS+dAs3W=Tmu*cLg?B-MpJa!a5gb{k2cIa!jw!H{fh|^q%g>z>pM8?fekB{FVzA`E_JdlN<>8SG9xn28y`5EeQ2dm@*&~)r5ECxDG'
    b'7V_IOpEs2gj%KEb?g>2=CGL|zwt{~N*~A9yv8gJ8FL(+uK{p^dxjZZ*63HZ|=7{UyzGp9Pzb<Dl+TTWIL-X;r=~(mFlU<40cvEv2vw+nS!{_Bo'
    b'rp;!rwVrzY#Y?|_E$h*J2PU7m17E*#1-il6mb-~_x%nuc&07~X<_AdzefzN7boj`{BcCEgIVTrjUiH3xu$@h_8p{%kDF;qZM$_Tctm9`pZZ7Cn'
    b'mcD(f#hVM)FFyDDV^E{kY?^eIoo;z{+4Jm>>n`<TcC~ESTqe5qUA}dpyYJTQ14mz2v-A$U*Ll0`b5MS0_P#0%HoSaZKF<z2BP(*ST8{3rIr%Q_'
    b'Ki_rj`kkKe&R2VX{_eNnwHv?s<)4D9_4e)G?E>gH_A}Na;F5}7$PO`8qQ-AeW9q56)_dc6PtW)*-+TK9-*^q)?Ed^`y1?aYdwF9g-t?uL9qce;'
    b'<-C$SCV9O6pgjlY)vI0Cul4p_KhV+Hb>}VkZ14B_VDr+Bn?GbCxVPsoKWf^rv=MV5T!W^_CD6sG7rHuo-s<^-=ew@`N5LiN?cOo}U!dnJ9o+~+'
    b'*>Mvvg>T*I>ct%4*Gp~bbh{pZy}S43ov!7F{_Ai0`tHDIUg_)WgYPas^Y%~w8~fyC_6^|uBTFVuV&m2ss<MYN-PO_4+u751<K&eaUGQel@Bit='
    b'b0;s~0l3oH_rV+cs!HnEDwgdXZkk>Wp6|MN?KiiTao1n?$)Efj-tX$W^+T8%JbL1bxVW6ScJ5tvn75;8TOni1lb>f>4kpZvSg#w94@Ldh_YeZz'
    b'P9><jPDU!=O+o?LIKYP$hH-x+j4>U}#YAuv%XDIrzy_#|hhB|S!O7>1U8g)5<de9`Jr7mwC(83Uq&S`qcw~{GZ)Mw0$=9rXj8PgJ_s0uPC49;7'
    b'Xw>cE2xJ(zJ1<%qMKPo)yqwx3SLtYAk76%601=&V0p#ZkT@D2MqfqY?8j_V!DV9mCTFaR-$f<is{Q2Cv<RUS2wQ;WeEUOeJ@~Tw@Mv$@*r~BnO'
    b'(-Pr%jeh9&UmH}E@KVLUv{40N^^c+aq~YWPdiOKhGogH5xRZZmGH=T=FX6sMUULt+r#YRml1U?IyI%&9r2KCRcJ;@PiK5_3ctX8Q0uJF55Zh;2'
    b')|t_cYlY{7_P6A^e-dUGLlqH3#1n(w0kpVIEl22Bi0~3x{u<dG%QG8U`}aR_TNnLKju^x9RhKAy7v-Y7?ld7WOzTmROBRK3^;o*hy@ZxXCb1%D'
    b'2|z5_CXE5K^2I?R>L@xONfoqK8D)@D_msptcEx;Q5_pQroB>{dBFwAzJlEooG1*`YrbDvHJBmU$V@+ZJL}R4_d5I=Pwoc&_?9Li9O-Z^x)nzsd'
    b'N-(3zM=%plAqbzP&@f^_d4LCvPs6G**0rOf@uOZ6@6yl_4;GfJJqi3;po*!hipVuRBQ)f+G@5asVTlPYNo{3wjD(W$skCBojMw?hBo;yiY6Kr1'
    b'GtOePR<5br_P~ng3C&-HHJMc_tjgiF&)QJLpFNvW50`uBC+IFI#Q-ak?dHbb%%BOG>`lmEtai8V;%(b3b!3NHjIz^<w?i|bHS2J_c3HT8g`(s|'
    b'Jhywy_rXTgy=zEz+p2R7>wtPEw~7spC=M*8EZGvztjHKND|PKxpJ_c!q~O-g%4$%=!;`=QkqbS72tK4)G^*rdeK|E8;Neh=sVQpK?uj*+T2txa'
    b'K670k&;4E0rc9b87a!UAB54LGyY10gOTd{!3Xik@yB;VK){?bIQpJ}EyKihfc<b$}AKb|DynpfOrd{x@vkTaNv(+CQJHi(Bm&K@1px(fpF5BUU'
    b'GhxfwwksI*>o|M~OU*JnvY2nv56YW8hTF)Z6Wgwxx<Qm@&b@H)GIU(Hyc_-b{>|gpvV+@D9^uy&1&U-|R^47v&RZKE`}DHz-@aT>_7|7V{PrdI'
    b')%BC13R(Z=@%JAE_|24O_5%*uaVA!^aY%l9c~Bk8*1dGOr|&|};f`+fL7(mE>pKavwRgVI_ibiJto?!rfHpNR>r+$l*kZL^dHC9r?)Sc0>;Ai*'
    b'zy93M;2&SP^U*8p|2xjDKgkYnKDhf+>=2}@$|f*TQ;?ODrcPG^U7Eb9^TPEHuLK&qdwy}}4fx~UzP{hfQ*L+N`WC?L*1n&x(VN@8F1HaNlv6l-'
    b'V&`Y!@U@;R)hA)qjaQ#s+6mn^PVBDVxBB+GFrQ7^Pt(2Z8m%Bwr!b=_<oDRyc(^Flbhh{Qy-^?d&S%lJ|5xu~w}$**d*`SB%uav!-0yzO4v&!b'
    b'>Q%D<YI7S3Z8iJo&KG-cboX6<YWwGV`|f<>CTqGx{nx8^`T+j+%K!WtV4<UG`?Lo3j=VX=!!`B_EWg~@{n0IuUvK~YKl})OeD<RseF#SB(Y<?n'
    b'+3C*17yghP#_c>-=wP<<;(*Uy@$3HuIdv*O'
)

# Equity (per mille) of each starting hand against a random one, guillotine included.
PREFLOP = np.array([
    531, 317, 333, 348, 359, 364, 386, 411, 431, 457, 488, 519, 564,
    302, 561, 350, 366, 379, 383, 392, 421, 438, 468, 492, 525, 571,
    316, 334, 595, 385, 400, 403, 413, 426, 455, 476, 505, 540, 581,
    332, 353, 371, 631, 419, 424, 433, 445, 460, 491, 519, 551, 600,
    348, 369, 387, 408, 656, 444, 454, 464, 482, 501, 528, 563, 599,
    350, 369, 393, 414, 432, 684, 469, 482, 497, 514, 538, 573, 610,
    373, 380, 401, 420, 443, 457, 706, 497, 510, 530, 555, 581, 621,
    394, 404, 413, 435, 452, 470, 482, 734, 523, 542, 563, 593, 626,
    419, 431, 442, 449, 470, 485, 500, 511, 757, 550, 573, 605, 640,
    446, 454, 464, 478, 489, 503, 519, 528, 542, 782, 581, 612, 649,
    472, 482, 495, 507, 521, 526, 541, 556, 567, 573, 808, 620, 655,
    508, 517, 527, 539, 554, 564, 570, 582, 592, 601, 609, 834, 662,
    553, 562, 572, 585, 589, 599, 610, 618, 630, 639, 645, 654, 868,
]) / 1000


def state_key(street, seat, b, sac, pot, cost, raises, aggr):
    '''The trainer's index for a spot.'''
    potc = sum(pot > e for e in (45, 130, 380, 1100, 3000))
    facing = 0 if not cost else 1 + sum(cost / pot > e for e in (.36, .55, .75, .9))
    k = street
    for base, v in ((2, seat), (169, b), (3, sac), (6, potc), (6, facing), (4, min(raises, 3)), (3, aggr)):
        k = k * base + v
    return k


def unpack(blob):
    '''Sorted spot keys and their action weights (fold, call, small, big, all-in).'''
    raw = zlib.decompress(base64.b85decode(blob))
    n = len(raw) // 9
    keys = np.cumsum(np.frombuffer(raw, dtype='<u4', count=n).astype(np.int64))
    probs = np.frombuffer(raw, dtype=np.uint8, offset=4 * n).reshape(5, n).T
    return keys, probs


def klass(a, b):
    '''Starting hand as a 13x13 cell: pairs on the diagonal, suited above it.'''
    hi, lo = max(a // 4, b // 4), min(a // 4, b // 4)
    return hi * 13 + lo if a % 4 != b % 4 else lo * 13 + hi


def masks(cards):
    '''(n, k) card indexes to (n, 4) suit masks.'''
    return MASK[cards].sum(axis=1)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def showdown(mine, theirs):
    return (mine > theirs) + 0.5 * (mine == theirs)


def rollout(rng, mine, board, gone, opp, weights, decided, n, opp_sac=1.0):
    '''My equity against the weighted range `opp` (rows of 1 or 2 cards).'''
    cdf = np.cumsum(weights)
    pick = np.minimum(np.searchsorted(cdf, rng.random(n) * cdf[-1], 'right'), len(opp) - 1)
    theirs = opp[pick]
    my_m = MASK[mine].sum(axis=0)
    opp_m = masks(theirs)
    board_m = MASK[board].sum(axis=0) if board else np.zeros(4, dtype=np.int64)
    if decided:
        return float(showdown(score_masks(np.broadcast_to(my_m + board_m, opp_m.shape)), score_masks(opp_m + board_m)).mean())

    need = 5 - len(board)
    full = np.tile(np.array(board, dtype=np.int64), (n, 1))
    if need:
        # Deal a card or two extra, then skip any that are in their hand.
        cards = deal(rng, mine + board + gone, n, need + theirs.shape[1])
        clash = (cards == theirs[:, :1]) | (cards == theirs[:, -1:])
        first = np.argsort(clash, axis=1, kind='stable')[:, :need]
        full = np.concatenate([full, cards[np.arange(n)[:, None], first]], axis=1)
    doomed = full[np.arange(n), np.argmax(RANK[full], axis=1)]   # argmax: first dealt wins ties
    full_m = masks(full)
    cut_m = full_m - MASK[doomed]

    def options(hole_m, cards):
        cut = score_masks(hole_m + cut_m)
        both = score_masks(hole_m + full_m)
        best = np.maximum(score_masks(MASK[cards[:, 0]] + full_m), score_masks(MASK[cards[:, 1]] + full_m))
        return cut, both, best, (best >> 16) > (cut >> 16)

    my_cut, my_both, my_one, i_sac = options(my_m + 0 * full_m, np.tile(np.array(mine), (n, 1)))
    op_cut, op_both, op_one, they_sac = options(opp_m, theirs)
    if opp_sac < 1:
        they_sac = they_sac & (rng.random(n) < opp_sac)
    me = np.where(i_sac & ~they_sac, my_one, np.where(they_sac & ~i_sac, my_both, my_cut))
    them = np.where(they_sac & ~i_sac, op_one, np.where(i_sac & ~they_sac, op_both, op_cut))
    return float(showdown(me, them).mean())


class MyBot(BaseBot):
    # The field's river bets are mostly value: fold a bit more than the trained mix does.
    RIVER_CAUTION = 2.0
    # Ordinary (not all-in) river bets: reading their range did better on real hands.
    READ_RIVER_BETS = True

    def __init__(self):
        self.rng = np.random.default_rng()
        # Opponent counts, starting from a mild prior.
        self.st = {'pre_raise': 3, 'pre_n': 10, 'post_raise': 2.5, 'post_n': 10,
                   'fold': 3.5, 'faced': 10, 'sac': 0.0, 'sac_exp': 0.0}
        self.full = []
        self.cache = {}
        self.sac_q = None     # their sacrifice chance for every combo
        self.sac_mean = 0.0
        self.saw_guillotine = False
        self.hands = 0
        self.blasts = 0       # hands in which they made a huge overbet
        self.keys, self.probs = unpack(BLUEPRINT)

    def on_hand_start(self, game_info, state):
        self.full, self.cache, self.sac_q, self.saw_guillotine = [], {}, None, False

    def on_hand_end(self, game_info, state):
        self.hands += 1
        self.blasts += any(e['by'] == 'opp' and e['action'] == 'raise' and self.huge(e['to'] - info['wager'], info['pot'])
                           for e, info in self.replay(state.history))
        for e, info in self.replay(state.history):
            if e['by'] != 'opp' or e['action'] not in ('fold', 'check', 'call', 'raise'):
                continue
            street = 'pre' if e['street_cards'] == 0 else 'post'
            self.st[street + '_n'] += 1
            if e['action'] == 'raise':
                self.st[street + '_raise'] += 1
            if info['cost'] > 0 and not (street == 'pre' and info['pot'] <= 30):
                self.st['faced'] += 1
                self.st['fold'] += e['action'] == 'fold'
        if self.saw_guillotine:
            self.ensure_sacrifice_model()
            theirs = [e for e in state.history if e['by'] == 'opp' and e['action'] in ('keep', 'sacrifice')]
            if theirs:
                self.st['sac'] += theirs[0]['action'] == 'sacrifice'
                self.st['sac_exp'] += self.sac_mean

    @staticmethod
    def replay(history):
        '''Each action with the pot and the cost to call as they were before it.'''
        pot, street, wager = 0, 0, {'me': 0, 'opp': 0}
        for e in history:
            if e['street_cards'] != street:
                street, wager = e['street_cards'], {'me': 0, 'opp': 0}
            by = e['by']
            other = 'opp' if by == 'me' else 'me'
            yield e, {'pot': pot, 'cost': max(0, wager[other] - wager[by]), 'wager': wager[by]}
            if e.get('to') is not None:
                pot += e['to'] - wager[by]
                wager[by] = e['to']

    def sac_scale(self):
        '''How often they sacrifice, relative to a sensible player (1 = the same).'''
        return (self.st['sac'] + 1.5) / (self.st['sac_exp'] + 1.5)

    # --- the opponent's range ---------------------------------------------

    def strength(self, board):
        '''Percentile (0..1) of every two-card combo on this board.'''
        key = tuple(board)
        if key in self.cache:
            return self.cache[key]
        if not board:
            value = PREFLOP[[klass(a, b) for a, b in COMBOS]]
        else:
            # OR, not +: some combos share a card with the board (their weight is zero).
            full = masks(COMBOS) | MASK[board].sum(axis=0)
            value = score_masks(full).astype(float)
            if len(board) < 5:
                # Also judge the hand with the top card gone, as the guillotine may do.
                top = max(board, key=lambda c: c // 4)
                value = (value + score_masks(full & ~MASK[top])) / 2
        pct = np.empty(len(COMBOS))
        pct[np.argsort(value, kind='stable')] = np.linspace(0, 1, len(COMBOS))
        if 0 < len(board) < 5:
            drawing = np.zeros(len(COMBOS), dtype=bool)
            for s in range(4):
                held = sum(1 for c in board if c % 4 == s)
                drawing |= ((COMBOS % 4 == s).sum(axis=1) + held == 4) & (COMBOS % 4 == s).any(axis=1)
            pct = np.where(drawing, pct + 0.3 * (1 - pct), pct)
        self.cache[key] = pct
        return pct

    def river_strength(self, board, dead):
        '''Percentiles on the post-cut river board, dead cards excluded from the pool.'''
        key = ('river', tuple(board), tuple(sorted(set(dead))))
        if key in self.cache:
            return self.cache[key]
        value = score_masks(masks(COMBOS) | MASK[board].sum(axis=0)).astype(float)
        live = ~np.isin(COMBOS, dead).any(axis=1) if dead else np.ones(len(COMBOS), dtype=bool)
        pct = np.zeros(len(COMBOS))
        live_rows = np.flatnonzero(live)
        order = live_rows[np.argsort(value[live_rows], kind='stable')]
        pct[order] = np.linspace(0, 1, len(order))
        dead_rows = np.flatnonzero(~live)
        if len(dead_rows):
            # Opponent-sacrifice pivot rows still need a sensible percentile.
            pos = np.searchsorted(value[order], value[dead_rows])
            pct[dead_rows] = np.clip((pos - 1) / max(1, len(order) - 1), 0, 1)
        self.cache[key] = pct
        return pct

    def sacrifice_model(self, full):
        '''For every combo: chance a sensible player sacrifices, and the scores used.'''
        doomed = full[int(np.argmax(RANK[full]))]
        full_m = MASK[full].sum(axis=0)
        cut_m = full_m - MASK[doomed]
        hole = masks(COMBOS)
        cut = score_masks(hole | cut_m)
        both = score_masks(hole | full_m)
        a = score_masks(MASK[COMBOS[:, 0]] | full_m)
        b = score_masks(MASK[COMBOS[:, 1]] | full_m)
        one = np.maximum(a, b)
        q = np.where((one >> 20) > (cut >> 20), 0.85, np.where((one >> 16) > (cut >> 16), 0.5, 0.05))
        return q, cut, both, a, b, one

    def calibrate(self, q, weights):
        mean = float((q * weights).sum() / weights.sum())
        target = min(0.97, mean * self.sac_scale())
        if target < mean:
            return q * (target / mean), mean
        return q + (1 - q) * ((target - mean) / max(1e-9, 1 - mean)), mean

    def opp_range(self, s, known):
        '''(rows of cards, weights) for the opponent's remaining hole cards.'''
        x_out = IDX.get(s.opp_sacrificed_card)
        weights = (~np.isin(COMBOS, [c for c in known if c != x_out]).any(axis=1)).astype(float)
        st = self.st
        fold_rate = st['fold'] / st['faced']
        for e, info in self.replay(s.history):
            act = e['action']
            if e['by'] != 'opp' or act not in ('check', 'call', 'raise'):
                continue
            k = e['street_cards']
            if k == 5:
                board = [IDX[c] for c in s.board]
                dead = [IDX[c] for c in (s.cut_card, s.my_sacrificed_card,
                                         s.opp_sacrificed_card) if c]
                pct = self.river_strength(board, dead)
            else:
                board = (self.full or [IDX[c] for c in s.board])[:k]
                pct = self.strength(board)
            size = info['cost'] / max(1, info['pot']) if act == 'call' else 0
            if act == 'raise':
                size = max(0, e['to'] - info['cost']) / max(20, info['pot'] + info['cost'])
                rate = st['pre_raise'] / st['pre_n'] if k == 0 else st['post_raise'] / st['post_n']
                top = float(np.clip(rate * 1.6 / (0.6 + size), 0.03, 0.9))
                floor = 0.06 + 0.3 * max(0, rate - 0.3)
                weights *= floor + (1 - floor) * sigmoid((pct - (1 - top)) / 0.07)
            elif act == 'call':
                bottom = float(np.clip(fold_rate * (0.5 + size), 0, 0.85))
                weights *= 0.1 + 0.9 * sigmoid((pct - bottom) / 0.1)
            else:
                weights *= 1 - 0.3 * sigmoid((pct - 0.85) / 0.05)

        theirs = [e for e in s.history if e['by'] == 'opp' and e['action'] in ('keep', 'sacrifice')]
        if not theirs or len(self.full) < 5:
            return COMBOS, weights
        self.ensure_sacrifice_model()
        q = self.sac_q
        weights *= q if theirs[0]['action'] == 'sacrifice' else 1 - q
        given = s.opp_sacrificed_card
        if given is None:
            return COMBOS, weights
        # One card left: the partner of the card they gave up.
        x = IDX[given]
        _, _, _, a, b, _ = self.sacrifice_model(self.full)
        single = np.zeros(52)
        for col, gave, left in ((0, a, b), (1, b, a)):
            rows = np.where(COMBOS[:, col] == x)[0]
            # They give up the card that leaves the better hand behind.
            single[COMBOS[rows, 1 - col]] = weights[rows] * np.where(left[rows] >= gave[rows], 1.0, 0.2)
        return np.arange(52)[:, None], single

    # --- the guillotine ----------------------------------------------------

    def ensure_sacrifice_model(self):
        if self.sac_q is None:
            q = self.sacrifice_model(self.full)[0]
            weights = (~np.isin(COMBOS, self.full).any(axis=1)).astype(float)
            self.sac_q, self.sac_mean = self.calibrate(q, weights)

    def guillotine(self, s):
        mine = [IDX[c] for c in s.my_hand]
        _, weights = self.opp_range(s, mine + self.full)
        _, cut, both, a, b, one = self.sacrifice_model(self.full)
        self.ensure_sacrifice_model()
        q = self.sac_q
        w = weights / weights.sum()
        their_one = np.where(a >= b, a, b)

        doomed = IDX[s.doomed_card]
        full_m = MASK[self.full].sum(axis=0)
        cut_m = full_m - MASK[doomed]
        my = lambda cards, board_m: score_masks((MASK[cards].sum(axis=0) + board_m)[None])[0]
        my_cut = my(mine, cut_m)
        keep = (w * ((1 - q) * showdown(my_cut, cut) + q * showdown(my(mine, full_m), their_one))).sum()
        best, choice = keep, ActionKeep()
        for i, card in enumerate(s.my_hand):
            left = my([mine[1 - i]], full_m)
            value = (w * ((1 - q) * showdown(left, both) + q * showdown(my_cut, cut))).sum()
            # A small price for showing a card and playing the river with one.
            if value - 0.025 > best:
                best, choice = value - 0.025, ActionSacrifice(card)
        return choice

    # --- betting -------------------------------------------------------------

    def raise_to(self, s, amount):
        low, high = s.raise_bounds
        amount = int(max(low, min(high, amount)))
        if amount > 0.6 * (s.my_chips + s.my_wager) and high == s.my_chips + s.my_wager:
            amount = high     # committed anyway
        return ActionRaise(amount)

    def pot_raise(self, s, fraction):
        return self.raise_to(s, s.my_wager + s.cost_to_call + fraction * (s.pot + s.cost_to_call))

    def passive(self, s):
        return ActionCheck() if s.cost_to_call == 0 else ActionFold()

    @staticmethod
    def huge(bet, pot_before):
        return bet > 500 and bet > 2.5 * pot_before

    def style(self):
        '''What is plainly wrong with their play, if anything.'''
        st = self.st
        if st['faced'] >= 35:
            fold = st['fold'] / st['faced']
            if fold < 0.17:
                return 'station'
            if fold > 0.68:
                return 'folder'
        n = st['pre_n'] + st['post_n']
        if n >= 60 and (st['pre_raise'] + st['post_raise']) / n > 0.55:
            return 'maniac'
        return None

    def facing_blast(self, game_info, s):
        '''A huge overbet: judge it by how often they do that.'''
        mine = [IDX[c] for c in s.my_hand]
        board = [IDX[c] for c in s.board]
        gone = [IDX[c] for c in (s.my_sacrificed_card, s.opp_sacrificed_card, s.cut_card) if c]
        rate = (self.blasts + 0.3) / (self.hands + 8)
        top = float(np.clip(1.15 * rate, 0.035, 1.0))
        pct = self.strength(board)
        weights = 0.01 + 0.99 * sigmoid((pct - (1 - top)) / 0.03)
        x = IDX.get(s.opp_sacrificed_card)
        weights *= ~np.isin(COMBOS, [c for c in mine + board + gone if c != x]).any(axis=1)
        opp = COMBOS
        if x is not None:      # they hold one card
            single = np.zeros(52)
            for col in (0, 1):
                rows = np.where(COMBOS[:, col] == x)[0]
                single[COMBOS[rows, 1 - col]] = weights[rows]
            opp, weights = np.arange(52)[:, None], single
        equity = rollout(self.rng, mine, board, gone, opp, weights, s.street == 'river',
                         self.samples(game_info, 1800), min(1.0, self.sac_scale()))
        odds = s.cost_to_call / (s.pot + s.cost_to_call)
        if equity > odds + 0.03:
            if s.can_act(ActionRaise) and equity > 0.8:
                return ActionRaise(s.raise_bounds[1])
            return ActionCall()
        return ActionFold()

    @staticmethod
    def samples(game_info, most):
        per_hand = game_info.time_bank / max(1, 1001 - game_info.round_num)
        return most if per_hand > 0.012 else most // 3 if per_hand > 0.004 else most // 8

    def lookup(self, key):
        i = int(np.searchsorted(self.keys, key))
        if i < len(self.keys) and self.keys[i] == key:
            return self.probs[i]
        return None

    def sample(self, weights, floor):
        '''Pick from {action: weight}, dropping rarely used actions.'''
        total = sum(weights.values())
        if total <= 0:
            return None
        kept = {a: w / total for a, w in weights.items() if w > 0 and w / total >= floor}
        roll = self.rng.random() * sum(kept.values())
        for a, w in kept.items():
            roll -= w
            if roll <= 0:
                break
        return a

    @staticmethod
    def context(s):
        '''Raises on this street, and who raised last on an earlier one (1 me, 2 them).'''
        raises, aggr = 0, 0
        for e in s.history:
            if e['action'] == 'raise':
                if e['street_cards'] == s.street_cards:
                    raises += 1
                else:
                    aggr = 1 if e['by'] == 'me' else 2
        return raises, aggr

    def trained_bet(self, game_info, s):
        mine = [IDX[c] for c in s.my_hand]
        board = [IDX[c] for c in s.board]
        sac = 0
        if s.street == 'pre-flop':
            street, b = 0, klass(*mine)
        elif s.street in ('flop', 'turn'):
            street, b = 1 if s.street == 'flop' else 2, flop_turn(self.rng, mine, board, self.samples(game_info, 1200))
        else:
            street = 4
            mine_gone, theirs_gone = s.my_sacrificed_card, s.opp_sacrificed_card
            sac = 1 if mine_gone else 2 if theirs_gone else 0
            dead = [IDX[c] for c in (mine_gone, theirs_gone, s.cut_card) if c]
            b = river(mine, board, dead, 1 if theirs_gone else 2)
        raises, aggr = self.context(s)
        cost = s.cost_to_call
        probs = self.lookup(state_key(street, int(s.is_bb), b, sac, s.pot, cost, raises, aggr))
        if probs is None:
            return None
        actions = {1: ActionCall() if cost else ActionCheck()}
        if cost:
            actions[0] = ActionFold()
        if s.can_act(ActionRaise) and raises < (4 if street == 0 else 3):
            low, high = s.raise_bounds
            sizes = []
            for fraction in ((0.75, 1.5) if street == 0 else (0.45, 1.0)):
                to = max(low, min(high, int(s.my_wager + cost + fraction * (s.pot + cost))))
                sizes.append(high if to - s.my_wager > 0.6 * s.my_chips else to)
            actions[2] = ActionRaise(sizes[0])
            if sizes[1] != sizes[0]:
                actions[3] = ActionRaise(sizes[1])
            if high not in sizes:
                actions[4] = ActionRaise(high)
        weights = {a: float(probs[a]) for a in actions}
        if street == 4 and cost:
            weights[0] *= self.RIVER_CAUTION
        pick = self.sample(weights, 0.0)
        return None if pick is None else actions[pick]

    def trained_guillotine(self, s):
        mine = [IDX[c] for c in s.my_hand]
        aggr = self.context(s)[1]
        probs = self.lookup(state_key(3, int(s.is_bb), guillotine(mine, self.full), 0, s.pot, 0, 0, aggr))
        if probs is None:
            return None
        pick = self.sample({0: int(probs[0]), 1: int(probs[1])}, 0.05)
        if pick != 1:
            return ActionKeep() if pick == 0 else None
        # Give up the card that leaves the weaker hand behind.
        full = MASK[self.full].sum(axis=0)
        value = [(int(score_masks((MASK[c] + full)[None])[0]), c // 4) for c in mine]
        return ActionSacrifice(s.my_hand[0 if value[0] < value[1] else 1])

    def get_move(self, game_info, s):
        if game_info.time_bank < 0.6:
            return ActionKeep() if s.phase == 'guillotine' else self.passive(s)
        style = self.style()
        if s.phase == 'guillotine':
            self.full, self.saw_guillotine = [IDX[c] for c in s.board], True
            odd = not 0.4 < self.sac_scale() < 1.9
            move = None if odd or style == 'station' else self.trained_guillotine(s)
            # Not `move or ...`: the kit's empty actions (keep, fold, check, call) are falsy.
            return self.guillotine(s) if move is None else move
        if s.cost_to_call and self.huge(s.cost_to_call, s.pot - s.cost_to_call):
            return self.facing_blast(game_info, s)
        allin = s.cost_to_call >= s.my_chips or s.opp_chips == 0
        read = self.READ_RIVER_BETS and s.street == 'river' and s.cost_to_call > 0 and not allin
        move = None if style == 'station' or read else self.trained_bet(game_info, s)
        return self.heuristic(game_info, s) if move is None else move

    def heuristic(self, game_info, s):
        '''Range-based betting, for opponents and spots the trained strategy doesn't fit.'''
        mine = [IDX[c] for c in s.my_hand]
        board = [IDX[c] for c in s.board]
        gone = [IDX[c] for c in (s.my_sacrificed_card, s.opp_sacrificed_card, s.cut_card) if c]
        cost, pot = s.cost_to_call, s.pot
        odds = cost / (pot + cost) if cost else 0
        can_raise = s.can_act(ActionRaise)
        fold_rate = self.st['fold'] / self.st['faced']
        roll = self.rng.random()

        if s.street == 'pre-flop':
            return self.preflop(s, mine, odds, can_raise, fold_rate, roll)

        opp, weights = self.opp_range(s, mine + board + gone)
        if weights.sum() <= 1e-9:
            opp, weights = COMBOS, (~np.isin(COMBOS, mine + board + gone).any(axis=1)).astype(float)
        n = self.samples(game_info, 1800)
        equity = rollout(self.rng, mine, board, gone, opp, weights, s.street == 'river', n,
                         min(1.0, self.sac_scale()))

        station = fold_rate < 0.2
        raises = sum(1 for e in s.history
                     if e['street_cards'] == s.street_cards and e['action'] == 'raise')
        if cost == 0:
            if can_raise:
                if equity > (0.56 if station else 0.64):
                    size = 0.55 if equity < 0.76 else 0.85 if equity < 0.9 else 1.4
                    return self.pot_raise(s, size * (1.25 if station else 1))
                # Bluff only as often as their folding pays for.
                if equity < 0.4 and fold_rate > 0.35 and roll < min(0.5, 1.4 * (fold_rate - 0.3)):
                    return self.pot_raise(s, 0.6)
            return ActionCheck()

        big = min(1.0, cost / 2000)
        if can_raise and equity > min(0.96, 0.82 + 0.05 * raises + 0.08 * big):
            return self.pot_raise(s, 1.0)
        if equity > odds + 0.03 + 0.12 * big:
            return ActionCall()
        return ActionFold()

    def preflop(self, s, mine, odds, can_raise, fold_rate, roll):
        cost = s.cost_to_call
        pct = float(self.strength([])[np.where((COMBOS == sorted(mine)).all(axis=1))[0][0]])
        if cost <= 10 and s.pot <= 40:
            if not s.is_bb:         # first in, on the button
                if can_raise and (pct > 0.22 or fold_rate > 0.45):
                    return self.raise_to(s, 50 if pct < 0.92 else 70)
                return ActionCall() if pct > 0.05 else ActionFold()
            if can_raise and pct > 0.62:
                return self.raise_to(s, 70)
            return ActionCheck() if cost == 0 else ActionCall()
        if cost == 0:               # the big blind after a limp
            return self.raise_to(s, 3 * s.opp_wager) if can_raise and pct > 0.62 else ActionCheck()

        opp, weights = self.opp_range(s, mine)
        equity = rollout(self.rng, mine, [], [], opp, weights, False, 1500, min(1.0, self.sac_scale()))
        big = min(1.0, cost / 2000)
        my_raises = sum(1 for e in s.history if e['by'] == 'me' and e['action'] == 'raise')
        if can_raise and ((pct > 0.91 and equity > 0.6 and my_raises == 0 and s.opp_wager < 600)
                          or (pct > 0.975 and equity > 0.62)):
            return self.raise_to(s, 3 * s.opp_wager)
        if cost <= 150:
            if equity > odds + 0.06 and (pct > 0.2 or cost <= 40):
                return ActionCall()
            return ActionFold()
        if equity > odds + 0.05 + 0.08 * big:
            return ActionCall()
        return ActionFold()


if __name__ == '__main__':
    run_bot(MyBot(), parse_args())
