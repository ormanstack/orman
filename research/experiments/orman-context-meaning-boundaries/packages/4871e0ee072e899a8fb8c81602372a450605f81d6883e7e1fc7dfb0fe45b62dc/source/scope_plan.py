"""Matched comparisons, fixed before running. Only one/two targets in training."""
from night_plan import replay_count
from night_plan import schedule as _schedule
NAT=2700; PRE=480; BATCH=8; SEEDS=(42,43,44); STEPS=3*PRE+NAT+NAT//2
BLOCKS=(('01-scope','Anlamın Kapsamı',{
 'B':('B',True,2,'base','interleaved'),
 'Q':('Q',True,2,'base','interleaved'),
 'U':('U',True,2,'base','interleaved'),
 'PAIR':('Q',True,2,'paired','interleaved'),
}),)
TOTAL=sum(len(a)*len(SEEDS) for _,_,a in BLOCKS)
def schedule(seed,ns,nh,human_slots,nat=NAT):return _schedule(seed,ns,nh,human_slots,nat)
