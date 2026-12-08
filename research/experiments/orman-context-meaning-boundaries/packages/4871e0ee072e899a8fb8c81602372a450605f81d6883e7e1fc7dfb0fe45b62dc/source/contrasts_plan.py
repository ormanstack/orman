from dimensions_plan import NAT,PRE,BATCH,SEEDS,STEPS,schedule,replay_count
BLOCKS=(('01-contrasts','Anlamın Karşıtları',{m:(m,True,2,'base','interleaved') for m in ('L','LC','A','AC')}),)
TOTAL=sum(len(a)*len(SEEDS) for _,_,a in BLOCKS)
