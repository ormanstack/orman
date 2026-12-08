from dimensions_plan import NAT,PRE,BATCH,SEEDS,STEPS,schedule,replay_count
BLOCKS=(('01-dimensions','Boyutlar · hata tanısı',{'L':('L',True,2,'base','interleaved')}),('02-contrasts','Karşıtlar · hata tanısı',{m:(m,True,2,'base','interleaved') for m in ('L','A')}))
TOTAL=sum(len(a)*len(SEEDS) for _,_,a in BLOCKS)
