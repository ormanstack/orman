from word_plan import NAT,PRE,BATCH,SEEDS,STEPS,schedule,replay_count
# All four arms use left character positions and auxiliary letter training.
ARMS={m:(False,True) for m in ('E','N','T','NT')}
BLOCKS=(('01-decision','Kararın Anatomisi',{m:('L',True,2,'base','interleaved') for m in ARMS}),)
TOTAL=len(ARMS)*len(SEEDS)
EXAMPLES=TOTAL*STEPS*BATCH
