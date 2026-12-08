from dimensions_plan import NAT,PRE,BATCH,SEEDS,STEPS,schedule,replay_count
ARMS={'L':(False,False),'R':(True,False),'E':(False,True),'RE':(True,True)}
BLOCKS=(('01-word','Kelimenin Anatomisi',{m:('L',True,2,'base','interleaved') for m in ARMS}),)
TOTAL=len(ARMS)*len(SEEDS)
EXAMPLES=TOTAL*STEPS*BATCH
AUX_WORDS=4*BATCH
