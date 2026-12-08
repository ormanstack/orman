from word_plan import NAT,PRE,BATCH,SEEDS,STEPS,schedule,replay_count
ARMS={m:(False,True) for m in ('A','D','S','DS')}
BLOCKS=(('01-alternatives','Anlamın Alternatifleri',{m:(m,True,2,'small' if m in ('S','DS') else 'base','interleaved') for m in ARMS}),)
TOTAL=len(ARMS)*len(SEEDS)
EXAMPLES=TOTAL*STEPS*BATCH
