s = open('/workspace/cx/fx_queue3.sh').read()
if 'never a fourth process' not in s:
    s = s.replace('st Q3_START\nwaitslot; stu STW5HAN_s96', 'st Q3_START\nuntil grep -q "MACT4_OK MA15CT4F_s96\\|MACT4_FAIL" logs/fx_mact4.log; do sleep 15; done      # the r0 student and its short F step first: never a fourth process\nwaitslot; stu STW5HAN_s96')
    open('/workspace/cx/fx_queue3.sh', 'w').write(s)
print([l for l in s.split('\n') if 'until grep' in l])
