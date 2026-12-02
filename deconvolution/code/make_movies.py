import sys, time, deconv_lib as d
for run in sys.argv[1:]:
    t=time.time(); d.movies(run); print(run, f"{time.time()-t:.0f}s", flush=True)
