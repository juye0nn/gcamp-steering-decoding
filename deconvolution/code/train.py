import sys, time, torch, deconv_lib as d
# usage: python train.py HZ STEPS [THREADS] [causal]
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
hz, steps = int(sys.argv[1]), int(sys.argv[2])
train = ['r1_s4', 'r2_s4', 'r3_s4', 'r1_s5', 'r2_s5', 'r3_s5']
t = time.time()
causal = len(sys.argv) > 4 and sys.argv[4] == 'causal'
m = d.train_cnn(train, hz, steps=steps, log=lambda s: print(s, f'{time.time()-t:.0f}s', flush=True), causal=causal)
torch.save(m.state_dict(), f'{d.WEIGHTS}/cnn_{"causal_" if causal else ""}{hz}hz.pt')
print('receptive field (frames)', m.receptive_field())
