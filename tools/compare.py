"""Compare Gufo's Nano graph to the same HIP backend running the llama.cpp model."""
from pathlib import Path
import numpy as np
import sys


def compare(prefix, ref, test):
    a, b = (np.fromfile(path, np.float32).astype(np.float64) for path in (ref, test))
    assert a.size and a.size == b.size and np.isfinite(a).all() and np.isfinite(b).all()
    if prefix == 'logits':
        for i,(x,y) in enumerate(zip(a.reshape(-1,262144),b.reshape(-1,262144))):
            cos=x.dot(y)/(np.linalg.norm(x)*np.linalg.norm(y))
            print(f'row {i}: cosine={cos:.9f} argmax={x.argmax()} vs {y.argmax()}, max abs={abs(x-y).max():.8g}')
    else:
        print(f'{prefix}: relative rms={np.linalg.norm(a-b)/np.linalg.norm(a):.8g}, max abs={abs(a-b).max():.8g}')
    return np.array_equal(a,b)


if __name__=='__main__':
    if '--trace' in sys.argv:
        ok=all([compare(f'block {i}',f'diagnostics/ref-l_out-{i}',f'diagnostics/new-l_out-{i}') for i in range(40)])
        print('all blocks identical:',ok)
    else:
        ok=compare('logits',*(sys.argv[1:] or ['hipref.bin','native.bin']))
        print('all logits identical:',ok)
    sys.exit(0 if ok else 1)
