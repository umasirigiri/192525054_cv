"""Pretrained ResNet-18 features in NumPy (weights: timm resnet18_a1_0.pth)."""
import zipfile, pickle, collections, numpy as np, cv2

def load(path):
    try: z = zipfile.ZipFile(path)
    except zipfile.BadZipFile: return load_legacy(path)
    root = z.namelist()[0].split("/")[0]
    class U(pickle.Unpickler):
        def find_class(s, m, n):
            if n.startswith("_rebuild_tensor"):
                return lambda st, off, size, stride, *a: st[off:off+int(np.prod(size))].reshape(size)
            if n.endswith("Storage"): return n
            if n == "OrderedDict": return collections.OrderedDict
            raise pickle.UnpicklingError(n)
        def persistent_load(s, p):
            t = np.int64 if p[1] == "LongStorage" else np.float32
            return np.frombuffer(z.read(f"{root}/data/{p[2]}"), t)
    return U(z.open(root + "/data.pkl")).load()

def load_legacy(path):                       # older torch save format
    f = open(path, "rb"); stores = {}
    class U(pickle.Unpickler):
        def find_class(s, m, n):
            if n.startswith("_rebuild_tensor"):
                return lambda st, off, size, stride, *a: (st, off, size)
            if n.endswith("Storage"): return n
            if n == "OrderedDict": return collections.OrderedDict
            raise pickle.UnpicklingError(n)
        def persistent_load(s, p):
            stores[p[2]] = (p[1], p[4]); return p[2]
    for _ in range(3): pickle.load(f)        # magic, protocol, system info
    state = U(f).load()
    data = {}
    for k in pickle.load(f):
        kind, n = stores[k]; t = np.int64 if kind == "LongStorage" else np.float32
        f.read(8); data[k] = np.frombuffer(f.read(n*t().itemsize), t)
    return {name: data[k][o:o+int(np.prod(sz))].reshape(sz) for name, (k, o, sz) in state.items()}

W = None
def conv(x, w, stride=1, pad=1):
    k = w.shape[-1]
    x = np.pad(x, ((0,0),(pad,pad),(pad,pad)))
    v = np.lib.stride_tricks.sliding_window_view(x, (k,k), axis=(1,2))[:, ::stride, ::stride]
    return np.tensordot(w, v, axes=([1,2,3],[0,3,4]))

def bn(x, p):
    g = (W[p+".weight"] / np.sqrt(W[p+".running_var"] + 1e-5))[:,None,None]
    return (x - W[p+".running_mean"][:,None,None]) * g + W[p+".bias"][:,None,None]

def embed(bgr):
    global W
    if W is None: W = load("resnet18.pth")
    x = cv2.resize(bgr, (224,224))[:,:,::-1].astype(np.float32) / 255
    x = ((x - [0.485,0.456,0.406]) / [0.229,0.224,0.225]).transpose(2,0,1).astype(np.float32)
    x = np.maximum(bn(conv(x, W["conv1.weight"], 2, 3), "bn1"), 0)
    q = np.pad(x, ((0,0),(1,1),(1,1)))
    x = np.lib.stride_tricks.sliding_window_view(q, (3,3), axis=(1,2))[:, ::2, ::2].max((-1,-2))
    for l in range(1,5):
        for b in range(2):
            p = f"layer{l}.{b}"; s = 2 if (l > 1 and b == 0) else 1
            y = np.maximum(bn(conv(x, W[p+".conv1.weight"], s), p+".bn1"), 0)
            y = bn(conv(y, W[p+".conv2.weight"]), p+".bn2")
            if p+".downsample.0.weight" in W:
                x = bn(conv(x, W[p+".downsample.0.weight"], s, 0), p+".downsample.1")
            x = np.maximum(x + y, 0)
    f = x.mean((1,2)); return f / np.linalg.norm(f)
